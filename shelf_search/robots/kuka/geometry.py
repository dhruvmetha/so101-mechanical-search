"""KUKA geometry for rankers. Geometry cues never authorize a trajectory."""

from functools import partial

import mujoco as mj
import numpy as np

from . import bindings
from .dynamics import Objects
from .model import BOARD, Refusal
from .motion import pick
from .reuse import GraspReuse
from .routes import Checks, grasps, joints
from .vamp import accelerated, kernel_enabled
from .vamp.scan import Blockers


def nominal_frames(probe, plan):
    payload = probe.attachment(plan[3][1][-1])
    for phase, rows in plan:
        held = phase in ("lift", "pull", "finish")
        for i, u in enumerate(rows):
            q = joints(u)
            if held or phase in ("close", "hold"):
                q[7:] = [min(u[-1], probe.q), -min(u[-1], probe.q)] * 3
            probe.forward(q, payload if held else None)
            yield i % 2 == 0 or i == len(rows) - 1


def bodies(probe):
    m = probe.m
    return [
        i
        for i, n in enumerate(probe.tags)
        if n == "o0"
        or (
            not n.startswith(("o", "floor", "back", "roof", "side", "table", "base"))
            and m.geom_contype[i]
        )
    ]


def clearance(probe, state):
    """Same capped nominal pick/pull distance cue as Study 33."""
    m, d = probe.m, probe.d
    arm = np.array(bodies(probe))
    grays = [m.geom(f"o{i}").id for i in range(1, len(state.xy))]
    minimum = 0.05
    try:
        for _ in nominal_frames(probe, pick(probe.s, state.xy, 0.069)):
            for g in grays:
                dif = d.geom_xpos[arm] - d.geom_xpos[g]
                near = (dif * dif).sum(1) < (
                    m.geom_rbound[arm] + m.geom_rbound[g] + 0.05
                ) ** 2
                for j in arm[near]:
                    minimum = min(minimum, mj.mj_geomDistance(m, d, j, g, 0.05, None))
    except Refusal:
        return None
    return float(minimum)


def _scan(probe, plan, arm, gray, project):
    """Read all nominal contacts, even on frames not used for the footprint."""
    count = sum(len(rows) // 2 + 1 for _, rows in plan) if project else 0
    scratch, pos, rot = probe.scan_buffers.prepare(
        max(len(rows) for _, rows in plan), count, len(arm)
    )
    index = 0
    contacts = []
    payload = probe.attachment(plan[3][1][-1])
    native = (
        Blockers(probe, arm, gray, payload, buffers=probe.scan_buffers)
        if kernel_enabled("scan")
        else None
    )
    for phase, rows in plan:
        held = phase in ("lift", "pull", "finish")
        q = scratch[: len(rows)]
        q[:, :8] = rows
        if held or phase in ("close", "hold"):
            q[:, 7] = np.minimum(q[:, 7], probe.q)
        q[:, 8::2] = -q[:, 7, None]
        q[:, 9::2] = q[:, 7, None]
        if native is not None:
            stop = index + len(q) // 2 + 1 if project else index
            index += native.phase(q, held, pos[index:stop], rot[index:stop])
            continue
        for i, joints_ in enumerate(q):
            data = probe.forward(joints_, payload if held else None)
            contacts.append(data.contact.geom.copy())
            if project and (i % 2 == 0 or i == len(q) - 1):
                pos[index] = data.geom_xpos[arm]
                rot[index] = data.geom_xmat[arm]
                index += 1
    if native is not None:
        hits = native.names()
    else:
        a, b = np.concatenate(contacts).T
        moving = np.zeros(probe.m.ngeom, dtype=bool)
        moving[arm] = True
        ids = np.union1d(a[moving[b]], b[moving[a]])
        hits = sorted(probe.tags[g] for g in ids if g in gray)
    if not project:
        return hits, None
    footprint = bindings.bind_footprint(mujoco=mj)._footprints
    discs = footprint(
        probe.m,
        pos,
        rot,
        arm,
        probe.s.r,
        BOARD,
        BOARD + probe.s.height,
        buffers=probe.scan_buffers if native is not None else None,
    )
    # Stable lexicographic sort, retaining the first of equal projections.
    discs = discs[np.lexsort(discs.T[::-1])]
    distinct = np.any(discs[1:] != discs[:-1], axis=1)
    discs = discs[np.r_[True, distinct]] if len(discs) else discs
    if kernel_enabled("rank"):
        return hits, discs
    return hits, list(zip(*discs.T.tolist()))


def dependencies(c, reuse=None):
    """Park only for geometric planning. Scan the returned path in the real layout."""
    probe = Checks(c.m, c.s, c.state, 0)
    parked = Objects(c.state.pose.copy(), c.state.velocity, c.state.warmstart)
    parked.pose.reshape(-1, 7)[1:, 0] = -np.arange(1, len(c.positions))
    arm = bodies(probe)
    if accelerated():
        reuse = reuse or GraspReuse()
        clean = reuse.parked(c.m, c.s, parked)
        arm = np.asarray(arm)
        gray = {c.m.geom(name).id for name in c.positions} - set(arm)
        for name, plan in reuse.grasps(c.s, c.state.xy):
            try:
                cmd = clean.plan(name, plan)
            except Refusal as ex:
                yield {"name": name, "status": str(ex)}
                continue
            hits, discs = clean.sweep(name, cmd, partial(_scan, probe, cmd, arm, gray))
            yield {"name": name, "status": "ok", "blockers": hits, "footprint": discs}
        return
    clean = Checks(c.m, c.s, parked, 0)
    footprint = bindings.bind_footprint(mujoco=mj)._footprint
    for name, plan in grasps(c.s, c.state.xy):
        try:
            cmd = clean.grasp(plan)
        except Refusal as ex:
            yield {"name": name, "status": str(ex)}
            continue
        hits = set()
        discs = set()
        for sample in nominal_frames(probe, cmd):
            for ct in probe.d.contact:
                a, b = ct.geom
                if a in arm and probe.tags[b] in c.positions and b not in arm:
                    hits.add(probe.tags[b])
                if b in arm and probe.tags[a] in c.positions and a not in arm:
                    hits.add(probe.tags[a])
            if sample:
                discs.update(
                    footprint(c.m, probe.d, arm, c.s.r, BOARD, BOARD + c.s.height)
                )
        yield {
            "name": name,
            "status": "ok",
            "blockers": sorted(hits),
            "footprint": sorted(discs),
        }


def grasp_graph(c):
    """One nominal open pregrasp per object, using full arm collisions."""
    probe = Checks(c.m, c.s, c.state, 0)
    graph, invalid = {}, {}
    for name, xy in c.positions.items():
        graph[name] = []
        try:
            q = joints(pick(c.s, [xy], 0.069)[1][1][-1])
            contacts = probe.grasp_contacts(q)
        except Refusal as err:
            invalid[name] = str(err)
            continue
        for ct in contacts:
            a, b = probe.pairs[tuple(ct.geom)]
            if not a.startswith("o") and b in c.positions and b != name:
                graph[name].append(b)
        graph[name] = sorted(set(graph[name]))
    return graph, invalid
