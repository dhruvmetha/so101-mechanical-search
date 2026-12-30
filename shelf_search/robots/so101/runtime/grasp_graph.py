"""Adapt RankSinks (Nakhimovich, Miao & Bekris, ICRA 2023) to one fixed grasp per object."""

import time


def ranks(graph, unavailable, start="cyl_red"):
    """Sum products over simple paths. With one grasp all blocked edges have unit weight."""
    scores = {}

    def walk(node, seen):
        if node in seen or node in unavailable:
            return
        if not graph[node]:
            if node != start:
                scores[node] = scores.get(node, 0) + 1
        for nxt in graph[node]:
            walk(nxt, seen | {node})

    walk(start, set())
    return scores


def sink_order(meta, positions, blockers, steps):
    """Prefer first contact with highest-ranking sink. Preserve bank order for ties."""
    from shelf_search.robots.so101.runtime.dependency import _contacts

    weights = ranks(meta["graph"], meta["invalid"])

    def score(j):
        contacts = _contacts(positions, *steps[j])
        if not contacts:
            return 0
        return weights.get(contacts[0][1], 0)

    return sorted(range(len(steps)), key=score, reverse=True)


def build(pos, env):
    import mujoco
    import numpy as np
    from shelf_search.robots.so101.runtime.so101sim import side_primitives, units
    from shelf_search.robots.so101.runtime.so101sim.primitives import Unreachable

    from shelf_search.robots.so101.runtime.vamp_pick import _boundaries

    probe = env._probe_model
    inner = env.env
    t = time.process_time()
    data = mujoco.MjData(probe)
    geom = {inner._geom[n]: n for n in pos}
    for name, i in inner._qadr.items():
        if name in pos:
            xy = pos[name]
            data.qpos[i : i + 7] = [
                *xy,
                inner.layout.board_z + probe.geom_size[inner._geom[name], 1],
                1,
                0,
                0,
                0,
            ]
        else:
            data.qpos[i : i + 3] = [2.0 + i, 2.0, -1.0]
    graph, invalid = {}, {}
    for name, xy in pos.items():
        deps = set()
        graph[name] = []
        try:
            raw = side_primitives.pick(env.model, env.geo, np.array(xy), env.open_value)
        except Unreachable:
            invalid[name] = "ik"
            continue
        goal, _, _ = _boundaries(raw)
        data.qpos[inner._qpos_adr] = units.to_rad(
            raw[goal].astype(float), inner._gripper_range
        )
        mujoco.mj_fwdPosition(probe, data)
        for a, b in data.contact.geom:
            if b in inner._arm_ids:
                a, b = b, a
            if a not in inner._arm_ids:
                continue
            if b in inner._shelf_ids:
                invalid[name] = "shelf"
            if b in geom and geom[b] != name:
                deps.add(geom[b])
        graph[name] = sorted(deps)
    return dict(
        graph=graph,
        invalid=invalid,
        ranks=ranks(graph, invalid),
        cpu=time.process_time() - t,
    )
