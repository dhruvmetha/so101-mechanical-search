"""Static SO-101 certificates and physical distances on bridged retrieval paths."""

from itertools import combinations, product

import mujoco
import numpy as np

from . import carry, convex, grasp
from .commands import trajectory
from .entry import _collision
from .so101sim import side_primitives as sp
from .so101sim import units
from .so101sim.grasp import jaw_geom_ids
from .so101sim.shelf import TARGET


def _pairs(env, closing, held):
    """Collision shapes only. Exclude adjacent/welded links and the base joint."""
    m, inner = env.model, env.env
    arm = sorted(
        i for i in inner._arm_ids if m.geom_contype[i] or m.geom_conaffinity[i]
    )
    red = inner._geom[TARGET]
    obstacles = inner._shelf_ids | (inner._cyl_geoms - {red}) | {m.geom("base_box").id}
    excluded = set(m.exclude_signature)
    weld = m.body_weldid
    pairs = []
    for a, b in (*combinations(arm, 2), *product(arm, sorted(obstacles))):
        i, j = sorted((int(m.geom_bodyid[a]), int(m.geom_bodyid[b])))
        if (i << 16) + j in excluded or weld[i] == weld[j]:
            continue
        if weld[i] and weld[j] and weld[i] == weld[m.body_parentid[weld[j]]]:
            continue
        pairs.append((a, b))
    jaws = set(jaw_geom_ids(m)) if closing else set()
    if closing:
        # Unnamed convex jaw meshes also participate in grasp contact.
        jaw_bodies = {m.geom_bodyid[i] for i in jaws}
        jaws.update(
            i
            for i in arm
            if m.geom_bodyid[i] in jaw_bodies
            and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
        )
    pairs.extend((a, red) for a in arm if a not in jaws)
    if held:
        # Red is supported at acquisition. carry.check enforces BOARD_EPS_M.
        pairs.extend((red, b) for b in sorted(obstacles - {m.geom("shelf_board").id}))
    return np.array(pairs).T


def _nearest(model, data, pairs, best):
    """Prune only by a conservative lower bound from world-space bounding boxes."""
    a, b = pairs
    box = model.geom_aabb
    rotation = data.geom_xmat.reshape(-1, 3, 3)
    center = data.geom_xpos + np.einsum("ijk,ik->ij", rotation, box[:, :3])
    radius = np.einsum("ijk,ik->ij", abs(rotation), box[:, 3:])
    gap = abs(center[a] - center[b]) - radius[a] - radius[b]
    lower = gap.max(axis=1)
    possible = np.flatnonzero(lower <= best + 1e-9)
    # Tighten using the local axes of both boxes. In particular, MuJoCo
    # 3.8.1 can return spurious zero for separated near-parallel boxes.
    for x, y in ((a, b), (b, a)):
        i, j = x[possible], y[possible]
        axes = rotation[i].transpose(0, 2, 1)
        delta = np.einsum("ijk,ik->ij", axes, center[i] - center[j])
        extent = np.einsum("ijk,ik->ij", abs(axes @ rotation[j]), box[j, 3:])
        lower[possible] = np.maximum(
            lower[possible], (abs(delta) - box[i, 3:] - extent).max(axis=1)
        )
        possible = possible[lower[possible] <= best + 1e-9]
    pair = None
    for k in possible:
        if lower[k] > best + 1e-9:
            continue
        # Use the current best as the cutoff. A returned cutoff does not
        # constitute a measured distance.
        i, j = int(a[k]), int(b[k])
        d = convex.distance(model, data, i, j, best)
        if not np.isfinite(d):
            raise ValueError("unresolved SO-101 geometry distance")
        if d < best:
            best, pair = d, [i, j]
    return best, pair


def _measure(env, rows, close, held_from, attachment):
    model, inner = env.model, env.env
    data = mujoco.MjData(model)
    data.qpos[:] = env.data.qpos
    red, body, offset, quat, _ = attachment
    i = inner._qadr[TARGET]
    # Seed with a real upper bound from the last open approach pose.
    data.qpos[inner._qpos_adr] = units.to_rad(rows[close - 1], inner._gripper_range)
    mujoco.mj_kinematics(model, data)
    tip = model.geom("fixed_jaw_sph_tip1").id
    delta = data.geom_xmat[red].reshape(3, 3).T @ (
        data.geom_xpos[tip] - data.geom_xpos[red]
    )
    radial = np.linalg.norm(delta[:2]) - model.geom_size[red, 0]
    axial = abs(delta[2]) - model.geom_size[red, 1]
    upper = np.hypot(max(radial, 0), max(axial, 0))
    best = upper + 1e-6
    witness = {}
    phases = (
        ("approach", 0, close),
        ("closure", close, held_from),
        ("carry", held_from, len(rows)),
    )
    for phase, start, end in phases:
        held = phase == "carry"
        pairs = _pairs(env, phase != "approach", held)
        for frame in range(start, end):
            data.qpos[inner._qpos_adr] = units.to_rad(rows[frame], inner._gripper_range)
            mujoco.mj_kinematics(model, data)
            if held:
                mujoco.mju_mulPose(
                    data.qpos[i : i + 3],
                    data.qpos[i + 3 : i + 7],
                    data.xpos[body],
                    data.xquat[body],
                    offset,
                    quat,
                )
                mujoco.mj_kinematics(model, data)
            best, pair = _nearest(model, data, pairs, best)
            if pair is not None:
                witness = {"phase": phase, "frame": frame, "pair": pair}
            if best <= 0:
                reason = (
                    "payload_collision"
                    if held and red in pair
                    else phase + "_collision"
                )
                return dict(status=reason, **witness)
    if not witness:
        raise ValueError("no measured clearance")
    return dict(status="feasible", clearance_m=best, **witness)


def validate(env, commands):
    """Check the actual command rows including bridges, then score physical shapes.

    A closed servo command continues to squeeze. As in carry.check, the object
    stops the modeled fingers at GRIP_HOLDING. Keep the command shelf check too.
    """
    pick, pull = (
        trajectory(v, name) for v, name in zip(commands, ("pick", "pull"), strict=True)
    )
    initial = env.env.joint_state
    full = sp.bridge(env.model, env.geo, initial, pick)
    tail = sp.bridge(env.model, env.geo, pick[-1], pull)
    rows = np.vstack((initial, full, tail))
    changes = np.flatnonzero(pick[:, 5] < pick[0, 5])
    closed = np.flatnonzero(pick[:, 5] <= sp.GRIP_HOLDING)
    if not len(changes) or not len(closed):
        return {"status": "missing_closure"}
    offset = 1 + len(full) - len(pick)
    close, first = offset + int(changes[0]), offset + int(closed[0])
    if np.any(rows[first:, 5] > sp.GRIP_HOLDING) or not np.any(
        pick[:, 5] <= sp.GRIP_CLOSE + 0.5
    ):
        return {"status": "lost_closure"}
    if _collision(env, rows[:close]):
        return {"status": "approach_collision"}
    shut = offset + int(np.flatnonzero(pick[:, 5] <= sp.GRIP_CLOSE + 0.5)[0])
    if _collision(env, rows[close : shut + 1], allow_target=True):
        return {"status": "closure_collision"}
    # Use the actual red center even for nominal paths. The original nominal
    # planner's midpoint certificate remains an additional hard constraint.
    held = grasp.held_transform(env, rows[first])
    ok, detail = carry.check(env, rows[first:], held)
    if not ok:
        return dict(status="carry_" + detail["reason"], **detail)
    rows[first:, 5] = sp.GRIP_HOLDING
    if env._path_hit(rows[first:]) is not None:
        return {"status": "carry_arm_shelf_margin"}
    return _measure(env, rows, close, first, held)
