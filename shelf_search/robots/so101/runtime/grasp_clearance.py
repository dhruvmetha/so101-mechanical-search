"""Geometry-only grasp dependencies for the frozen direct-retrieval grid.

The planner is deliberately run with the movable gray cylinders parked away
from the shelf.  Each resulting command is then evaluated against a restored
copy of the placed layout.  This is a *configuration-space* query: it never
steps the simulator and makes no claim about a physical replay outcome.
"""

from __future__ import annotations

import mujoco
import numpy as np

from shelf_search.robots.so101.runtime import approach, carry, grasp
from shelf_search.robots.so101.runtime.so101sim import side_primitives, units
from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET


def _park_grays(env):
    """Move free gray bodies out of the model, returning the exact qpos."""
    for number, name in enumerate(env.env.grays):
        adr = env.env._qadr[name]
        # A free joint's translation is first.  Keeping its unit quaternion
        # avoids an invalid pose even in models which normalize it on forward.
        env.data.qpos[adr : adr + 3] = (-1.0 - 0.1 * number, -1.0, 1.0)
        env.data.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(env.model, env.data)


def _plans(env, slot):
    """Return the original and all direct-grid plans on an empty shelf."""
    rows = []
    base, detail = approach.plan(env, int(slot))
    rows.append(
        (
            "original",
            base,
            "ok" if base is not None else detail.get("reason", "rejected"),
        )
    )
    # Match direct27.freeze exactly: the original is followed by 35 variants.
    for variant, plan, status in grasp.alternatives(
        env, 27000 + int(slot), parked=True
    ):
        rows.append((variant.name, plan, "ok" if plan is not None else str(status)))
    return rows


def _footprint(model, data, geoms, radius, floor, top):
    """Project low collision geometry to discs, dilated by the gray radius."""
    for geom in geoms:
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        rot = data.geom_xmat[geom].reshape(3, 3)
        box = model.geom_aabb[geom]
        center = data.geom_xpos[geom] + rot @ box[:3]
        extent = abs(rot[2]) @ box[3:]
        if center[2] - extent > top or center[2] + extent < floor:
            continue
        size = model.geom_size[geom]
        kind = model.geom_type[geom]
        if kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            reach = size[0] + size[1] * np.linalg.norm(rot[:2, 2])
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            reach = size[0]
        else:
            reach = min(np.linalg.norm(box[3:]), np.linalg.norm(abs(rot[:2]) @ box[3:]))
        yield (float(center[0]), float(center[1]), float(radius + reach))


def _contacts(env, pick, pull, *, actual_offset=False):
    """Scan every command for collisions and sample the footprint every other frame."""
    model, inner = env.model, env.env
    from .so101_vamp import kernel_enabled

    native = kernel_enabled("scan")
    if native:
        from .so101_vamp.geometry import workspace

        work = workspace(env)
        data = work.data
    else:
        data = mujoco.MjData(model)
    data.qpos[:] = env.data.qpos
    mujoco.mj_fwdPosition(model, data)
    board = model.geom("shelf_board").id
    floor = data.geom_xpos[board, 2] + model.geom_size[board, 2]
    radius, height = model.geom_size[inner._geom[TARGET], :2]
    arm = set(inner._arm_ids)
    grays = {inner._geom[n]: n for n in inner.grays}
    footprint = set()

    def scan(rows, held=None):
        if native:
            q = work.commands(rows, inner._gripper_range)
            if held is not None:
                q[:, 5] = units.to_rad(
                    [0, 0, 0, 0, 0, side_primitives.GRIP_HOLDING], inner._gripper_range
                )[5]
            names, discs = work.scan(env, q, held, radius, floor, floor + 2 * height)
            footprint.update(map(tuple, discs.tolist()))
            return names
        found = set()
        bodies = arm if held is None else arm | {held[0]}
        for idx, row in enumerate(rows):
            data.qpos[inner._qpos_adr] = units.to_rad(row, inner._gripper_range)
            if held is not None:
                _, body, offset, quat, _ = held
                data.qpos[inner._qpos_adr[5]] = units.to_rad(
                    np.array([0, 0, 0, 0, 0, side_primitives.GRIP_HOLDING]),
                    inner._gripper_range,
                )[5]
                mujoco.mj_kinematics(model, data)
                i = inner._qadr[TARGET]
                mujoco.mju_mulPose(
                    data.qpos[i : i + 3],
                    data.qpos[i + 3 : i + 7],
                    data.xpos[body],
                    data.xquat[body],
                    offset,
                    quat,
                )
            mujoco.mj_fwdPosition(model, data)
            for contact in data.contact:
                a, b = int(contact.geom1), int(contact.geom2)
                if a in grays and b in bodies:
                    found.add(grays[a])
                elif b in grays and a in bodies:
                    found.add(grays[b])
            if idx % 2 == 0 or idx == len(rows) - 1:
                footprint.update(
                    _footprint(model, data, bodies, radius, floor, floor + 2 * height)
                )
        return sorted(found)

    first = approach._held_from(pick)
    held = (grasp.held_transform if actual_offset else carry.attachment)(
        env, pick[first]
    )
    incoming = side_primitives.bridge(model, env.geo, inner.joint_state, pick)
    bridge = side_primitives.bridge(model, env.geo, pick[-1], pull)
    entry = scan(incoming[: len(incoming) - len(pick) + first + 1])
    outgoing = scan(np.vstack((pick[first:], bridge)), held)
    return entry, outgoing, sorted(footprint)


def dependencies(env, slot):
    """Return JSON-ready blocker sets for all 36 frozen direct grasps.

    ``env`` must already hold the placed reset layout.  Its qpos, qvel, time,
    and primitive state are not advanced or otherwise changed by this call.
    """
    root = env.data.qpos.copy()
    try:
        _park_grays(env)
        planned = _plans(env, slot)
    finally:
        env.data.qpos[:] = root
        mujoco.mj_forward(env.model, env.data)
    result = []
    for name, plan, status in planned:
        row = {
            "name": name,
            "blockers": [],
            "approach": [],
            "carry": [],
            "status": status,
        }
        if plan is not None:
            approach, carry, footprint = _contacts(
                env, *plan, actual_offset=name != "original"
            )
            row.update(
                approach=approach,
                carry=carry,
                blockers=sorted(set(approach) | set(carry)),
                status="ok",
                footprint=footprint,
            )
        result.append(row)
    return result
