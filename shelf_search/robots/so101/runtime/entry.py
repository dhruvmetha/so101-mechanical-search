"""Collision-free VAMP entry for an otherwise unchanged shelf sweep."""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
from shelf_search.robots.so101.runtime.so101sim import side_primitives, units
from shelf_search.robots.so101.runtime.so101sim.primitives import GRIP_CLOSE, _retime

from shelf_search.robots.so101.runtime.scoring import stroke_frames
from shelf_search.robots.so101.runtime.so101_vamp import JointLimitError
from shelf_search.robots.so101.runtime.vamp_plan import plan as vamp_plan

# Entry repair is screening, not a second expensive sweep search.
ITERATIONS = 120


def _collision(env, trajectory, *, allow_target=False):
    """First arm/cylinder-or-shelf contact along the command trajectory."""
    from .so101_vamp import kernel_enabled

    if kernel_enabled("dense"):
        from .so101_vamp.geometry import Query, collision

        return collision(
            env, trajectory, Query.APPROACH if allow_target else Query.ENTRY
        )
    model = env._probe_model
    data = mujoco.MjData(model)
    data.qpos[:] = env.data.qpos
    inner = env.env
    arm = set(inner._arm_ids)
    forbidden = set(inner._cyl_geoms) | set(inner._shelf_ids)
    if allow_target:
        from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET

        forbidden.discard(inner._geom[TARGET])
    for frame, row in enumerate(trajectory):
        q = units.to_rad(np.asarray(row, dtype=float), inner._gripper_range)
        # Include the changing jaw opening on the bridge, before the closed-jaw entry.
        data.qpos[inner._qpos_adr] = q
        # This is a static contact query.  Kinematics followed by MuJoCo's
        # collision stage produces the same contact state without velocity,
        # actuator, sensor, or dynamics work.
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        for contact in data.contact[: data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if (a in arm and b in forbidden) or (b in arm and a in forbidden):
                other = b if a in arm else a
                return frame, model.geom(other).name or f"geom_{other}"
    return None


def _boundaries(env, plan, bridge):
    """First-stroke and final-end-hold indices in ``plan.trajectory``."""
    first, last = stroke_frames(env, plan, bridged=bridge)
    offset = len(bridge) - len(plan.trajectory)
    first, last = first - offset - 1, last - offset - 1
    if not (0 <= first <= last < len(plan.trajectory)):
        raise ValueError("could not locate sweep stroke")
    return first, last


def _reject(plan, reason):
    return dataclasses.replace(plan, refused="entry_" + reason), {
        "status": "rejected",
        "reason": reason,
    }


def route(env, plan, seed):
    """Check a sweep entry, or replace only that entry with a VAMP route.

    The retained suffix starts at the original first stroke command.  Thus its
    contact timing, two end-hold commands, exit, and all command values are
    exactly those from ``sweep.sweep_between``.
    """
    if plan.refused is not None:
        raise ValueError("entry.route expects a non-refused sweep plan")
    if plan.trajectory is None or len(plan.trajectory) < 2:
        return _reject(plan, "invalid_plan")

    bridge = side_primitives.bridge(
        env.model, env.geo, env.env.joint_state, plan.trajectory
    )
    try:
        first, last = _boundaries(env, plan, bridge)
    except (ValueError, StopIteration):
        return _reject(plan, "stroke_boundary")

    # Monitor.apply observes a command before its frame counter advances.
    # ``stroke_frames`` is one-based, so the commanded start frame is still
    # entry and must be checked; the following command is actual stroke.
    entry = bridge[: len(bridge) - len(plan.trajectory) + first + 1]
    if _collision(env, entry) is None:
        return plan, {"status": "clear"}

    current = np.asarray(env.env.joint_state, dtype=float)
    current[5] = GRIP_CLOSE
    target = np.asarray(plan.trajectory[first], dtype=float).copy()
    target[5] = GRIP_CLOSE
    try:
        path, info = vamp_plan(
            env, current, target, seed=int(seed), iterations=ITERATIONS
        )
    except JointLimitError:
        return _reject(plan, "vamp_joint_limit")
    if path is None:
        return _reject(plan, "vamp_" + str(info.get("status", "failed")))

    repair = _retime(
        np.radians(np.asarray(path[:, :5], dtype=float)), path[:, 5], max_step=2.0
    )
    # Drop VAMP's duplicated goal and retain the original first stroke frame.
    merged = np.vstack((repair[:-1], plan.trajectory[first:]))
    new_first = len(repair) - 1
    candidate = dataclasses.replace(plan, trajectory=merged, slow_frames=last - first)
    repaired_bridge = side_primitives.bridge(
        env.model, env.geo, env.env.joint_state, candidate.trajectory
    )
    repaired_entry = repaired_bridge[
        : len(repaired_bridge) - len(candidate.trajectory) + new_first + 1
    ]
    if _collision(env, repaired_entry) is not None:
        return _reject(plan, "vamp_collision")
    if _boundaries(env, candidate, repaired_bridge) != (
        new_first,
        new_first + last - first,
    ):
        return _reject(plan, "phase_changed")
    # Guard the invariant explicitly: no accidental retiming of stroke/exit.
    if not np.array_equal(candidate.trajectory[new_first:], plan.trajectory[first:]):
        return _reject(plan, "suffix_changed")
    return candidate, {"status": "repaired"}
