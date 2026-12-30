"""Rigidly attach red at the jaw midpoint, then screen or route extraction."""

from __future__ import annotations
import mujoco
import numpy as np

from shelf_search.robots.so101.runtime.so101_vamp import JointLimitError, solve
from shelf_search.robots.so101.runtime.commands import trajectory as checked_trajectory
from shelf_search.robots.so101.runtime.so101sim import ik, side_primitives, units
from shelf_search.robots.so101.runtime.so101sim.primitives import (
    GRIP_CLOSE,
    Unreachable,
    _grip_rad,
    _retime,
)
from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET, TOPPLE_DEG
from shelf_search.robots.so101.runtime.scoring import rear_extent
from shelf_search.robots.so101.runtime.vamp_pick import _boundaries

ITERATIONS = 300
BOARD_EPS_M = 0.0005


def attachment(env, row):
    """Fixed pose of the cylinder in the wrist body's coordinates."""
    model, inner = env.model, env.env
    data = mujoco.MjData(model)
    data.qpos[:] = env.data.qpos
    data.qpos[inner._qpos_adr] = units.to_rad(row, inner._gripper_range)
    data.qpos[inner._qpos_adr[5]] = _grip_rad(model, side_primitives.GRIP_HOLDING)
    mujoco.mj_kinematics(model, data)
    body = model.site("gripperframe").bodyid.item()
    delta = ik.grasp_point(model, data) - data.xpos[body]
    rot = data.xmat[body].reshape(3, 3)
    inv = np.empty(4)
    mujoco.mju_negQuat(inv, data.xquat[body])
    offset = np.empty(4)
    i = inner._qadr[TARGET]
    mujoco.mju_mulQuat(offset, inv, data.qpos[i + 3 : i + 7])
    return (
        inner._geom[TARGET],
        body,
        rot.T @ delta,
        offset,
        model.geom("shelf_board").id,
    )


def check(env, trajectory, held):
    """Check all sampled arm and payload configurations, including the end extent."""
    model, inner = env.model, env.env
    red = held[0]
    from .so101_vamp import kernel_enabled

    grip = _grip_rad(model, side_primitives.GRIP_HOLDING)
    if kernel_enabled("dense"):
        from .so101_vamp.geometry import carry_collision, workspace

        q = workspace(env).commands(trajectory, inner._gripper_range)
        q[:, 5] = grip
        data, failure = carry_collision(env, q, held, BOARD_EPS_M)
    else:
        q = units.to_rad(trajectory, inner._gripper_range)
        q[:, 5] = grip
        data, failure = _check_rows(env, q, held)
    if failure is not None:
        return False, failure
    extent = rear_extent(*model.geom_size[red, :2], data.geom_xmat[red, 2])
    gap = float(inner.layout.front_x - data.geom_xpos[red, 0] - extent)
    if gap <= 0:
        return False, dict(reason="incomplete", gap=gap)
    # Preserve the environment's arm-only margin (enlarged shelf). Never
    # enlarge the support board for the cylinder resting on it.
    if env._path_hit(trajectory) is not None:
        return False, dict(reason="arm_shelf_margin")
    return True, dict(gap=gap)


def _check_rows(env, q, held):
    model, inner = env.model, env.env
    red, body, offset, quat, board = held
    data = mujoco.MjData(model)
    data.qpos[:] = env.data.qpos
    i = inner._qadr[TARGET]
    arm = inner._arm_ids
    limit = np.cos(np.deg2rad(TOPPLE_DEG))
    for frame, row in enumerate(q):
        data.qpos[inner._qpos_adr] = row
        mujoco.mj_kinematics(model, data)
        mujoco.mju_mulPose(
            data.qpos[i : i + 3],
            data.qpos[i + 3 : i + 7],
            data.xpos[body],
            data.xquat[body],
            offset,
            quat,
        )
        mujoco.mj_fwdPosition(model, data)
        if data.geom_xmat[red, 8] < limit:
            return data, dict(reason="tilt", frame=frame)
        for c in data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if red in (a, b):
                other = b if a == red else a
                if other in arm or (other == board and c.dist >= -BOARD_EPS_M):
                    continue
                reason = "red_collision"
            elif a in arm or b in arm:
                reason = "arm_collision"
            else:
                continue
            return data, dict(
                reason=reason,
                frame=frame,
                pair=[model.geom(a).name, model.geom(b).name],
            )
    return data, None


def _native_plan(env, start, goal, seed, held):
    model = env.model
    qpos = env.data.qpos.copy()
    qpos[env.env._qpos_adr[5]] = _grip_rad(model, side_primitives.GRIP_HOLDING)
    q = units.to_rad([start, goal], env.env._gripper_range)
    try:
        path, meta = solve(
            model,
            qpos,
            q[0, :5],
            q[1, :5],
            seed=int(seed),
            iterations=ITERATIONS,
            attachment=held,
        )
    except JointLimitError:
        return None, dict(status="joint_limit")
    meta.pop("path_rad", None)
    if path is None:
        return None, meta
    path[[0, -1]] = np.radians(np.array([start[:5], goal[:5]], dtype=float))
    out = _retime(path, np.full(len(path), GRIP_CLOSE), max_step=2.0)
    out[[0, -1]] = [start, goal]
    return out, meta


def plan(env, pick_raw, seed=0):
    try:
        pick_raw = checked_trajectory(pick_raw, "pick")
    except ValueError:
        return None, None, dict(status="rejected", reason="invalid_pick")
    if len(pick_raw) < 2:
        return None, None, dict(status="rejected", reason="invalid_pick")
    closed = np.flatnonzero(pick_raw[:, 5] <= GRIP_CLOSE + 0.5)
    if not len(closed):
        return None, None, dict(status="rejected", reason="no_closure")
    first = int(
        np.flatnonzero(pick_raw[:, 5] <= side_primitives.GRIP_HOLDING + 1e-6)[0]
    )
    _, _, lift = _boundaries(pick_raw)
    held = attachment(env, pick_raw[first])
    xy = env.env.cylinder_pose(TARGET)["pos"][:2].copy()
    try:
        pull = side_primitives.pull(
            env.model, env.geo, env.geo.on_ray(xy, env.geo.aisle_x)
        )
    except Unreachable:
        return None, None, dict(status="rejected", reason="pull_ik")
    bridge = side_primitives.bridge(env.model, env.geo, pick_raw[-1], pull)
    ok, nominal = check(env, np.vstack((pick_raw[first:], bridge)), held)
    if ok:
        return pick_raw, pull, dict(status="clear", **nominal)
    # Preserve closure and every closed hold. Replace the lift and both
    # extraction segments as one pull, keeping the original terminal hold.
    route, info = _native_plan(env, pick_raw[lift - 1], pull[-1], seed, held)
    meta = dict(status="rejected", nominal=nominal, planner=info)
    if route is None:
        return None, None, dict(**meta, reason="vamp_" + info["status"])
    new_pick = pick_raw[:lift]
    new_pull = np.vstack((route, pull[-3:]))
    bridge = side_primitives.bridge(env.model, env.geo, new_pick[-1], new_pull)
    ok, detail = check(env, np.vstack((new_pick[first:], bridge)), held)
    if not ok:
        return None, None, dict(**meta, **detail)
    meta.update(status="repaired", **detail)
    return new_pick, new_pull, meta
