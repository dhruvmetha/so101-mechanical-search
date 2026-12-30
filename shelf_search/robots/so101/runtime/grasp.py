"""Direct side grasp variants for the wide-cylinder SO-101 shelf."""

import mujoco
import numpy as np

from shelf_search.robots.so101.runtime import carry
from shelf_search.robots.so101.runtime.entry import _collision
from shelf_search.robots.so101.runtime.grasp_grid import OPENINGS, variants
from shelf_search.robots.so101.runtime.motion import _grasp_collision
from shelf_search.robots.so101.runtime.so101sim import ik, units
from shelf_search.robots.so101.runtime.so101sim import side_primitives as sp
from shelf_search.robots.so101.runtime.so101sim.primitives import (
    GRIP_CLOSE,
    Unreachable,
    _grip_rad,
    _retime,
)
from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET
from shelf_search.robots.so101.runtime.vamp_pick import _boundaries
from shelf_search.robots.so101.runtime.vamp_plan import plan as vamp_plan

from .so101_vamp import JointLimitError


def _pitch_workspace(env):
    """One scratch state per fixed-layout grid. Every solve resets all five joints."""
    m = env.model
    d = mujoco.MjData(m)
    d.qpos[:] = env.data.qpos
    adr = env.env._qpos_adr
    d.qpos[adr[5]] = _grip_rad(m, sp.GRIP_PLAN)
    joints = [m.joint(n).id for n in ik.ARM_JOINTS]
    low, high = m.jnt_range[joints].T
    dof = m.jnt_dofadr[joints]
    tip = [m.geom(n).id for n in ik.JAW_TIP_GEOMS]
    left, right = np.empty((2, 3, m.nv))
    return d, adr, low, high, dof, tip, left, right, 0.000025 * np.eye(3)


def solve_pitch(env, pos, reference, pitch, *, workspace=None):
    """Keep jaws horizontal and constrain lift + elbow + wrist to the desired pitch."""
    m = env.model
    if workspace is None:
        workspace = _pitch_workspace(env)
    d, adr, low, high, dof, tip, left, right, damping = workspace
    target = np.radians(pitch)
    for branch in (None, 1.0, -0.7):
        q = np.radians(np.array(reference[:5], float))
        if branch is not None:
            q[1] += (q[2] - branch) * 0.5
            q[2] = branch
        for _ in range(32):
            q[3] = target - q[1] - q[2]
            d.qpos[adr[:5]] = q
            mujoco.mj_kinematics(m, d)
            err = pos - 0.5 * (d.geom_xpos[tip[0]] + d.geom_xpos[tip[1]])
            if np.linalg.norm(err) < 0.0001:
                if np.any(q < low) or np.any(q > high):
                    break
                R = d.site("gripperframe").xmat.reshape(3, 3)
                if not (abs(R[2, 0] + np.sin(target)) < 0.001 and abs(R[2, 2]) < 0.001):
                    raise RuntimeError("IK violated gripper orientation")
                return np.degrees(q)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacGeom(m, d, left, None, tip[0])
            mujoco.mj_jacGeom(m, d, right, None, tip[1])
            J = (left[:, dof] + right[:, dof]) * 0.5
            J[:, 1:3] -= J[:, 3:4]
            J = J[:, :3]
            delta = J.T @ np.linalg.solve(J @ J.T + damping, err)
            q[:3] += delta * min(1.0, 0.25 / max(1e-9, np.abs(delta).max()))
    return None


def held_transform(env, closed):
    """Use the real center of red, including its offset from the jaw midpoint."""
    m = env.model
    d = mujoco.MjData(m)
    d.qpos[:] = env.data.qpos
    d.qpos[env.env._qpos_adr] = units.to_rad(closed, env.env._gripper_range)
    mujoco.mj_kinematics(m, d)
    geom, body, _, quat, board = carry.attachment(env, closed)
    center = d.qpos[env.env._qadr[TARGET] :][:3]
    return (
        geom,
        body,
        d.xmat[body].reshape(3, 3).T @ (center - d.xpos[body]),
        quat,
        board,
    )


def frames(rows):
    rows = np.array(rows, float)
    return _retime(np.radians(rows[:, :5]), rows[:, 5], max_step=2.0)


def plan(env, initial, q, end, opening, seed, *, pulls=None):
    """Plan an open approach and a closed extraction, with no dynamics."""
    m = env.model
    first = initial.copy()
    first[5] = opening
    goal = np.r_[q, opening]
    hit = _collision(env, [goal])
    if hit:
        return None, "goal_" + hit[1]
    route, log = vamp_plan(env, first, goal, seed=seed, iterations=300)
    if route is None:
        return None, "approach_" + log["status"]
    closed = np.r_[q, GRIP_CLOSE]
    pick = frames([*route, *([goal] * 3), *([closed] * 9)])
    approach = sp.bridge(m, env.geo, env.env.joint_state, pick)
    close = np.flatnonzero(approach[:, 5] == opening)[-1]
    if _collision(env, approach[: close + 1]) or _grasp_collision(
        env, approach[close:]
    ):
        return None, "approach_check"
    if end is None:
        return None, "end_ik"
    # The two apertures can lead to the same closed state. Reuse only in
    # the synchronous parked scan, never across live generator yields.
    if pulls is None:
        pull, status = _pull(env, closed, end, pick[-1], seed)
    else:
        key = (closed.tobytes(), end.tobytes(), pick[-1].tobytes(), seed)
        if key not in pulls:
            pulls[key] = _pull(env, closed, end, pick[-1], seed)
        pull, status = pulls[key]
        if pull is not None:
            pull = pull.copy()
    return (None if pull is None else (pick, pull)), status


def _pull(env, closed, end, last, seed):
    held = held_transform(env, closed)
    route, log = carry._native_plan(env, closed, np.r_[end, GRIP_CLOSE], seed, held)
    if route is None:
        return None, "carry_" + log["status"]
    pull = np.vstack([route, *([route[-1]] * 3)])
    bridge = sp.bridge(env.model, env.geo, last, pull)
    ok, info = carry.check(env, np.vstack([last, bridge]), held)
    if not ok:
        return None, "carry_" + info["reason"]
    return pull, "accepted"


def _level_seed(env, xy):
    """Orient the level IK seed using the actual wrist mounting offset."""
    m = env.model
    data = mujoco.MjData(m)
    data.qpos[env.env._qpos_adr[:5]] = 0
    mujoco.mj_kinematics(m, data)
    _, up, side = data.site("gripperframe").xmat.reshape(3, 3)[2]
    dx, dy = xy - env.geo.pan_xy
    return np.degrees([np.arctan2(dy, dx), 0, 1.4, -1.4, np.arctan2(-side, up)])


def alternatives(env, seed, *, extension_mm=0, recover_ik=False, parked=False):
    """Yield one geometric attempt at a time. The caller controls stopping and replay."""
    if extension_mm not in (0, 8):
        raise ValueError("Unsupported pull extension")
    xy = env.env.cylinder_pose(TARGET)["pos"][:2].copy()
    try:
        raw = sp.pick(env.model, env.geo, xy, env.open_value)
        initial, reference = raw[0], raw[_boundaries(raw)[0]]
    except Unreachable:
        if not recover_ik:
            return
        reference = _level_seed(env, xy)
        initial = env.env.joint_state.copy()
    try:
        ending = sp.pull(env.model, env.geo, env.geo.on_ray(xy, env.geo.aisle_x))[-1]
    except Unreachable:
        if not recover_ik:
            return
        ending = reference
    narrow = sp.side_open_value(env.model, 0.050)
    if (env.open_value, narrow) != OPENINGS:
        raise ValueError("Gripper calibration differs from the frozen grid")
    target = env.geo.on_ray(xy, env.geo.standoff_x - extension_mm / 1000)
    workspace = _pitch_workspace(env) if parked else None
    pulls = {} if parked else None
    previous = None
    for variant in variants(env.open_value, narrow):
        # Both apertures share the same two IK solutions.
        if previous != (variant.pitch, variant.height):
            previous = (variant.pitch, variant.height)
            dz = (variant.height - 25) / 1000
            q = solve_pitch(
                env,
                np.r_[xy, env.geo.grasp_z + dz],
                reference,
                variant.pitch,
                workspace=workspace,
            )
            end = None
            if q is not None:
                end = solve_pitch(
                    env,
                    np.r_[target, env.geo.carry_z + dz + 0.008],
                    ending,
                    max(0, variant.pitch - 14),
                    workspace=workspace,
                )
        if q is None:
            yield variant, None, "ik"
        else:
            try:
                result = plan(env, initial, q, end, variant.opening, seed, pulls=pulls)
            except JointLimitError:
                if not recover_ik:
                    raise
                result = None, "joint_limit"
            yield variant, *result
