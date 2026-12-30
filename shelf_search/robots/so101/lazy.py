"""Cheap geometric proposal checks for SO-101 straight sweeps."""

import math

import mujoco

from .runtime.common.shelf_env import (
    PUSH_START_GAP_M,
    PUSH_START_SEARCH_M,
    PUSH_START_TOLERANCE_M,
    TARGET,
)
from .runtime.skills import sweep
from .runtime.so101sim import ik, side_primitives
from .runtime.so101sim.primitives import GRIP_CLOSE, Unreachable, _grip_rad


class _Hand:
    """A closed, level hand and its collision geoms in a reference approach."""

    def __init__(self, env):
        self.model = model = env.model
        self.data = mujoco.MjData(model)
        self.grip = _grip_rad(model, GRIP_CLOSE)
        self.pan = env.base_geometry.pan_xy
        layout = env.env.layout
        x = (layout.front_x + layout.back_x) / 2
        work = ik.side_workspace(model)
        q, info = ik.solve_side(
            model,
            (x, self.pan[1], layout.board_z + sweep.SWEEP_HEIGHTS_M[0]),
            gripper=self.grip,
            restarts=0,
            _workspace=work,
        )
        if not side_primitives._ok(info):
            raise Unreachable("No level IK at the reference shelf position")
        self.data.qpos[work.qpos] = q
        self.data.qpos[work.grip] = self.grip
        mujoco.mj_kinematics(model, self.data)
        self.tip = ik.grasp_point(model, self.data)
        hand = model.body("gripper").id
        bodies = model.geom_bodyid
        self.geoms = tuple(
            g for g in sorted(env.env._arm_ids)
            if bodies[g] == hand or model.body_parentid[bodies[g]] == hand
        )
        if not self.geoms:
            raise ValueError("SO-101 has no hand collision geometry")

    def clear(self, obj, forward, lateral, vertical, low_approach_m):
        # Translate the object in the hand's frame for distance queries. Along
        # the low approach its forward coordinate decreases to the endpoint.
        # Sample that endpoint plus where each hand geom's centre passes it.
        model, data = self.model, self.data
        pos = data.geom_xpos[obj]
        pos[1] = self.tip[1] + lateral
        pos[2] = self.tip[2] + vertical
        x = self.tip[0] + forward
        for g in self.geoms:
            if not (
                model.geom_contype[g] & model.geom_conaffinity[obj]
                or model.geom_conaffinity[g] & model.geom_contype[obj]
            ):
                continue
            pos[0] = x
            if (
                mujoco.mj_geomDistance(model, data, g, obj, PUSH_START_GAP_M, None)
                < PUSH_START_GAP_M
            ):
                return False
            closest = min(max(data.geom_xpos[g, 0], x), x + low_approach_m)
            if closest != x:
                pos[0] = closest
                if (
                    mujoco.mj_geomDistance(model, data, g, obj, PUSH_START_GAP_M, None)
                    < PUSH_START_GAP_M
                ):
                    return False
        return True


def distance(
    env, cylinder_xy, heading_rad, height_above_board_m, cylinder=TARGET
) -> float:
    """Estimate backing distance in metres for 5 mm clearance to the cylinder.

    The estimate uses the low approach and closed hand at a fixed level pose.
    If the search interval contains no clear offset, return its upper bound.
    """
    hand = getattr(env, "_lazy_sweep_hand", None)
    if hand is None or hand.model is not env.model:
        env._lazy_sweep_hand = hand = _Hand(env)
    model = env.model
    obj = env.env._geom[cylinder]
    radius = float(model.geom_size[obj, 0])
    layout = env.env.layout
    vertical = env.data.geom_xpos[obj, 2] - (layout.board_z + height_above_board_m)
    world_rotation = env.data.geom_xmat[obj].reshape(3, 3)
    reference_rotation = hand.data.geom_xmat[obj].reshape(3, 3)
    reference_rotation[2] = world_rotation[2]
    x, y = cylinder_xy - hand.pan
    ux, uy = math.cos(heading_rad), math.sin(heading_rad)
    # The side IK keeps the closed jaws level and approximately radial from
    # the pan axis. The stroke direction does not determine tool yaw.
    low, high = radius, radius + PUSH_START_SEARCH_M
    while high - low > PUSH_START_TOLERANCE_M:
        back = (low + high) / 2
        sx, sy = x - back * ux, y - back * uy
        norm = math.hypot(sx, sy)
        if norm == 0:
            return high
        rx, ry = sx / norm, sy / norm
        reference_rotation[0] = rx * world_rotation[0] + ry * world_rotation[1]
        reference_rotation[1] = rx * world_rotation[1] - ry * world_rotation[0]
        approach = 0.0
        if rx > 0:
            approach = max(0.0, (sx - (layout.front_x - hand.pan[0])) / rx)
        if hand.clear(
            obj,
            back * (ux * rx + uy * ry),
            back * (uy * rx - ux * ry),
            vertical,
            approach,
        ):
            high = back
        else:
            low = back
    return high


def accepts(env, a, b) -> bool:
    """Check board bounds and closed-grip endpoint reach at a common height."""
    layout = env.env.layout
    if not layout.on_board(a) or not layout.on_board(b) or tuple(a) == tuple(b):
        return False
    model = env.model
    work = ik.side_workspace(model)
    grip = _grip_rad(model, GRIP_CLOSE)
    return any(
        all(
            side_primitives._ok(
                ik.solve_side(
                    model,
                    (*xy, layout.board_z + height),
                    gripper=grip,
                    restarts=0,
                    max_iters=32,
                    _workspace=work,
                )[1]
            )
            for xy in (a, b)
        )
        for height in sweep.SWEEP_HEIGHTS_M
    )
