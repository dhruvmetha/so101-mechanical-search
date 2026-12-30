"""Geometry-only grasp gate after a physically simulated shelf sweep.

``plan`` deliberately does not call ``env.step``.  It checks the live state
left by the sweep, produces the same pick/pull command arrays as the primitive
environment, and records why a configuration is rejected.  The caller owns a
separate reset-and-physics validation of a selected plan.
"""

from __future__ import annotations

import time

import numpy as np

from shelf_search.robots.so101.runtime.so101sim import side_primitives
from shelf_search.robots.so101.runtime.so101sim.shelf import ACTION_TOLERANCE, TARGET
from shelf_search.robots.so101.runtime.so101sim.primitives import Unreachable, _retime

from shelf_search.robots.so101.runtime.motion import _grasp_collision
from shelf_search.robots.so101.runtime.vamp_pick import _boundaries
from shelf_search.robots.so101.runtime.so101_vamp import JointLimitError
from shelf_search.robots.so101.runtime.vamp_plan import plan as vamp_plan


ITERATIONS = 240


def _held_from(trajectory):
    """First command where the fingers have reached holding aperture."""
    frame = np.flatnonzero(
        np.asarray(trajectory)[:, 5] <= side_primitives.GRIP_HOLDING + 1e-6
    )
    if not len(frame):
        raise ValueError("pick never reaches holding aperture")
    return int(frame[0])


def _route(env, raw, seed):
    """Return an open-jaw path from the live arm state to the grasp goal."""
    goal, close, _ = _boundaries(raw)
    bridge = side_primitives.bridge(env.model, env.geo, env.env.joint_state, raw)
    # The bridge plus the original open approach is legal.  Keep the exact
    # primitive commands, including the closure, lift and aisle retreat.
    held = _held_from(raw)
    close_global = len(bridge) - len(raw) + held
    # This includes the open approach and the physical closure command. The
    # target itself is deliberately exempt because its jaw contact is the
    # intended grasp. Gray and shelf contact are disqualifying at zero margin.
    if _grasp_collision(env, bridge[: close_global + 1]) is None:
        return raw, {
            "status": "clear",
            "goal": int(goal),
            "close": int(close),
            "held": held,
        }

    # Keep the established study-25 query start. The primitive bridge from the
    # live arm to raw[0] is independently screened above.
    start = np.asarray(raw[0], dtype=float)
    target = np.asarray(raw[goal], dtype=float)
    before = time.process_time()
    try:
        route, info = vamp_plan(
            env, start, target, seed=int(seed), iterations=ITERATIONS
        )
    except JointLimitError:
        return None, {
            "status": "rejected",
            "reason": "joint_limit",
            "cpu": time.process_time() - before,
        }
    if route is None:
        return None, {
            "status": "rejected",
            "reason": "vamp_" + str(info.get("status", "failed")),
            "pair": info.get("collision"),
            "cpu": time.process_time() - before,
        }
    route = _retime(
        np.radians(np.asarray(route[:, :5], dtype=float)), route[:, 5], max_step=2.0
    )
    candidate = np.vstack((route[:-1], raw[goal:]))
    full = side_primitives.bridge(env.model, env.geo, env.env.joint_state, candidate)
    # ``raw[goal:]`` is retained verbatim. Locate its fixed first-closed frame
    # in the bridged candidate instead of assuming a bridge length.
    repaired_close = len(full) - len(candidate) + len(route) - 1 + (held - goal)
    if _grasp_collision(env, full[: repaired_close + 1]) is not None:
        return None, {
            "status": "rejected",
            "reason": "retime_collision",
            "cpu": time.process_time() - before,
        }
    if not np.array_equal(candidate[len(route) - 1 :], raw[goal:]):
        raise AssertionError("VAMP grasp repair changed closure or retreat")
    return candidate, {
        "status": "repaired",
        "goal": int(len(route) - 1),
        "close": int(len(route) - 1 + close - goal),
        "held": int(len(route) - 1 + held - goal),
        "cpu": time.process_time() - before,
    }


def plan(env, seed):
    """Return ``((pick, pull), metadata)`` or ``(None, metadata)``.

    ``pick`` and ``pull`` are unbridged command arrays suitable for patching
    ``side_primitives.pick`` and ``side_primitives.pull`` during final physics
    validation.  The returned trajectories have already been checked from the
    present post-sweep state.
    """
    red_xy = env.env.cylinder_pose(TARGET)["pos"][:2].copy()
    meta = {"red_xy": red_xy.tolist(), "status": "rejected"}
    box = env.action_space["xy"]
    if np.abs(red_xy - np.clip(red_xy, box.low, box.high)).max() > ACTION_TOLERANCE:
        return None, {**meta, "reason": "red_outside_action_box"}
    try:
        raw = side_primitives.pick(env.model, env.geo, red_xy, env.open_value)
    except Unreachable as exc:
        return None, {**meta, "reason": "pick_ik", "error": str(exc)}
    pick, route = _route(env, raw, seed)
    meta["approach"] = route
    if pick is None:
        return None, {**meta, "reason": route["reason"]}
    # carry owns the held-red closure/lift/retreat certificate and VAMP
    # repair for extraction. It is a required component of this protocol.
    from shelf_search.robots.so101.runtime import carry

    pick, pull, carry = carry.plan(env, pick, int(seed))
    meta["carry"] = carry
    if pick is None:
        return None, {**meta, "reason": carry.get("reason", "carry_rejected")}
    return (pick, pull), {**meta, "status": "feasible"}
