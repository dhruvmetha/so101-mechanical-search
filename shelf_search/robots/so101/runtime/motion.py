"""VAMP repair for the withdrawal after a single sweep.

The sweep prefix is executed exactly through its end hold.  Only then do we
inspect the *physical* scene and either retain the original withdrawal or use
one collision-free fixed-jaw VAMP route to its original standoff endpoint.
When VAMP cannot route, the original withdrawal is retained.  This makes the
planner an opportunity to remove an exit collision, never a zero-call filter
that removes a candidate which the simulator could have completed.
"""

from __future__ import annotations

import time

import numpy as np

from shelf_search.robots.so101.runtime.entry import _collision
from shelf_search.robots.so101.runtime.so101sim.primitives import GRIP_CLOSE, _retime
from shelf_search.robots.so101.runtime.so101_vamp import JointLimitError
from shelf_search.robots.so101.runtime.vamp_plan import plan as vamp_plan


ITERATIONS = 240


def _grasp_collision(env, trajectory):
    """Red contact is intentional during grasp closure."""
    return _collision(env, trajectory, allow_target=True)


def _route_from_actual_state(env, original, seed, *, dense=False):
    """Keep a clear exit or return a VAMP route to its exact original end."""
    if len(original) == 0:
        return original, {"status": "clear", "frames": 0}

    def check(path):
        if dense:
            from shelf_search.robots.so101.runtime.release import samples

            path = samples(env.env.joint_state, path, env.env._n_substeps)
        return _collision(env, path)

    if dense:
        # Omit consumed reverse waypoints so exit never commands the old contact pose.
        start = np.asarray(env.env.joint_state, dtype=float)
        nearest = np.linalg.norm(original[:, :5] - start[:5], axis=1).argmin()
        original = original[nearest:]
    hit = check(original)
    if hit is None:
        return original, {"status": "clear", "frames": len(original)}
    start = np.asarray(env.env.joint_state, dtype=float)
    start[5] = GRIP_CLOSE
    goal = np.asarray(original[-1], dtype=float).copy()
    goal[5] = GRIP_CLOSE
    try:
        path, info = vamp_plan(env, start, goal, seed=int(seed), iterations=ITERATIONS)
    except JointLimitError as exc:
        return original, {
            "status": "fallback",
            "reason": "joint_limit",
            "error": str(exc),
            "collision": hit,
            "frames": len(original),
        }
    if path is None:
        return original, {
            "status": "fallback",
            "reason": "vamp_" + str(info.get("status", "failed")),
            "collision": hit,
            "planner": info,
            "frames": len(original),
        }
    repaired = _retime(
        np.radians(np.asarray(path[:, :5], dtype=float)), path[:, 5], max_step=2.0
    )
    # The native solver already checks all moving-arm contacts.  Repeat our
    # trajectory checker after retiming, because interpolation creates frames.
    if check(repaired) is not None:
        return original, {
            "status": "fallback",
            "reason": "retime_collision",
            "collision": hit,
            "planner": info,
            "frames": len(original),
        }
    if not np.array_equal(repaired[-1], goal):
        return original, {
            "status": "fallback",
            "reason": "endpoint_changed",
            "collision": hit,
            "planner": info,
            "frames": len(original),
        }
    return repaired, {
        "status": "repaired",
        "collision": hit,
        "planner": info,
        "frames": len(repaired),
    }


class _Withdrawal:
    """Iterate the original bridge and stroke, then plan the exit from live state.

    ShelfPrimitiveEnv.step first checks the original shelf path and then
    executes one frame per yielded row. Its settle loop reads trajectory[-1].
    """

    def __init__(self, env, full, last, seed, motion):
        self.env, self.full, self.last = env, full, last
        self.seed, self.motion = seed, motion

    def __iter__(self):
        yield from self.full[: self.last]
        before = time.process_time()
        tail, info = _route_from_actual_state(
            self.env, self.full[self.last :], self.seed
        )
        self.motion["exit"] = dict(info, cpu=time.process_time() - before)
        if not np.array_equal(tail[-1], self.full[-1]):
            raise AssertionError("changed the withdrawal goal")
        yield from tail

    def __getitem__(self, index):
        assert index == -1
        return self.full[-1]
