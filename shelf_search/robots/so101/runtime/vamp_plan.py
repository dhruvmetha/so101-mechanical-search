"""Adapt the shelf's LeRobot command coordinates to VAMP's five radians."""

import numpy as np

from shelf_search.robots.so101.runtime.so101sim import units
from shelf_search.robots.so101.runtime.so101_vamp import arm_geometry, solve


def plan(env, start, goal, *, seed=0, iterations=1200):
    endpoints = np.asarray([start, goal], dtype=float)
    if endpoints.shape != (2, 6) or not np.isfinite(endpoints).all():
        raise ValueError("Expected two finite six-column commands")
    if not 0 <= start[5] <= 100 or start[5] != goal[5]:
        raise ValueError("Expected a fixed gripper opening during approach")
    # The repo's own planning copy includes a 6 mm shelf clearance.
    model = env._probe_model
    if set(arm_geometry(model)) != set(env.env._arm_ids):
        raise ValueError("SO-101 collision geometry disagrees with the shelf evaluator")
    qpos = env.data.qpos.copy()
    pair = units.to_rad([start, goal], env.env._gripper_range)
    qpos[model.joint("gripper").qposadr.item()] = pair[0, 5]
    path, meta = solve(model, qpos, *pair[:, :5], seed=seed, iterations=iterations)
    meta["endpoints_deg"] = np.asarray([start, goal]).tolist()
    if path is None:
        return None, meta
    result = np.column_stack([np.degrees(path), np.full(len(path), start[5])])
    result[[0, -1]] = [start, goal]
    return result, meta
