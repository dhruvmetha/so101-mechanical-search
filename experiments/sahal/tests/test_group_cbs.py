"""Unit tests for common/group_cbs.py's grouping rule and one-agent group problem on hand-made layouts (no
simulation; the module imports MuJoCo-backed code, so run it with the venv's Python). Distances in metres.

    experiments/sahal/.venv/bin/python experiments/sahal/tests/test_group_cbs.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/sahal

from common import cbs, group_cbs  # noqa: E402

H_M = 0.084  # the jaw-tip grouping distance, rounded
TOLERANCE_DEG = group_cbs.GROUP_ANGLE_TOLERANCE_DEG
RADIUS_M = 0.0225


def test_close_and_same_way_join() -> None:
    points = [(0.0, 0.0), (0.06, 0.0), (0.3, 0.0)]
    headings = [math.radians(90), math.radians(100), math.radians(90)]
    assert group_cbs.group_blockers(points, headings, H_M, TOLERANCE_DEG) == [[0, 1], [2]]


def test_opposite_ways_stay_apart() -> None:
    points = [(0.0, 0.0), (0.06, 0.0)]
    assert group_cbs.group_blockers(points, [math.radians(90), math.radians(-90)], H_M, TOLERANCE_DEG) == [[0], [1]]


def test_angle_wraps_and_limits() -> None:
    points = [(0.0, 0.0), (0.06, 0.0)]
    assert group_cbs.group_blockers(points, [math.radians(175), math.radians(-175)], H_M, TOLERANCE_DEG) == [[0, 1]]
    assert group_cbs.group_blockers(points, [0.0, math.radians(31)], H_M, TOLERANCE_DEG) == [[0], [1]]


def test_distance_limit_and_no_heading() -> None:
    points = [(0.0, 0.0), (0.085, 0.0), (0.0, 0.05)]
    headings = [0.0, 0.0, None]
    assert group_cbs.group_blockers(points, headings, H_M, TOLERANCE_DEG) == [[0], [1], [2]]


def test_chain_joins_transitively() -> None:
    points = [(0.0, 0.0), (0.06, 0.0), (0.12, 0.0)]
    headings = [0.0, math.radians(25), math.radians(50)]
    assert group_cbs.group_blockers(points, headings, H_M, TOLERANCE_DEG) == [[0, 1, 2]]


def test_group_problem_union_footprint() -> None:
    """A 2-disc group in an open bay must end with both discs past x = 0.30 and clear of a reserved goal (other
    grays don't limit it); the group's centroid is the agent."""
    def free(xy: np.ndarray) -> bool:
        return bool(0.0 <= xy[0] <= 0.5 and abs(xy[1]) <= 0.3)

    def goal(xy: np.ndarray) -> bool:
        return bool(xy[0] - RADIUS_M >= 0.30)

    base = cbs.Problem(("a", "b", "c"), ((0.1, 0.0), (0.1, 0.06), (0.4, 0.2)), RADIUS_M, (0.0, 0.5, -0.3, 0.3),
                       free, goal)
    positions = {n: np.array(xy) for n, xy in zip(base.names, base.starts_xy)}
    problem, centroid, offsets = group_cbs.group_problem(base, positions, ["a", "b"], [np.array([0.35, -0.1])])
    assert problem.names == ("a b",) and np.allclose(centroid, (0.1, 0.03))
    solution = cbs.solve(problem)
    end = solution.paths["a b"][-1]
    discs = [end + o for o in offsets]
    assert all(d[0] - RADIUS_M >= 0.30 for d in discs)
    keep = 2 * RADIUS_M + group_cbs.GOAL_GAP_M
    assert all(np.linalg.norm(d - (0.35, -0.1)) >= keep for d in discs)
    assert problem.goal(np.array([0.4, 0.17]))  # a member on gray c's spot: other grays don't limit the goal
    assert not problem.goal(np.array([0.36, -0.07]))  # a member 1 cm from the reserved goal


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
