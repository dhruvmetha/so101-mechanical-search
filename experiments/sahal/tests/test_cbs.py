"""Unit tests for common/cbs.py on small abstract problems (no MuJoCo). The corridor is the strip |y| < CORRIDOR_HALF_M
along x; a disc is out of the way when it doesn't overlap it.

    experiments/sahal/.venv/bin/python experiments/sahal/tests/test_cbs.py     # or pytest, if installed
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/sahal

from common import cbs  # noqa: E402

RADIUS_M = 0.02
CORRIDOR_HALF_M = 0.03


def strip_problem(starts: dict[str, tuple[float, float]], bounds: tuple[float, float, float, float],
                  failed_goals: dict | None = None, obstacle_xy: tuple[float, float] | None = None) -> cbs.Problem:
    """Discs of RADIUS_M inside `bounds`, kept 2 r from `obstacle_xy` if given; goal: clear of the strip."""
    x_min, x_max, y_min, y_max = bounds

    def free(xy: np.ndarray) -> bool:
        inside = x_min <= xy[0] <= x_max and y_min <= xy[1] <= y_max
        return inside and (obstacle_xy is None or np.linalg.norm(xy - obstacle_xy) >= 2 * RADIUS_M)

    def goal(xy: np.ndarray) -> bool:
        return abs(xy[1]) >= CORRIDOR_HALF_M + RADIUS_M - 1e-9

    return cbs.Problem(tuple(starts), tuple(starts.values()), RADIUS_M, bounds, free, goal,
                       failed_goals=failed_goals or {})


def assert_valid(problem: cbs.Problem, solution: cbs.Solution) -> None:
    """Every path ends on a goal, uses unit moves on free cells, and no two discs overlap at a step or half step,
    except two agents both still where they started."""
    paths = solution.paths
    length = max(len(p) for p in paths.values())
    padded = {n: np.vstack([p, np.repeat(p[-1:], length - len(p), axis=0)]) for n, p in paths.items()}
    for name, path in paths.items():
        assert problem.goal(path[-1]), f"{name} ends in the corridor at {path[-1]}"
        steps = np.abs(np.diff(path, axis=0)).sum(axis=1)
        assert np.all((steps < 1e-9) | (np.abs(steps - problem.grid_m) < 1e-9)), f"{name} jumps"
        assert all(problem.free(xy) or np.allclose(xy, path[0]) for xy in path), f"{name} leaves the free cells"
    names = list(paths)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            home = np.all(np.isclose(padded[a], padded[a][0]), axis=1) & np.all(np.isclose(padded[b], padded[b][0]), axis=1)
            apart = np.linalg.norm(padded[a] - padded[b], axis=1)
            assert np.all((apart >= 2 * RADIUS_M - 1e-9) | home), f"{a} and {b} overlap"
            middle = np.linalg.norm((padded[a][1:] + padded[a][:-1]) / 2 - (padded[b][1:] + padded[b][:-1]) / 2, axis=1)
            assert np.all(middle >= 2 * RADIUS_M - 1e-9), f"{a} and {b} overlap between steps"


def test_two_blockers_side_by_side_leave_to_opposite_sides() -> None:
    """Two blockers in the corridor, nothing else: each goes out the shortest way, without touching the other."""
    problem = strip_problem({"a": (0.10, 0.015), "b": (0.10, -0.03)}, (0.05, 0.15, -0.12, 0.12))
    solution = cbs.solve(problem)
    assert solution is not None
    assert_valid(problem, solution)
    assert solution.paths["a"][-1][1] > 0 and solution.paths["b"][-1][1] < 0
    assert solution.costs == {"a": 4.0, "b": 2.0}  # 0.015 -> 0.055 and -0.03 -> -0.05, 1 cm a step


def test_outside_agent_moves_only_when_it_must() -> None:
    """The blocker's only way out (a narrow bay, no room on the right) goes through a gray standing outside the
    corridor, which must step aside; with room on the right as well, it stays put."""
    starts = {"blocker": (0.10, 0.0), "outside": (0.10, 0.06)}
    narrow = strip_problem(starts, (0.08, 0.12, -0.03, 0.14))
    solution = cbs.solve(narrow)
    assert solution is not None
    assert_valid(narrow, solution)
    assert solution.costs["outside"] > 0 and solution.movers()[0] in starts

    roomy = strip_problem(starts, (0.08, 0.12, -0.12, 0.14))
    solution = cbs.solve(roomy)
    assert solution is not None
    assert_valid(roomy, solution)
    assert solution.costs["outside"] == 0 and solution.movers() == ["blocker"]


def test_three_agents_around_an_obstacle() -> None:
    """Two blockers in a row along the corridor and one gray outside, the red as an obstacle behind them."""
    problem = strip_problem({"a": (0.08, 0.0), "c": (0.125, 0.005), "b": (0.10, 0.07)}, (0.05, 0.17, -0.12, 0.12),
                            obstacle_xy=(0.17, 0.0))
    solution = cbs.solve(problem)
    assert solution is not None
    assert_valid(problem, solution)
    assert set(solution.movers()) >= {"a", "c"}


def test_failed_goal_penalty_sends_the_agent_elsewhere() -> None:
    """E-M4M: penalising the goal the agent first chose makes it pick another one."""
    starts = {"a": (0.10, 0.005)}
    bounds = (0.05, 0.15, -0.12, 0.12)
    first = cbs.solve(strip_problem(starts, bounds))
    assert first is not None
    goal = tuple(first.paths["a"][-1])
    second = cbs.solve(strip_problem(starts, bounds, failed_goals={"a": [goal]}))
    assert second is not None
    assert np.linalg.norm(second.paths["a"][-1] - goal) > cbs.FAILED_GOAL_RADIUS_M
    assert second.costs["a"] < cbs.FAILED_GOAL_PENALTY_STEPS  # a goal elsewhere, not the penalised one


if __name__ == "__main__":
    for test in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        test()
        print(f"ok  {test.__name__}")
