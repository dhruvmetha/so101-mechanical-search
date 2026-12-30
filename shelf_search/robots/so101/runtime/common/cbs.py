"""SO-101 shelf geometry for the shared CBS solver."""

from __future__ import annotations
import numpy as np
from shelf_search.planners.cbs import (
    Problem,
    WALL_GAP_M,
    RED_GAP_M,
    TOWARD_ROBOT_MOVE,
    solve as solve,
)


def shelf_problem(
    env,
    corridor,
    failed_goals: dict[str, list[tuple[float, float]]] | None = None,
    forbid_toward_robot: bool = False,
) -> Problem:
    """The CBS problem for the current shelf state: every gray on the board is an agent, the red an obstacle."""
    from shelf_search.robots.so101.runtime.so101sim import (
        shelf_layout,
    )  # here, so the grid search above imports without MuJoCo
    from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET

    inner = env.env
    layout = inner.layout
    radius = shelf_layout.CYL_RADIUS  # call time: common.cylinder_size may change it
    red = inner.cylinder_pose(TARGET)["pos"][:2].copy()
    names = tuple(
        n for n in inner.grays if layout.on_board(inner.cylinder_pose(n)["pos"][:2])
    )
    starts = tuple(
        tuple(float(v) for v in inner.cylinder_pose(n)["pos"][:2]) for n in names
    )
    x_min, x_max = layout.front_x + radius, layout.back_x - radius - WALL_GAP_M
    y_max = layout.half_width - radius - WALL_GAP_M

    def free(xy: np.ndarray) -> bool:
        return bool(
            x_min <= xy[0] <= x_max
            and abs(xy[1]) <= y_max
            and np.linalg.norm(xy - red) >= 2 * radius + RED_GAP_M
        )

    def goal(xy: np.ndarray) -> bool:
        return corridor.overlap_m(xy, radius) <= 0

    return Problem(
        names,
        starts,
        radius,
        (x_min, x_max, -y_max, y_max),
        free,
        goal,
        frozenset({TOWARD_ROBOT_MOVE}) if forbid_toward_robot else frozenset(),
        dict(failed_goals or {}),
    )
