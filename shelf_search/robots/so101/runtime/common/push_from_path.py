"""Turn one cylinder's CBS path (`common.cbs`) into sweeps of skills/sweep.py.

1. Drop the waits and keep the corners, where the path turns.
2. Shortcut: from each kept point, go straight to the farthest later corner whose straight line keeps the cylinder on
   free floor (the CBS problem's own `free`: walls, board, red) and clear of the other cylinders where they stand now
   (checked every SHORTCUT_STEP_M). Corner to next corner is always allowed, as CBS planned it.
3. Each straight segment a -> b is one sweep pushing the cylinder from a to b, along u = (b - a) / |b - a|:
   start = a - back * u, with back from `shelf_env.push_start_back_distance` (the sweep's own start distance: no arm
   geom within PUSH_START_GAP_M of the cylinder on the way in), so the jaws are contact = back - PUSH_START_GAP_M
   behind its centre when they touch it. The jaws end where the cylinder's centre would reach b + overshoot * u:
   end = b + (overshoot - contact) * u. Only the last segment overshoots (default OVERSHOOT_M, as study 13's
   heuristic: sideways sweeps fall 15-18% short, study 05); earlier ones end on the corner.
4. A sweep with its start or end off the reachable floor (`heuristic_sweep.reachable_floor`), heading toward the
   robot (the skill refuses those) or with no start distance (IK) is dropped, with every later one, since each later
   segment assumes the earlier ones ran. Later segments' start distance is measured with the cylinder moved to the
   segment's start (the env's qpos changed for the call and put back).

    sweeps, dropped = path_sweeps(env, problem, "cyl_gray_2", solution.paths["cyl_gray_2"])
    plan = sweep_skill.sweep_between(env, sweeps[0].start_xy, sweeps[0].end_xy)
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

from shelf_search.robots.so101.runtime.common import cbs
from shelf_search.robots.so101.runtime.common.heuristic_sweep import reachable_floor
from shelf_search.robots.so101.runtime.common.shelf_env import (
    PUSH_START_GAP_M,
    push_start_back_distance,
)
from shelf_search.robots.so101.runtime.skills import sweep as sweep_skill
from shelf_search.robots.so101.runtime.so101sim.primitives import Unreachable

OVERSHOOT_M = 0.03  # the last segment aims the cylinder this far past the path's end
SHORTCUT_STEP_M = 0.005  # a shortcut's line is checked this often


@dataclass(frozen=True)
class PathSweep:
    """One sweep of a path: which cylinder, which segment (0 first), where the cylinder should go (from, to) and
    where the jaws start and end (world xy, m)."""

    cylinder: str
    segment: int
    from_xy: tuple[float, float]
    to_xy: tuple[float, float]
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    contact_offset_m: (
        float  # jaw midpoint to the cylinder's centre when they touch, along the stroke
    )

    @property
    def heading_rad(self) -> float:
        return math.atan2(
            self.end_xy[1] - self.start_xy[1], self.end_xy[0] - self.start_xy[0]
        )


def corners(path: np.ndarray) -> list[np.ndarray]:
    """The path's first point, every point where it turns, and its last point; waits dropped."""
    points = [np.asarray(path[0], dtype=np.float64)]
    for xy in np.asarray(path, dtype=np.float64)[1:]:
        if np.linalg.norm(xy - points[-1]) > 1e-9:
            points.append(xy)
    kept = [points[0]]
    for before, here, after in zip(points, points[1:], points[2:]):
        turn = (here - before)[0] * (after - here)[1] - (here - before)[1] * (
            after - here
        )[0]
        if abs(float(turn)) > 1e-12:  # not collinear
            kept.append(here)
    if len(points) > 1:
        kept.append(points[-1])
    return kept


def shortcut(
    points: list[np.ndarray], clear: Callable[[np.ndarray, np.ndarray], bool]
) -> list[np.ndarray]:
    """From each kept point, the farthest later point reachable in a straight `clear` line (the next one always)."""
    kept, i = [points[0]], 0
    while i < len(points) - 1:
        i = next(
            k
            for k in range(len(points) - 1, i, -1)
            if k == i + 1 or clear(points[i], points[k])
        )
        kept.append(points[i])
    return kept


def path_sweeps(
    env,
    problem: cbs.Problem,
    name: str,
    path: np.ndarray,
    overshoot_m: float = OVERSHOOT_M,
) -> tuple[list[PathSweep], str | None]:
    """The sweeps that push `name` along its CBS path, and why the rest were dropped (None if none were)."""
    radius = problem.radius_m
    others = [
        np.asarray(xy) for n, xy in zip(problem.names, problem.starts_xy) if n != name
    ]

    def clear(a: np.ndarray, b: np.ndarray) -> bool:
        steps = max(1, math.ceil(float(np.linalg.norm(b - a)) / SHORTCUT_STEP_M))
        for xy in (a + (b - a) * k / steps for k in range(steps + 1)):
            if not problem.free(xy) or any(
                np.linalg.norm(xy - o) < 2 * radius for o in others
            ):
                return False
        return True

    points = shortcut(corners(path), clear)
    floor = reachable_floor(env.env.layout)
    sweeps: list[PathSweep] = []
    for segment, (a, b) in enumerate(zip(points, points[1:])):
        if np.array_equal(a, b):
            return sweeps, f"segment {segment} zero displacement"
        direction = (b - a) / np.linalg.norm(b - a)
        heading = math.atan2(direction[1], direction[0])
        if sweep_skill.toward_robot(heading):
            return sweeps, f"segment {segment} toward the robot"
        try:
            with _cylinder_at(env, name, a, moved=segment > 0):
                back = push_start_back_distance(
                    env, a, heading, sweep_skill.SWEEP_HEIGHTS_M[0], cylinder=name
                )
        except Unreachable:
            return sweeps, f"segment {segment}: no start distance (IK)"
        contact = back - PUSH_START_GAP_M
        overshoot = overshoot_m if segment == len(points) - 2 else 0.0
        start, end = a - back * direction, b + (overshoot - contact) * direction
        if not (floor.contains(start) and floor.contains(end)):
            return sweeps, f"segment {segment} off the reachable floor"
        sweeps.append(
            PathSweep(
                name, segment, tuple(a), tuple(b), tuple(start), tuple(end), contact
            )
        )
    return sweeps, None


@contextmanager
def _cylinder_at(env, name: str, xy: np.ndarray, moved: bool) -> Iterator[None]:
    """With `moved`, the cylinder's x, y in the env's qpos set to `xy` inside the block and put back after (only qpos
    is touched; push_start_back_distance reads nothing else)."""
    if not moved:
        yield
        return
    address = env.env._qadr[name]
    saved = env.data.qpos[address : address + 2].copy()
    env.data.qpos[address : address + 2] = xy
    try:
        yield
    finally:
        env.data.qpos[address : address + 2] = saved
