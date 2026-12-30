"""Translate the shelf into CBS and grouped CBS problems."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


def bind_cbs(
    *,
    Problem,
    solve,
    RED_GAP_M,
    TARGET,
    TOWARD_ROBOT_MOVE,
    WALL_GAP_M,
    shelf_layout,
    **_,
):
    def shelf_problem(
        env,
        corridor,
        failed_goals: dict[str, list[tuple[float, float]]] | None = None,
        forbid_toward_robot: bool = False,
    ) -> Problem:
        """The CBS problem for the current shelf state: every gray on the board is an agent, the red an obstacle."""
        inner = env.env
        layout = inner.layout
        radius = shelf_layout.CYL_RADIUS
        red = inner.cylinder_pose(TARGET)["pos"][:2].copy()
        names = tuple(
            (
                n
                for n in inner.grays
                if layout.on_board(inner.cylinder_pose(n)["pos"][:2])
            )
        )
        starts = tuple(
            (
                tuple((float(v) for v in inner.cylinder_pose(n)["pos"][:2]))
                for n in names
            )
        )
        x_min, x_max = (layout.front_x + radius, layout.back_x - radius - WALL_GAP_M)
        y_max = layout.half_width - radius - WALL_GAP_M

        def free(xy: np.ndarray) -> bool:
            return bool(
                x_min <= xy[0] <= x_max
                and abs(xy[1]) <= y_max
                and (np.linalg.norm(xy - red) >= 2 * radius + RED_GAP_M)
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

    return SimpleNamespace(shelf_problem=shelf_problem, solve=solve, Problem=Problem)


def bind_group_cbs(
    *,
    CONTROL_HZ,
    DROPPED_PREFIX,
    GOAL_GAP_M,
    GROUP_ANGLE_TOLERANCE_DEG,
    GROUP_WIDTH_MODE,
    GroupStep,
    OVERSHOOT_M,
    PUSH_START_GAP_M,
    Unreachable,
    _find,
    _union,
    cbs,
    ngr,
    ph_sweep,
    push_start_back_distance,
    reachable_floor,
    sweep_skill,
    **_,
):
    @dataclass(frozen=True)
    class CbsGroupStep(GroupStep):
        """A group-CBS sweep. `radius_m` is the grouping distance h, `side` is "" and `exit_deg` the push heading
        (world, degrees)."""

        exit_deg: float

    def candidates(env, result) -> list[CbsGroupStep]:
        """The group-CBS sweeps at this state, nearest group first (module docstring)."""
        corridor = ngr.retrieval_corridor(env)
        if corridor is None:
            result.dropped["no corridor (pick IK)"] += 1
            return []
        names = ngr.blockers(env, corridor)
        if not names:
            return []
        base = cbs.shelf_problem(env, corridor, forbid_toward_robot=True)
        result.cbs_calls += 1
        solution = cbs.solve(base)
        if solution is None:
            result.cbs_failures += 1
            return []
        positions = {n: env.env.cylinder_pose(n)["pos"][:2].copy() for n in base.names}
        headings = [_heading(solution.paths[n]) for n in names]
        h = ph_sweep.min_radius_m(env, GROUP_WIDTH_MODE)
        groups = [
            [names[i] for i in g]
            for g in group_blockers(
                np.array([positions[n] for n in names]),
                headings,
                h,
                GROUP_ANGLE_TOLERANCE_DEG,
            )
        ]
        groups.sort(
            key=lambda g: min((corridor.coordinates(positions[n])[0] for n in g))
        )
        steps, reserved = ([], [])
        for members in groups:
            problem, centroid, offsets = group_problem(
                base, positions, members, reserved
            )
            planned = cbs.solve(problem)
            if planned is None:
                result.dropped[DROPPED_PREFIX + "no goal"] += 1
                continue
            goal = planned.paths[problem.names[0]][-1]
            reserved += [goal + o for o in offsets]
            step, dropped = group_sweep(
                env, members, positions, centroid, goal, h, len(groups), len(names)
            )
            if step is None:
                result.dropped[DROPPED_PREFIX + dropped] += 1
                continue
            steps.append(step)
        return steps

    def group_blockers(
        points: np.ndarray,
        headings: list[float | None],
        max_distance_m: float,
        max_angle_deg: float,
    ) -> list[list[int]]:
        """Connected components of "centres at most `max_distance_m` apart and headings (radians; None = no exit
        direction, joins nothing) within `max_angle_deg`"; each ascending, ordered by first index."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        parent = list(range(len(points)))
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                if headings[i] is None or headings[j] is None:
                    continue
                turn = abs(
                    (headings[i] - headings[j] + math.pi) % (2 * math.pi) - math.pi
                )
                if (
                    np.linalg.norm(points[i] - points[j]) <= max_distance_m
                    and math.degrees(turn) <= max_angle_deg
                ):
                    _union(parent, i, j)
        groups: dict[int, list[int]] = {}
        for i in range(len(points)):
            groups.setdefault(_find(parent, i), []).append(i)
        return sorted(groups.values())

    def group_problem(
        base,
        positions: dict[str, np.ndarray],
        members: list[str],
        reserved: list[np.ndarray],
    ) -> tuple[cbs.Problem, np.ndarray, list[np.ndarray]]:
        """A one-agent CBS problem for the group's centroid (module docstring, step 3), the centroid and the members'
        offsets from it."""
        centroid = np.mean([positions[n] for n in members], axis=0)
        offsets = [positions[n] - centroid for n in members]
        keep_apart = 2 * base.radius_m + GOAL_GAP_M

        def free(xy: np.ndarray) -> bool:
            return all((base.free(xy + o) for o in offsets))

        def goal(xy: np.ndarray) -> bool:
            discs = [xy + o for o in offsets]
            return all((base.goal(d) for d in discs)) and all(
                (
                    np.linalg.norm(d - other) >= keep_apart
                    for d in discs
                    for other in reserved
                )
            )

        reach = np.max(np.abs(offsets), axis=0)
        x_min, x_max, y_min, y_max = base.bounds_m
        bounds = (
            x_min - reach[0],
            x_max + reach[0],
            y_min - reach[1],
            y_max + reach[1],
        )
        problem = cbs.Problem(
            (" ".join(members),),
            (tuple((float(v) for v in centroid)),),
            base.radius_m,
            bounds,
            free,
            goal,
            base.blocked_moves,
        )
        return (problem, centroid, offsets)

    def group_sweep(
        env,
        members: list[str],
        positions: dict[str, np.ndarray],
        centroid: np.ndarray,
        goal: np.ndarray,
        h: float,
        n_groups: int,
        n_blockers: int,
    ) -> tuple[CbsGroupStep | None, str]:
        """The one sweep pushing the group from its centroid toward `goal` (module docstring, step 4), or None and why."""
        travel = float(np.linalg.norm(goal - centroid))
        if travel < ph_sweep.MIN_STROKE_M:
            return (None, "no travel")
        u = (goal - centroid) / travel
        heading = math.atan2(u[1], u[0])
        if sweep_skill.toward_robot(heading):
            return (None, "toward the robot")
        try:
            back = {
                n: push_start_back_distance(
                    env,
                    positions[n],
                    heading,
                    sweep_skill.SWEEP_HEIGHTS_M[0],
                    cylinder=n,
                )
                for n in members
            }
        except Unreachable:
            return (None, "no start distance (IK)")
        along = {n: float((positions[n] - centroid) @ u) for n in members}
        trailing = min(members, key=lambda n: along[n])
        start_along = min((along[n] - back[n] for n in members))
        end_along = (
            along[trailing] + travel + OVERSHOOT_M - (back[trailing] - PUSH_START_GAP_M)
        )
        start, end = (centroid + start_along * u, centroid + end_along * u)
        floor = reachable_floor(env.env.layout)
        if not (floor.contains(start) and floor.contains(end)):
            return (None, "off the reachable floor")
        plan = sweep_skill.sweep_between(env, start, end)
        if plan.refused is not None:
            return (None, f"refused: {plan.refused.split(':')[0]}")
        return (
            CbsGroupStep(
                " ".join(members),
                tuple(start),
                tuple(end),
                tuple(goal),
                1,
                h,
                n_groups,
                n_blockers,
                len(plan.trajectory) / CONTROL_HZ,
                "",
                False,
                math.degrees(heading),
            ),
            "",
        )

    def _heading(path: np.ndarray) -> float | None:
        """From a CBS path's start to its end (radians); None if it doesn't move."""
        move = np.asarray(path[-1]) - np.asarray(path[0])
        return None if np.linalg.norm(move) < 1e-09 else math.atan2(move[1], move[0])

    return SimpleNamespace(
        CbsGroupStep=CbsGroupStep,
        candidates=candidates,
        group_blockers=group_blockers,
        group_problem=group_problem,
        group_sweep=group_sweep,
        _heading=_heading,
    )


def bind_push_from_path(
    *,
    OVERSHOOT_M,
    PUSH_START_GAP_M,
    SHORTCUT_STEP_M,
    Unreachable,
    contextmanager,
    push_start_back_distance,
    reachable_floor,
    sweep_skill,
    **_,
):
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
        contact_offset_m: float

        @property
        def heading_rad(self) -> float:
            return math.atan2(
                self.end_xy[1] - self.start_xy[1], self.end_xy[0] - self.start_xy[0]
            )

    def corners(path: np.ndarray) -> list[np.ndarray]:
        """The path's first point, every point where it turns, and its last point; waits dropped."""
        points = [np.asarray(path[0], dtype=np.float64)]
        for xy in np.asarray(path, dtype=np.float64)[1:]:
            if np.linalg.norm(xy - points[-1]) > 1e-09:
                points.append(xy)
        kept = [points[0]]
        for before, here, after in zip(points, points[1:], points[2:]):
            turn = (here - before)[0] * (after - here)[1] - (here - before)[1] * (
                after - here
            )[0]
            if abs(float(turn)) > 1e-12:
                kept.append(here)
        if len(points) > 1:
            kept.append(points[-1])
        return kept

    def shortcut(
        points: list[np.ndarray], clear: Callable[[np.ndarray, np.ndarray], bool]
    ) -> list[np.ndarray]:
        """From each kept point, the farthest later point reachable in a straight `clear` line (the next one always)."""
        kept, i = ([points[0]], 0)
        while i < len(points) - 1:
            i = next(
                (
                    k
                    for k in range(len(points) - 1, i, -1)
                    if k == i + 1 or clear(points[i], points[k])
                )
            )
            kept.append(points[i])
        return kept

    def path_sweeps(
        env, problem, name: str, path: np.ndarray, overshoot_m: float = OVERSHOOT_M
    ) -> tuple[list[PathSweep], str | None]:
        """The sweeps that push `name` along its CBS path, and why the rest were dropped (None if none were)."""
        radius = problem.radius_m
        others = [
            np.asarray(xy)
            for n, xy in zip(problem.names, problem.starts_xy)
            if n != name
        ]

        def clear(a: np.ndarray, b: np.ndarray) -> bool:
            steps = max(1, math.ceil(float(np.linalg.norm(b - a)) / SHORTCUT_STEP_M))
            for xy in (a + (b - a) * k / steps for k in range(steps + 1)):
                if not problem.free(xy) or any(
                    (np.linalg.norm(xy - o) < 2 * radius for o in others)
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
                return (sweeps, f"segment {segment} toward the robot")
            try:
                with _cylinder_at(env, name, a, moved=segment > 0):
                    back = push_start_back_distance(
                        env, a, heading, sweep_skill.SWEEP_HEIGHTS_M[0], cylinder=name
                    )
            except Unreachable:
                return (sweeps, f"segment {segment}: no start distance (IK)")
            contact = back - PUSH_START_GAP_M
            overshoot = overshoot_m if segment == len(points) - 2 else 0.0
            start, end = (a - back * direction, b + (overshoot - contact) * direction)
            if not (floor.contains(start) and floor.contains(end)):
                return (sweeps, f"segment {segment} off the reachable floor")
            sweeps.append(
                PathSweep(
                    name, segment, tuple(a), tuple(b), tuple(start), tuple(end), contact
                )
            )
        return (sweeps, None)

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

    return SimpleNamespace(
        PathSweep=PathSweep,
        corners=corners,
        shortcut=shortcut,
        path_sweeps=path_sweeps,
        _cylinder_at=_cylinder_at,
    )
