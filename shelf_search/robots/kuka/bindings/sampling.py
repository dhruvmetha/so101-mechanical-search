"""Construct direct, path-based and wall-aware candidate samplers."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np


def bind_heuristic_sweep(
    *,
    ALIGN_TOLERANCE_RADII,
    CARRY_EXTRA_M,
    EDGE_PAST_M,
    LENGTH_RANGE_M,
    NOISE_SIGMA_M,
    NOISY_COPIES,
    PUSH_START_GAP_M,
    SIDES,
    TARGET,
    Unreachable,
    combinations,
    push_start_back_distance,
    reachable_floor,
    shelf_layout,
    sweep_skill,
    **_,
):
    @dataclass(frozen=True)
    class Floor:
        """The reachable floor: a rectangle in world x, y (metres)."""

        x_min_m: float
        x_max_m: float
        y_min_m: float
        y_max_m: float

        def contains(self, xy: np.ndarray) -> bool:
            return bool(
                self.x_min_m <= xy[0] <= self.x_max_m
                and self.y_min_m <= xy[1] <= self.y_max_m
            )

    @dataclass(frozen=True)
    class Candidate:
        """One sweep: which blockers it aims at, which way, the noiseless and the noisy start and end (world xy, m), and
        its geometric prediction (corridor overlap left summed over the grays, m; red pushed; a gray pushed off the
        floor). `rank_key` orders candidates, best first."""

        cylinders: tuple[str, ...]
        side: str
        aimed_start_xy: tuple[float, float]
        aimed_end_xy: tuple[float, float]
        start_xy: tuple[float, float]
        end_xy: tuple[float, float]
        contact_offset_m: float
        overlap_left_m: float = math.inf
        pushes_red: bool = False
        pushes_off_floor: bool = False

        @property
        def rank_key(self) -> tuple[bool, bool, float]:
            return (self.pushes_red, self.pushes_off_floor, self.overlap_left_m)

    def heuristic_candidates(
        env, corridor, blocker_names: list[str], rng: np.random.Generator
    ) -> list[Candidate]:
        """Every candidate sweep for these blockers, noisy, on the reachable floor, best first. Draws noise for every
        aimed candidate in a fixed order, so the random stream does not depend on what is dropped."""
        floor = reachable_floor(env.env.layout)
        aimed = [
            c
            for name in blocker_names
            for side in SIDES
            if (c := _aim(env, corridor, (name,), side))
        ]
        aimed += [
            c
            for pair in _aligned_pairs(env, corridor, blocker_names)
            for side in SIDES
            if (c := _aim(env, corridor, pair, side))
        ]
        kept = []
        for candidate in aimed:
            for _ in range(NOISY_COPIES):
                start = np.asarray(candidate.aimed_start_xy) + rng.normal(
                    0.0, NOISE_SIGMA_M, 2
                )
                end = np.asarray(candidate.aimed_end_xy) + rng.normal(
                    0.0, NOISE_SIGMA_M, 2
                )
                if floor.contains(start) and floor.contains(end):
                    kept.append(
                        _predicted(
                            env,
                            corridor,
                            replace(
                                candidate, start_xy=tuple(start), end_xy=tuple(end)
                            ),
                        )
                    )
        return sorted(kept, key=lambda c: c.rank_key)

    def random_points(
        rng: np.random.Generator, floor
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Start and end uniform over the floor, redrawn until the stroke is LENGTH_RANGE_M long and not toward the
        robot. Returns (start, end, draws rejected)."""
        rejected = 0
        while True:
            start, end = (
                np.array(
                    [
                        rng.uniform(floor.x_min_m, floor.x_max_m),
                        rng.uniform(floor.y_min_m, floor.y_max_m),
                    ]
                )
                for _ in range(2)
            )
            delta = end - start
            length = float(np.linalg.norm(delta))
            if LENGTH_RANGE_M[0] <= length <= LENGTH_RANGE_M[1] and (
                not sweep_skill.toward_robot(math.atan2(delta[1], delta[0]))
            ):
                return (start, end, rejected)
            rejected += 1

    def _aligned_pairs(env, corridor, names: list[str]) -> list[tuple[str, str]]:
        radius = shelf_layout.CYL_RADIUS
        along = {
            n: corridor.coordinates(env.env.cylinder_pose(n)["pos"][:2])[0]
            for n in names
        }
        return [
            (a, b)
            for a, b in combinations(names, 2)
            if abs(along[a] - along[b]) <= ALIGN_TOLERANCE_RADII * radius
        ]

    def _aim(env, corridor, cylinders: tuple[str, ...], side: str) -> Candidate | None:
        """The noiseless sweep pushing `cylinders` (one, or two side by side) to `side` out of the corridor; None if the
        start behind the first is unreachable."""
        radius = shelf_layout.CYL_RADIUS
        sign = SIDES[side]
        push = sign * corridor.across
        heading = math.atan2(push[1], push[0])
        xy = {n: env.env.cylinder_pose(n)["pos"][:2].copy() for n in cylinders}
        across = {n: corridor.coordinates(xy[n])[1] * sign for n in cylinders}
        first, last = (min(cylinders, key=across.get), max(cylinders, key=across.get))
        try:
            back = push_start_back_distance(
                env, xy[first], heading, sweep_skill.SWEEP_HEIGHTS_M[0], cylinder=first
            )
        except Unreachable:
            return None
        edge = corridor.left_l_m if sign > 0 else -corridor.right_l_m
        gap_between = (
            across[last] - across[first] - 2 * radius if last != first else 0.0
        )
        travel = max(0.0, edge + radius + EDGE_PAST_M - across[last]) + max(
            0.0, gap_between
        )
        start = xy[first] - back * push
        end = start + (travel + PUSH_START_GAP_M) * push
        return Candidate(
            cylinders,
            side,
            tuple(start),
            tuple(end),
            tuple(start),
            tuple(end),
            back - PUSH_START_GAP_M,
        )

    def _predicted(env, corridor, candidate: Candidate) -> Candidate:
        """Fill in the geometric prediction: carry every cylinder the jaws reach along the stroke, stacked in front."""
        inner = env.env
        radius = shelf_layout.CYL_RADIUS
        floor = reachable_floor(inner.layout)
        start, end = (np.asarray(candidate.start_xy), np.asarray(candidate.end_xy))
        length = float(np.linalg.norm(end - start))
        direction = (end - start) / length
        positions = {n: inner.cylinder_pose(n)["pos"][:2].copy() for n in inner.cyls}
        ahead = sorted(
            (
                (float((xy - start) @ direction), n)
                for n, xy in positions.items()
                if (xy - start) @ direction > 0
                and abs(float((xy - start) @ np.array([-direction[1], direction[0]])))
                <= radius + CARRY_EXTRA_M
            )
        )
        stacked = 0.0
        pushes_red = pushes_off = False
        for along, name in ahead:
            reach = length + candidate.contact_offset_m + stacked
            if along >= reach:
                break
            positions[name] = start + reach * direction
            stacked += 2 * radius
            pushes_red |= name == TARGET
            pushes_off |= not floor.contains(positions[name])
        overlap = sum(
            (max(0.0, corridor.overlap_m(positions[n], radius)) for n in inner.grays)
        )
        return replace(
            candidate,
            overlap_left_m=overlap,
            pushes_red=pushes_red,
            pushes_off_floor=pushes_off,
        )

    return SimpleNamespace(
        Floor=Floor,
        Candidate=Candidate,
        heuristic_candidates=heuristic_candidates,
        random_points=random_points,
        _aligned_pairs=_aligned_pairs,
        _aim=_aim,
        _predicted=_predicted,
    )


def bind_historical(*, CANDIDATE_KEY_MM, Step, cbs, ngr, push_from_path, **_):
    def _candidates(env, failed_goals: dict[str, list[tuple[float, float]]], result):
        """CBS from the current state, then the first sweep of each mover's path, earliest mover first."""
        corridor = ngr.retrieval_corridor(env)
        if corridor is None:
            result.dropped["no corridor (pick IK)"] += 1
            return []
        problem = cbs.shelf_problem(
            env, corridor, failed_goals=failed_goals, forbid_toward_robot=True
        )
        result.cbs_calls += 1
        solution = cbs.solve(problem)
        if solution is None:
            result.cbs_failures += 1
            return []
        steps = []
        for name in solution.movers():
            path = solution.paths[name]
            sweeps, dropped = push_from_path.path_sweeps(env, problem, name, path)
            if not sweeps:
                result.dropped[dropped] += 1
                continue
            steps.append(
                Step(
                    name,
                    sweeps[0].start_xy,
                    sweeps[0].end_xy,
                    tuple(path[-1]),
                    len(sweeps),
                )
            )
        if not steps:
            result.no_candidates += 1
        return steps

    def _key(step: Step) -> tuple:
        return (
            step.cylinder,
            *(
                round(v * 1000 / CANDIDATE_KEY_MM)
                for v in (*step.start_xy, *step.end_xy)
            ),
        )

    return SimpleNamespace(_candidates=_candidates, _key=_key)


def bind_land_samples(
    *,
    LENGTH_RANGE_M,
    MAX_DIRECTION_DEG,
    START_BACK_M,
    START_SIDEWAYS_M,
    Step,
    push_start_back_distance,
    sweep,
    **_,
):
    def _uniform_points(box, rng):
        xmin, xmax, ymin, ymax = box
        return rng.uniform([xmin, ymin], [xmax, ymax], size=(2, 2))

    def _cylinder_step(env, names, rng, fallback=False):
        if not names:
            raise ValueError("cylinder sampler needs at least one cylinder")
        cylinder = names[int(rng.integers(len(names)))]
        direction = math.radians(
            float(rng.uniform(-MAX_DIRECTION_DEG, MAX_DIRECTION_DEG))
        )
        length = float(rng.uniform(*LENGTH_RANGE_M))
        sideways = float(rng.uniform(-START_SIDEWAYS_M, START_SIDEWAYS_M))
        extra_back = float(rng.uniform(0, START_BACK_M))
        unit = np.array([math.cos(direction), math.sin(direction)])
        left = np.array([-math.sin(direction), math.cos(direction)])
        xy = np.asarray(env.env.cylinder_pose(cylinder)["pos"][:2], dtype=float)
        back = push_start_back_distance(
            env, xy, direction, sweep.SWEEP_HEIGHTS_M[0], cylinder=cylinder
        )
        start = xy - (back + extra_back) * unit + sideways * left
        return Step(cylinder, _tuple(start), _tuple(start + length * unit), fallback)

    def _tuple(xy):
        return (float(xy[0]), float(xy[1]))

    return SimpleNamespace(
        _uniform_points=_uniform_points, _cylinder_step=_cylinder_step, _tuple=_tuple
    )


def bind_wall(*, variants, **_):
    @dataclass(frozen=True)
    class Stroke:
        cylinder: str
        start_xy: tuple
        end_xy: tuple
        source: str
        fallback: bool = True

    def candidates(row, pan, *, allow_outward=False):

        def key(start, end):
            return tuple((round(v, 5) for v in (*start, *end)))

        seen = {
            key(a["start"], a["end"]) for a in row["methods"]["phis_first"]["attempts"]
        }
        for step in variants(row, pan):
            x, y = step.start_xy
            u, v = step.end_xy
            k = key(step.start_xy, step.end_xy)
            if (
                k in seen
                or math.hypot(u - x, v - y) < 0.012
                or (
                    not allow_outward
                    and abs(math.atan2(v - y, u - x)) > math.radians(157.5)
                )
            ):
                continue
            seen.add(k)
            yield step

    return SimpleNamespace(Stroke=Stroke, candidates=candidates)
