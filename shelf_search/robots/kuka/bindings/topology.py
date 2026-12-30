"""Map persistent groups to feasible straight-sweep proposals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


def bind_ph_planner(*, Step, ngr, ph_groups, ph_sweep, **_):
    @dataclass(frozen=True)
    class GroupStep(Step):
        """One group sweep: `cylinder` names the group's members, space-separated. Also the radius it came from, the
        number of groups and blockers at that radius, the stroke's planned robot time, the side it pushes to and
        whether it is a fallback candidate."""

        radius_m: float
        n_groups: int
        n_blockers: int
        robot_time_s: float
        side: str
        fallback: bool

        @property
        def group_size(self) -> int:
            return len(self.cylinder.split())

    def candidates(
        env, min_radius_m: float, result, fallback: bool = False, grouping: bool = True
    ) -> tuple[list[GroupStep], int]:
        """The distinct group sweeps at this state (the paper's, smallest radius first; then, with `fallback`, the
        fallbacks), and how many blockers there are. Without `grouping`, each blocker is its own group (h = 0)."""
        corridor = ngr.retrieval_corridor(env)
        if corridor is None:
            result.dropped["no corridor (pick IK)"] += 1
            return ([], 0)
        names = ngr.blockers(env, corridor)
        points = _points(env, names)
        if not grouping:
            min_radius_m = 0.0
        radii = (
            ph_groups.persistent_radii(points, min_radius_m)
            if grouping
            else [ph_groups.singletons(points)]
        )
        wanted = []
        for radius in radii if names else []:
            group = _nearest_group(env, corridor, names, points, radius)
            wanted.append(
                (group, ph_sweep.preferred_side(env, corridor, group), radius, False)
            )
        if fallback:
            wanted += [
                (group, _other(side), radius, True)
                for group, side, radius, _ in list(wanted)
            ]
            below = [
                r
                for r in ph_groups.persistent_radii(points)
                if r.radius_m < min_radius_m
            ]
            for radius in sorted(below, key=lambda r: -r.radius_m):
                group = _nearest_group(env, corridor, names, points, radius)
                side = ph_sweep.preferred_side(env, corridor, group)
                wanted += [
                    (group, side, radius, True),
                    (group, _other(side), radius, True),
                ]
        steps, seen = ([], set())
        for group, side, radius, is_fallback in wanted:
            if (tuple(group), side) in seen:
                continue
            seen.add((tuple(group), side))
            sweep = ph_sweep.box_sweep(env, corridor, group, side)
            if sweep.dropped is not None:
                result.dropped[sweep.dropped] += 1
                continue
            steps.append(
                GroupStep(
                    " ".join(group),
                    sweep.start_xy,
                    sweep.end_xy,
                    sweep.end_xy,
                    1,
                    radius.radius_m,
                    radius.n_groups,
                    len(names),
                    sweep.robot_time_s,
                    side,
                    is_fallback,
                )
            )
        return (steps, len(names))

    def _nearest_group(
        env,
        corridor: ngr.Corridor,
        names: list[str],
        points: np.ndarray,
        radius: ph_groups.PersistentRadius,
    ) -> list[str]:
        """The group nearest the gripper at this radius, as cylinder names."""
        groups = [
            [names[i] for i in group]
            for group in ph_groups.groups_at(points, radius.radius_m)
        ]
        return ph_sweep.closest_group(env, corridor, groups)

    def _other(side: str) -> str:
        return "right" if side == "left" else "left"

    def _points(env, names: list[str]) -> np.ndarray:
        return np.array(
            [env.env.cylinder_pose(n)["pos"][:2] for n in names], dtype=np.float64
        ).reshape(-1, 2)

    return SimpleNamespace(
        GroupStep=GroupStep,
        candidates=candidates,
        _nearest_group=_nearest_group,
        _other=_other,
        _points=_points,
    )


def bind_ph_sweep(
    *,
    CONTROL_HZ,
    MIN_STROKE_M,
    OVERSHOOT_M,
    PUSH_START_GAP_M,
    SIDES,
    SIDE_TIE_M,
    Unreachable,
    gripper_width_m,
    ph_groups,
    push_start_back_distance,
    reachable_floor,
    shelf_layout,
    sweep_skill,
    **_,
):
    @dataclass(frozen=True)
    class Box:
        """A group's bounding box in corridor coordinates, discs included (metres)."""

        s_min_m: float
        s_max_m: float
        l_min_m: float
        l_max_m: float

        @property
        def centre(self) -> tuple[float, float]:
            return (
                0.5 * (self.s_min_m + self.s_max_m),
                0.5 * (self.l_min_m + self.l_max_m),
            )

    @dataclass(frozen=True)
    class BoxSweep:
        """The sweep for one group: its cylinders, box, side, stroke (world xy, m), planned robot time of the stroke's
        trajectory (s), and why it was dropped (None if it wasn't)."""

        cylinders: tuple[str, ...]
        box: Box
        side: str
        start_xy: tuple[float, float]
        end_xy: tuple[float, float]
        robot_time_s: float = 0.0
        dropped: str | None = None

    def min_radius_m(env, mode: str) -> float:
        """The paper's h for this env: 1.1 x the gripper width measured by `mode` + 2 x the cylinder radius."""
        return ph_groups.min_radius_m(
            gripper_width_m(env, mode), shelf_layout.CYL_RADIUS
        )

    def closest_group(env, corridor, groups: list[list[str]]) -> list[str]:
        """The group whose member nearest the board's front edge (smallest s) is nearest: the gripper meets it first."""

        def nearest_s(group: list[str]) -> float:
            return min(
                (
                    corridor.coordinates(env.env.cylinder_pose(n)["pos"][:2])[0]
                    for n in group
                )
            )

        return min(groups, key=nearest_s)

    def group_box(env, corridor, names: list[str]) -> Box:
        radius = shelf_layout.CYL_RADIUS
        coords = np.array(
            [corridor.coordinates(env.env.cylinder_pose(n)["pos"][:2]) for n in names]
        )
        return Box(
            float(coords[:, 0].min() - radius),
            float(coords[:, 0].max() + radius),
            float(coords[:, 1].min() - radius),
            float(coords[:, 1].max() + radius),
        )

    def preferred_side(env, corridor, names: list[str]) -> str:
        """The side the group's box goes by the paper-style rule: the nearer corridor edge, a tie to more free floor."""
        return _side(
            corridor, group_box(env, corridor, names), reachable_floor(env.env.layout)
        )

    def box_sweep(env, corridor, names: list[str], side: str | None = None) -> BoxSweep:
        """The sweep pushing the group `names` sideways out of the corridor (see the module docstring); `side` ("left"
        or "right") overrides the nearer-edge rule."""
        radius = shelf_layout.CYL_RADIUS
        floor = reachable_floor(env.env.layout)
        box = group_box(env, corridor, names)
        side = side or _side(corridor, box, floor)
        sign = SIDES[side]
        push = sign * corridor.across
        heading = math.atan2(push[1], push[0])
        coords = {
            n: corridor.coordinates(env.env.cylinder_pose(n)["pos"][:2]) for n in names
        }
        line_s = max((s for s, _ in coords.values()))
        dropped = BoxSweep(
            tuple(names), box, side, (math.nan, math.nan), (math.nan, math.nan)
        )
        try:
            back = {
                n: push_start_back_distance(
                    env,
                    env.env.cylinder_pose(n)["pos"][:2],
                    heading,
                    sweep_skill.SWEEP_HEIGHTS_M[0],
                    cylinder=n,
                )
                for n in names
            }
        except Unreachable:
            return _dropped(dropped, "no start distance (IK)")
        start_along = min((sign * l - back[n] for n, (_, l) in coords.items()))
        trailing = min(names, key=lambda n: sign * coords[n][1])
        edge_along = corridor.left_l_m if sign > 0 else -corridor.right_l_m
        end_along = (
            edge_along + radius + OVERSHOOT_M - (back[trailing] - PUSH_START_GAP_M)
        )
        start, end = (
            corridor.world(line_s, sign * start_along),
            corridor.world(line_s, sign * end_along),
        )
        candidate = BoxSweep(tuple(names), box, side, tuple(start), tuple(end))
        if end_along - start_along < MIN_STROKE_M:
            return _dropped(candidate, "no travel")
        if sweep_skill.toward_robot(heading):
            return _dropped(candidate, "toward the robot")
        if not (floor.contains(start) and floor.contains(end)):
            return _dropped(candidate, "off the reachable floor")
        plan = sweep_skill.sweep_between(env, start, end)
        if plan.refused is not None:
            return _dropped(candidate, f"refused: {plan.refused.split(':')[0]}")
        return BoxSweep(
            tuple(names),
            box,
            side,
            tuple(start),
            tuple(end),
            len(plan.trajectory) / CONTROL_HZ,
        )

    def _side(corridor, box: Box, floor) -> str:
        """The nearer corridor edge to the box centre; a tie goes to the side with more free floor."""
        centre_s, centre_l = box.centre
        to_left, to_right = (
            corridor.left_l_m - centre_l,
            centre_l - corridor.right_l_m,
        )
        if abs(to_left - to_right) > SIDE_TIE_M:
            return "left" if to_left < to_right else "right"
        free = {side: _free_width_m(corridor, centre_s, side, floor) for side in SIDES}
        return max(free, key=free.get)

    def _free_width_m(corridor, s_m: float, side: str, floor) -> float:
        """From the corridor's edge on `side`, at s, across the corridor to the reachable floor's boundary (0 if the
        edge is already off the floor)."""
        sign = SIDES[side]
        edge = corridor.world(
            s_m, corridor.left_l_m if sign > 0 else corridor.right_l_m
        )
        if not floor.contains(edge):
            return 0.0
        direction = sign * corridor.across
        limits = []
        for axis, (low, high) in enumerate(
            ((floor.x_min_m, floor.x_max_m), (floor.y_min_m, floor.y_max_m))
        ):
            if direction[axis] > 0:
                limits.append((high - edge[axis]) / direction[axis])
            elif direction[axis] < 0:
                limits.append((low - edge[axis]) / direction[axis])
        return float(min(limits))

    def _dropped(candidate: BoxSweep, reason: str) -> BoxSweep:
        return BoxSweep(
            candidate.cylinders,
            candidate.box,
            candidate.side,
            candidate.start_xy,
            candidate.end_xy,
            dropped=reason,
        )

    return SimpleNamespace(
        MIN_STROKE_M=MIN_STROKE_M,
        Box=Box,
        BoxSweep=BoxSweep,
        min_radius_m=min_radius_m,
        closest_group=closest_group,
        group_box=group_box,
        preferred_side=preferred_side,
        box_sweep=box_sweep,
        _side=_side,
        _free_width_m=_free_width_m,
        _dropped=_dropped,
    )


def bind_paper(*, ngr, ph_groups, ph_planner, ph_sweep, **_):
    def _paper_candidates(env, h: float):
        """Algorithm-5-style PH proposals at actual (unclipped) deaths above ``h``.

        Sahal's ``persistent_radii(points, h)`` clips an interval at h.  This control
        instead retains only persistent intervals that *begin* at an observed death above
        h.  If there is no such death, the paper's grouping is made deterministic: one
        blocker remains a singleton; otherwise all blockers are the one component formed
        by the below-width deaths.
        """
        corridor = ngr.retrieval_corridor(env)
        if corridor is None:
            return []
        names = ngr.blockers(env, corridor)
        if not names:
            return []
        points = ph_planner._points(env, names)
        radii = [r for r in ph_groups.persistent_radii(points) if r.radius_m > h]
        if not radii:
            deaths = ph_groups.merge_radii(points)
            radius = (
                ph_groups.singletons(points)
                if len(names) == 1
                else ph_groups.PersistentRadius(max(deaths), float("inf"), 1)
            )
            radii = [radius]
        steps, seen = ([], set())
        for radius in radii:
            groups = [
                [names[i] for i in group]
                for group in ph_groups.groups_at(points, radius.radius_m)
            ]
            group = ph_sweep.closest_group(env, corridor, groups)
            side = ph_sweep.preferred_side(env, corridor, group)
            if (tuple(group), side) in seen:
                continue
            seen.add((tuple(group), side))
            sweep = ph_sweep.box_sweep(env, corridor, group, side)
            if sweep.dropped is None:
                steps.append(
                    ph_planner.GroupStep(
                        " ".join(group),
                        sweep.start_xy,
                        sweep.end_xy,
                        sweep.end_xy,
                        1,
                        radius.radius_m,
                        radius.n_groups,
                        len(names),
                        sweep.robot_time_s,
                        side,
                        False,
                    )
                )
        return steps

    return SimpleNamespace(_paper_candidates=_paper_candidates)
