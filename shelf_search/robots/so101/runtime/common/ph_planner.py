"""Persistent groups and deterministic proposal order for the SO-101."""

from __future__ import annotations

from functools import cache
from dataclasses import dataclass

import numpy as np

from shelf_search.proposals import ph_groups
from shelf_search.robots.so101.runtime.common import ngr, ph_sweep
from shelf_search.robots.so101.runtime.common.imm4m import Result, Step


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


def describe(env, min_radius_m: float) -> dict:
    """The persistent homology of the corridor's blockers in the current state, for the trials table."""
    corridor = ngr.retrieval_corridor(env)
    names = ngr.blockers(env, corridor) if corridor is not None else []
    points = _points(env, names)
    radii = ph_groups.persistent_radii(points, min_radius_m)
    return {
        "min_radius_mm": round(min_radius_m * 1000, 1),
        "merge_radii_mm": " ".join(
            f"{r * 1000:.1f}" for r in ph_groups.merge_radii(points)
        ),
        "persistent_radii": len(radii),
        "groups_at_radii": " ".join(str(r.n_groups) for r in radii),
        "groups_at_h": len(ph_groups.groups_at(points, min_radius_m)) if names else 0,
    }


def candidates(
    env,
    min_radius_m: float,
    result: Result,
    fallback: bool = False,
    grouping: bool = True,
) -> tuple[list[GroupStep], int]:
    """The distinct group sweeps at this state (the paper's, smallest radius first; then, with `fallback`, the
    fallbacks), and how many blockers there are. Without `grouping`, each blocker is its own group (h = 0)."""
    corridor = ngr.retrieval_corridor(env)
    if corridor is None:
        result.dropped["no corridor (pick IK)"] += 1
        return [], 0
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
            r for r in ph_groups.persistent_radii(points) if r.radius_m < min_radius_m
        ]
        for radius in sorted(below, key=lambda r: -r.radius_m):
            group = _nearest_group(env, corridor, names, points, radius)
            side = ph_sweep.preferred_side(env, corridor, group)
            wanted += [(group, side, radius, True), (group, _other(side), radius, True)]

    # One immutable scene, height and corridor per call. Groups can overlap.
    # Keep successful bisections only until this proposal list is complete.
    @cache
    def distance(name, heading):
        return ph_sweep.start_distance(env, name, heading)

    steps, seen = [], set()
    for group, side, radius, is_fallback in wanted:
        if (tuple(group), side) in seen:
            continue
        seen.add((tuple(group), side))
        sweep = ph_sweep.box_sweep(env, corridor, group, side, distance=distance)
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
                sweep_handoff=sweep.sweep_handoff,
            )
        )
    return steps, len(names)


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
