"""Group CBS (study 16, stage 3): group the corridor's blockers that are close and that CBS sends the same way, plan
where each group goes as one body, and push each group there with one sweep.

At a state:
1. **Exit directions.** CBS (`common.cbs`, unchanged; the move toward the robot forbidden, as I-M4M) on the single
   grays. A blocker's exit direction is from its start to the end of its CBS path.
2. **Groups.** Two blockers join when their centres are at most h apart (`ph_sweep.min_radius_m`, "jaw tips": 83.9 mm,
   the gap the closed jaw tips need) and their exit directions differ by at most GROUP_ANGLE_TOLERANCE_DEG. Groups are
   the connected components (single linkage, as `common.ph_groups`), so two members of a chain may differ by more.
3. **Where each group goes.** CBS gives every agent the same radius, so a group can't be one agent shaped like the
   union of its discs in a shared problem. Each group is planned alone instead (Sahal, 2026-12-17): unchanged
   `cbs.solve` on a one-agent problem (which is space-time A*) for the group's centroid, where a centroid cell is free
   when every member's disc there is free in `cbs.shelf_problem` (board, walls, the red) and a goal when every member's
   disc is clear of the corridor and GOAL_GAP_M from the goals already given to earlier groups. Other grays don't
   limit the goal (Sahal, 2026-12-17: keeping it clear of them too left 6 of the tiny test's 8 groups of 2+ without
   any goal); a sweep that pushes into one is judged by the simulation check. Groups go nearest the gripper first
   (smallest s of a member), so the goals are prioritised, not negotiated: no CBS conflicts between groups.
4. **One sweep per group**, straight from the centroid toward its goal (u): along a line through the centroid,
   starting behind the group at the farthest back of each member's own start distance
   (`shelf_env.push_start_back_distance`), ending where the trailing member has travelled the centroid's distance to
   the goal plus `push_from_path.OVERSHOOT_M` 3 cm. Dropped, counted in `Result.dropped` as "group cbs: ...": start
   or end off the reachable floor, toward the robot, no start distance (IK), too short, refused by the skill, or no
   goal found.

If step 1's CBS finds no solution there are no group-CBS candidates (`Result.cbs_failures`).

    steps = candidates(env, result)   # CbsGroupStep each, nearest group first
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from shelf_search.robots.so101.runtime.common import cbs, ngr, ph_sweep
from shelf_search.robots.so101.runtime.common.heuristic_sweep import reachable_floor
from shelf_search.robots.so101.runtime.common.imm4m import Result
from shelf_search.proposals.ph_groups import _find, _union
from shelf_search.robots.so101.runtime.common.ph_planner import GroupStep
from shelf_search.robots.so101.runtime.common.sweep_handoff import SweepPlanHandoff
from shelf_search.robots.so101.runtime.common.push_from_path import OVERSHOOT_M
from shelf_search.robots.so101.runtime.common.shelf_env import (
    PUSH_START_GAP_M,
    push_start_back_distance,
)
from shelf_search.robots.so101.runtime.skills import sweep as sweep_skill
from shelf_search.robots.so101.runtime.so101sim.env import CONTROL_HZ
from shelf_search.robots.so101.runtime.so101sim.primitives import Unreachable

GROUP_ANGLE_TOLERANCE_DEG = (
    30.0  # two blockers' exit directions within this join them (with the distance rule)
)
GROUP_WIDTH_MODE = "jaw tips"  # the gripper width that sets the grouping distance h
GOAL_GAP_M = 0.005  # a group's goal keeps every member's disc this far from earlier groups' goals
DROPPED_PREFIX = "group cbs: "


@dataclass(frozen=True)
class CbsGroupStep(GroupStep):
    """A group-CBS sweep. `radius_m` is the grouping distance h, `side` is "" and `exit_deg` the push heading
    (world, degrees)."""

    exit_deg: float


def candidates(env, result: Result) -> list[CbsGroupStep]:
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
    groups.sort(key=lambda g: min(corridor.coordinates(positions[n])[0] for n in g))
    steps, reserved = [], []
    for members in groups:
        problem, centroid, offsets = group_problem(base, positions, members, reserved)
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
            turn = abs((headings[i] - headings[j] + math.pi) % (2 * math.pi) - math.pi)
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
    base: cbs.Problem,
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
        return all(base.free(xy + o) for o in offsets)

    def goal(xy: np.ndarray) -> bool:
        discs = [xy + o for o in offsets]
        return all(base.goal(d) for d in discs) and all(
            np.linalg.norm(d - other) >= keep_apart for d in discs for other in reserved
        )

    reach = np.max(np.abs(offsets), axis=0)
    x_min, x_max, y_min, y_max = base.bounds_m
    bounds = (x_min - reach[0], x_max + reach[0], y_min - reach[1], y_max + reach[1])
    problem = cbs.Problem(
        (" ".join(members),),
        (tuple(float(v) for v in centroid),),
        base.radius_m,
        bounds,
        free,
        goal,
        base.blocked_moves,
    )
    return problem, centroid, offsets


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
        return None, "no travel"
    u = (goal - centroid) / travel
    heading = math.atan2(u[1], u[0])
    if sweep_skill.toward_robot(heading):
        return None, "toward the robot"
    try:
        back = {
            n: push_start_back_distance(
                env, positions[n], heading, sweep_skill.SWEEP_HEIGHTS_M[0], cylinder=n
            )
            for n in members
        }
    except Unreachable:
        return None, "no start distance (IK)"
    along = {n: float((positions[n] - centroid) @ u) for n in members}
    trailing = min(members, key=lambda n: along[n])
    start_along = min(along[n] - back[n] for n in members)
    end_along = (
        along[trailing] + travel + OVERSHOOT_M - (back[trailing] - PUSH_START_GAP_M)
    )
    start, end = centroid + start_along * u, centroid + end_along * u
    floor = reachable_floor(env.env.layout)
    if not (floor.contains(start) and floor.contains(end)):
        return None, "off the reachable floor"
    plan = sweep_skill.sweep_between(env, start, end)
    if plan.refused is not None:
        return None, f"refused: {plan.refused.split(':')[0]}"
    return CbsGroupStep(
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
        sweep_handoff=SweepPlanHandoff.capture(env, start, end, plan, sweep_skill),
    ), ""


def _heading(path: np.ndarray) -> float | None:
    """From a CBS path's start to its end (radians); None if it doesn't move."""
    move = np.asarray(path[-1]) - np.asarray(path[0])
    return None if np.linalg.norm(move) < 1e-9 else math.atan2(move[1], move[0])
