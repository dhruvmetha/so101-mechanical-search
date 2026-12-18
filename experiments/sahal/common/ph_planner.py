"""PHIA and PHIS on the shelf (after Vieira et al., ICRA 2022): persistent homology groups the corridor's blockers,
and one sweep pushes the group nearest the gripper sideways out of the corridor. No CBS.

At a state, the candidates are: the corridor's blockers (`common.ngr`), their persistent radii at or above h
(`common.ph_groups`, h from `ph_sweep.min_radius_m`), and for each radius, ascending, the group nearest the gripper
at that radius and its box sweep (`common.ph_sweep`). Radii that give the same group give one candidate; dropped
sweeps (off the reachable floor, refused by the skill, ...) are counted in `Result.dropped` and left out.

With `fallback` (study 15's option 3, not in the paper), more candidates follow the paper's, in this order: every
group above pushed to the other side; then the nearest group at each persistent radius below h (no h limit, coarsest
first: the nearest group split up), toward its nearer edge, then the other side. A (group, side) pair appears once.
With `grouping` off (study 15's ablation), radius 0 (`ph_groups.singletons`) replaces the persistent radii and h is
0: the one paper candidate is the nearest blocker alone toward its nearer edge, its fallback the other side.

- **PHIA, blind** (`phia_blind`): the smallest valid radius's sweep, run, then again from where things ended, until
  no blocker overlaps the corridor, a sweep fails (rule v2), or `max_sweeps`. No simulation as a check: the sweeps
  are run because that is what executing them does, and its planning time counts only the geometry.
- **PHIA, sim-checked** (`phia_checked`): the same loop, but each candidate is simulated first with I-M4M's validity
  rules (`imm4m.simulate_step`, `rule` strict or relaxed); an invalid one gives way to the next radius. After each
  valid sweep, the exact retrieval check is the goal test (`imm4m.goal_test`). Stops at retrievable, `max_sweeps`, no
  valid radius, or the simulation budget.
- **PHIS** (`phis`): breadth-first over states, every candidate of every state at a depth simulated, each valid
  result goal-tested; the first depth with a retrievable result ends the search, and among its plans the one with
  the least robot time (planned stroke trajectories) wins. Same validity rules and budget.

Budgets count simulations (sweep simulations plus retrieval checks), as study 14. The env is left as it was; run the
plan with `imm4m.execute_plan`. Without a plan, `Result.deepest` holds the first-found longest chain of valid sweeps.

    result = phis(env, max_sweeps=3, max_simulations=30, min_radius_m=ph_sweep.min_radius_m(env, "jaw tips"))
    row = imm4m.execute_plan(env, result.plan if result.found else result.deepest)
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import common  # noqa: F401  sets sys.path and MUJOCO_GL before mujoco loads
import numpy as np

from common import imm4m, ngr, ph_groups, ph_sweep, retrieval_check
from common.imm4m import BudgetSpent, Result, Step
from common.shelf_env import RunLog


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
    return {"min_radius_mm": round(min_radius_m * 1000, 1),
            "merge_radii_mm": " ".join(f"{r * 1000:.1f}" for r in ph_groups.merge_radii(points)),
            "persistent_radii": len(radii),
            "groups_at_radii": " ".join(str(r.n_groups) for r in radii),
            "groups_at_h": len(ph_groups.groups_at(points, min_radius_m)) if names else 0}


def candidates(env, min_radius_m: float, result: Result, fallback: bool = False,
               grouping: bool = True) -> tuple[list[GroupStep], int]:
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
    radii = ph_groups.persistent_radii(points, min_radius_m) if grouping else [ph_groups.singletons(points)]
    wanted = []
    for radius in radii if names else []:
        group = _nearest_group(env, corridor, names, points, radius)
        wanted.append((group, ph_sweep.preferred_side(env, corridor, group), radius, False))
    if fallback:
        wanted += [(group, _other(side), radius, True) for group, side, radius, _ in list(wanted)]
        below = [r for r in ph_groups.persistent_radii(points) if r.radius_m < min_radius_m]
        for radius in sorted(below, key=lambda r: -r.radius_m):
            group = _nearest_group(env, corridor, names, points, radius)
            side = ph_sweep.preferred_side(env, corridor, group)
            wanted += [(group, side, radius, True), (group, _other(side), radius, True)]
    steps, seen = [], set()
    for group, side, radius, is_fallback in wanted:
        if (tuple(group), side) in seen:
            continue
        seen.add((tuple(group), side))
        sweep = ph_sweep.box_sweep(env, corridor, group, side)
        if sweep.dropped is not None:
            result.dropped[sweep.dropped] += 1
            continue
        steps.append(GroupStep(" ".join(group), sweep.start_xy, sweep.end_xy, sweep.end_xy, 1, radius.radius_m,
                               radius.n_groups, len(names), sweep.robot_time_s, side, is_fallback))
    return steps, len(names)


def phia_blind(env, max_sweeps: int, min_radius_m: float, fallback: bool = False) -> Result:
    """PHIA without simulation: run the smallest valid radius's sweep, observe, repeat (module docstring)."""
    result = Result(stop_reason="sweep budget")
    root = retrieval_check.snapshot(env)
    geometry_s = 0.0
    try:
        while len(result.plan) < max_sweeps:
            started = time.perf_counter()
            steps, n_blockers = candidates(env, min_radius_m, result, fallback)
            geometry_s += time.perf_counter() - started
            if n_blockers == 0:
                result.stop_reason = "corridor clear"
                break
            failed = "no candidate"
            for step in steps:
                env.log = RunLog()
                failed = imm4m.execute_sweep(env, step)
                if failed != "sweep refused":
                    result.plan.append(step)
                    break
                result.refused += 1
            if failed is not None:
                known = failed in ("no candidate", "sweep refused")
                result.stop_reason = failed if known else f"sweep failed: {failed}"
                break
    finally:
        retrieval_check.restore(env, root)
    result.found = result.stop_reason == "corridor clear"
    result.deepest = list(result.plan)
    result.planning_s = geometry_s
    return result


def phia_checked(env, max_sweeps: int, max_simulations: int, min_radius_m: float,
                 fallback: bool = False, rule: str = "strict") -> Result:
    """PHIA with each sweep simulated first; an invalid one gives way to the next radius (module docstring). The
    start is taken as known blocked."""
    result = Result(stop_reason="sweep budget")
    root = retrieval_check.snapshot(env)
    started = time.perf_counter()
    check_budget = _budget(result, max_simulations)
    try:
        while len(result.plan) < max_sweeps:
            steps, _ = candidates(env, min_radius_m, result, fallback)
            state = retrieval_check.snapshot(env)
            valid = None
            for step in steps:
                if imm4m.simulate_step(env, step, result, check_budget, rule):
                    valid = step
                    break
                retrieval_check.restore(env, state)
            if valid is None:
                result.stop_reason = "no valid radius" if steps else "no candidate"
                break
            result.plan.append(valid)
            result.deepest = list(result.plan)
            if imm4m.goal_test(env, result, check_budget):
                result.found, result.stop_reason = True, "retrievable"
                break
    except BudgetSpent as spent:
        result.stop_reason = str(spent)
    finally:
        retrieval_check.restore(env, root)
    if not result.found:
        result.plan = []
    result.planning_s = time.perf_counter() - started
    return result


def phis(env, max_sweeps: int, max_simulations: int, min_radius_m: float, fallback: bool = False,
         rule: str = "strict", grouping: bool = True) -> Result:
    """Breadth-first search over every valid radius at each state (module docstring). The start is taken as known
    blocked."""
    return phis_budgets(env, (max_sweeps,), max_simulations, min_radius_m, fallback, rule, grouping)[max_sweeps]


def phis_budgets(env, budgets: tuple[int, ...], max_simulations: int, min_radius_m: float, fallback: bool = False,
                 rule: str = "strict", grouping: bool = True) -> dict[int, Result]:
    """PHIS for several sweep budgets in one search. Breadth-first finishes depth b before anything deeper, so the
    search's state after depth b is what a search limited to b sweeps returns: its Result is taken there (planning
    time up to then). The start is taken as known blocked."""
    result = Result(stop_reason="exhausted")
    root = retrieval_check.snapshot(env)
    started = time.perf_counter()
    check_budget = _budget(result, max_simulations)
    level: list[tuple[retrieval_check.Snapshot, list[GroupStep]]] = [(root, [])]
    solutions: list[list[GroupStep]] = []
    results: dict[int, Result] = {}

    def finish(stop_reason: str) -> Result:
        done = copy.deepcopy(result)
        done.stop_reason = stop_reason
        if solutions:
            done.found, done.stop_reason = True, "retrievable"
            done.plan = min(solutions, key=lambda chain: sum(s.robot_time_s for s in chain))
        done.planning_s = time.perf_counter() - started
        return done

    try:
        for depth in range(1, max(budgets) + 1):
            next_level = []
            for state, chain in level:
                retrieval_check.restore(env, state)
                steps, _ = candidates(env, min_radius_m, result, fallback, grouping)
                for step in steps:
                    retrieval_check.restore(env, state)
                    if not imm4m.simulate_step(env, step, result, check_budget, rule):
                        continue
                    child = [*chain, step]
                    if len(child) > len(result.deepest):
                        result.deepest = child
                    if imm4m.goal_test(env, result, check_budget):
                        solutions.append(child)
                    else:
                        next_level.append((retrieval_check.snapshot(env), child))
            if solutions or not next_level:
                break
            if depth in budgets:
                results[depth] = finish("sweep budget")
            level = next_level
        stop_reason = "exhausted"
    except BudgetSpent as spent:
        stop_reason = str(spent)
    finally:
        retrieval_check.restore(env, root)
    for budget in budgets:
        results.setdefault(budget, finish(stop_reason))
    return results


def _nearest_group(env, corridor: ngr.Corridor, names: list[str], points: np.ndarray,
                   radius: ph_groups.PersistentRadius) -> list[str]:
    """The group nearest the gripper at this radius, as cylinder names."""
    groups = [[names[i] for i in group] for group in ph_groups.groups_at(points, radius.radius_m)]
    return ph_sweep.closest_group(env, corridor, groups)


def _other(side: str) -> str:
    return "right" if side == "left" else "left"


def _points(env, names: list[str]) -> np.ndarray:
    return np.array([env.env.cylinder_pose(n)["pos"][:2] for n in names], dtype=np.float64).reshape(-1, 2)


def _budget(result: Result, max_simulations: int):
    def check_budget() -> None:
        if result.simulations >= max_simulations:
            raise BudgetSpent("simulation budget")
    return check_budget
