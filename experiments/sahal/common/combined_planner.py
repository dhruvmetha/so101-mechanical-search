"""The combined planner (study 16, stage 3): PHIS + fallback's search with group-CBS candidates first.

At each state the candidates are `group_cbs.candidates` (nearest group first), then `ph_planner.candidates` with
fallbacks (the paper's persistent groups, then the same to the other side, then finer groupings below h). If CBS
finds no solution at a state, only the PH candidates remain. The search is breadth-first over states, as PHIS's
(`ph_planner.phis_budgets`): each candidate is simulated with `imm4m.simulate_step` (the rule, strict or relaxed) and
each valid result goal-tested. Which retrievable plan wins (`first_found`):
- False, rule A ("least robot time", PHIS's): every candidate at the first depth with a retrievable result is
  simulated, and among its plans the one with the least planned robot time wins. The candidates' order then matters
  only when the simulation budget runs out partway through a depth.
- True, rule B ("first found", Sahal, 2026-12-17): the search stops at the first retrievable result, in candidate
  order, so group-CBS sweeps are preferred.
Budgets count simulations; several sweep budgets come from one search, each budget's Result taken after its depth.

`breadth_first` is that search for any candidate function. `ph_planner.phis_budgets` is the same loop with the PH
candidates built in and rule A; it is left as it is (study 15's code is not changed). Study 16's rule A tiny test
checked that `plan_budgets(..., group_cbs_first=False, first_found=False)` returns exactly what `phis_budgets` with
fallbacks returns (35 of 35 scenes, both budgets).

    results = plan_budgets(env, (1, 3), max_simulations=30, min_radius_m=h, rule="relaxed", first_found=True)
    row = imm4m.execute_plan(env, results[3].plan if results[3].found else results[3].deepest)
"""

from __future__ import annotations

import copy
import time
from typing import Callable

import common  # noqa: F401  sets sys.path and MUJOCO_GL before mujoco loads

from common import group_cbs, imm4m, ph_planner, retrieval_check
from common.imm4m import BudgetSpent, Result, Step


def candidates(env, min_radius_m: float, result: Result, group_cbs_first: bool = True) -> list[Step]:
    """Group-CBS sweeps (if `group_cbs_first`), then PH + fallback sweeps, at this state."""
    first = group_cbs.candidates(env, result) if group_cbs_first else []
    steps, _ = ph_planner.candidates(env, min_radius_m, result, fallback=True)
    return [*first, *steps]


def plan_budgets(env, budgets: tuple[int, ...], max_simulations: int, min_radius_m: float, rule: str = "relaxed",
                 group_cbs_first: bool = True, first_found: bool = True) -> dict[int, Result]:
    """The combined planner for several sweep budgets in one search (module docstring). The start is taken as known
    blocked."""
    return breadth_first(env, budgets, max_simulations,
                         lambda result: candidates(env, min_radius_m, result, group_cbs_first), rule, first_found)


def breadth_first(env, budgets: tuple[int, ...], max_simulations: int,
                  candidates_at: Callable[[Result], list[Step]], rule: str, first_found: bool) -> dict[int, Result]:
    """Breadth-first search (module docstring; `first_found` picks rule B over rule A) over `candidates_at(result)`,
    called with the env in the state to expand. The env is put back as it was."""
    result = Result(stop_reason="exhausted")
    root = retrieval_check.snapshot(env)
    started = time.perf_counter()
    check_budget = ph_planner._budget(result, max_simulations)
    level: list[tuple[retrieval_check.Snapshot, list[Step]]] = [(root, [])]
    solutions: list[list[Step]] = []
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
                steps = candidates_at(result)
                for step in steps:
                    retrieval_check.restore(env, state)
                    if not imm4m.simulate_step(env, step, result, check_budget, rule):
                        continue
                    child = [*chain, step]
                    if len(child) > len(result.deepest):
                        result.deepest = child
                    if imm4m.goal_test(env, result, check_budget):
                        solutions.append(child)
                        if first_found:
                            break
                    else:
                        next_level.append((retrieval_check.snapshot(env), child))
                if solutions and first_found:
                    break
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
