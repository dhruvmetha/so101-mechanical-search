"""An I-M4M-style planner: depth-first search over scene states, CBS saying where the grays go, physics deciding
which sweeps work.

M4M (Saxena and Likhachev, "Planning for manipulation among movable objects: deciding which objects go where, in
what order, and how", 2023) uses multi-agent path finding to choose where obstacles go and simulation to check the
pushes; the interleaved version (I-M4M) runs one push, then plans again from where things ended; E-M4M penalises
goals near ones that failed. Here, on full simulator state, at each state of the search:

1. Goal test: `retrieval_check.can_retrieve(mode="exact")` (pick + pull simulated). Skipped at the root when the
   caller knows the red is blocked there.
2. Depth limit: a plan has at most `max_sweeps` sweeps.
3. CBS from the current state (`common.cbs.shelf_problem`: every gray on the board an agent, the red an obstacle, no
   move toward the robot since the sweep skill refuses those). Every agent CBS moves gives one candidate, earliest
   mover first: the first sweep of its path (`common.push_from_path`). A gray outside the corridor that must make
   room is a candidate too, so it can go first. Interleaved: only that sweep runs, then CBS plans again.
4. Each candidate is simulated from this state (`retrieval_check.simulation_copy` puts the state back after). Valid:
   rule v2 says nothing failed (no topple, jam, cylinder off the board, arm on the shelf, blow-up), the arm never
   touched the red and the red moved less than RED_MOVED_LIMIT_M. The search continues from each valid result in
   turn and backtracks when a branch fails.
5. E-M4M: when every candidate at a state has failed, their cylinders' CBS goals are recorded as failed there and
   CBS plans again with its penalty on goals near them, up to REPLANS_PER_STATE more times; candidates already tried
   are skipped.

It stops when the goal test passes, the simulation budget (sweep simulations plus retrieval checks) or the optional
wall-time budget is spent, or the tree is exhausted. A study should budget simulations, not seconds, so the result
doesn't depend on the machine; wall time is recorded either way. The search never leaves the env changed: run the
plan with `execute_plan`. If no plan was found, `Result.deepest` holds the first-found longest chain of valid sweeps.

    result = plan(env, max_sweeps=3, max_simulations=40, start_blocked=True)
    row = execute_plan(env, result.plan if result.found else result.deepest)
    results = plan_budgets(env, (1, 3), max_simulations=30, start_blocked=True)   # the root's work done once

`simulate_step` is the validity rule on its own (study 15's planners use it too). `first_valid(env, steps,
max_simulations)` applies the same rules to a given ranked list of single sweeps and keeps the first valid one
(study 14's "heuristic + sim check").
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import common  # noqa: F401  sets sys.path and MUJOCO_GL before mujoco loads
import numpy as np

from common import cbs, ngr, push_from_path, random_sweeps, retrieval_check
from common.shelf_env import RunLog
from skills import sweep as sweep_skill
from so101sim.shelf import TARGET, TOPPLE_DEG

RED_MOVED_LIMIT_M = 0.005  # a sweep that moves the red farther than this is invalid ("red not pushed")
BLOCKER_MOVED_M = 0.005  # execute_plan's records: a blocker counts as moved by a sweep from this far
REPLANS_PER_STATE = 1  # E-M4M: CBS runs again this many times at a state, with failed goals penalised
CANDIDATE_KEY_MM = 1  # candidates whose start and end agree to this (mm) on the same cylinder count as tried
# validity rules: "strict" (study 14): the red untouched and unmoved; "relaxed" (study 15): touching or moving the
# red is allowed when nothing toppled (rule v2, the red included) and the red is still retrievable after the sweep
RULES = ("strict", "relaxed")
RED_DISTURBED = ("arm touched the red", "red moved")  # what the relaxed rule forgives


@dataclass(frozen=True)
class Step:
    """One sweep of a plan: the cylinder, the stroke (world xy, m) and where CBS wanted the cylinder to end."""

    cylinder: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    path_sweeps: int  # sweeps the whole CBS path needed (only the first runs; then CBS plans again)


@dataclass
class Result:
    found: bool = False
    plan: list[Step] = field(default_factory=list)
    deepest: list[Step] = field(default_factory=list)
    stop_reason: str = ""
    sweep_simulations: int = 0
    retrieval_checks: int = 0
    refused: int = 0  # candidates the skill or the env refused before any physics
    cbs_calls: int = 0
    cbs_failures: int = 0
    no_candidates: int = 0  # CBS calls whose paths gave no sweep (all dropped, or nothing to move)
    dropped: Counter = field(default_factory=Counter)  # why candidate paths had no first sweep
    invalid: Counter = field(default_factory=Counter)  # simulated sweeps by what made them invalid
    planning_s: float = 0.0
    relaxed_accepted: int = 0  # sweeps valid only under the relaxed rule (they touched or moved the red)
    # the relaxed rule's retrieval check on the state just simulated, reused as its goal test (None: not checked)
    known_retrievable: bool | None = None

    @property
    def simulations(self) -> int:
        return self.sweep_simulations + self.retrieval_checks


class BudgetSpent(Exception):
    pass


@dataclass
class _Work:
    """What a piece of root-level work did to a Result: budget checks made, counters added, and its wall time."""

    checks: int = 0
    sweep_simulations: int = 0
    retrieval_checks: int = 0
    refused: int = 0
    cbs_calls: int = 0
    cbs_failures: int = 0
    no_candidates: int = 0
    relaxed_accepted: int = 0
    dropped: Counter = field(default_factory=Counter)
    invalid: Counter = field(default_factory=Counter)
    seconds: float = 0.0

    _COUNTS = ("sweep_simulations", "retrieval_checks", "refused", "cbs_calls", "cbs_failures", "no_candidates",
               "relaxed_accepted")

    @classmethod
    def between(cls, before: Result, after: Result, checks: int, seconds: float) -> "_Work":
        work = cls(checks=checks, seconds=seconds, dropped=after.dropped - before.dropped,
                   invalid=after.invalid - before.invalid)
        for name in cls._COUNTS:
            setattr(work, name, getattr(after, name) - getattr(before, name))
        return work

    def replay(self, result: Result, check_budget) -> None:
        """Add this work to `result` with the same budget checks: first the checks that added nothing (a sweep the
        env refused after its check), then one check before each simulation, so the budget runs out where it would."""
        for _ in range(self.checks - self.sweep_simulations - self.retrieval_checks):
            check_budget()
        for name in ("sweep_simulations", "retrieval_checks"):
            for _ in range(getattr(self, name)):
                check_budget()
                setattr(result, name, getattr(result, name) + 1)
        for name in ("refused", "cbs_calls", "cbs_failures", "no_candidates", "relaxed_accepted"):
            setattr(result, name, getattr(result, name) + getattr(self, name))
        result.dropped.update(self.dropped)
        result.invalid.update(self.invalid)


@dataclass
class _Child:
    """One root candidate's simulated sweep and, if valid, the goal test of its result."""

    work: _Work
    valid: bool
    state: retrieval_check.Snapshot | None
    retrievable: bool | None


@dataclass
class RootMemo:
    """Root-level work shared by plans from the same start that differ only in their sweep budget: the CBS candidates
    for each set of failed goals, and each root candidate's simulation and goal test. A plan given the memo replays
    stored work into its Result with the same budget checks, so it finds exactly what it would alone. Use one memo per
    start state; `replayed_s` holds the stored wall time a plan reused (added to its planning time)."""

    candidates: dict = field(default_factory=dict)
    children: dict = field(default_factory=dict)


def plan(env, max_sweeps: int, max_simulations: int, time_budget_s: float | None = None,
         start_blocked: bool = False, rule: str = "strict", memo: RootMemo | None = None) -> Result:
    """Search from the env's current state; the env is left as it was. See the module docstring. With `memo`, the
    root's candidates, simulations and goal tests are taken from it when stored there, and stored when not
    (plan_budgets); the planning time then counts the stored work's wall time too."""
    result = Result()
    started = time.perf_counter()
    replayed_s = 0.0
    checks = [0]

    def check_budget() -> None:
        checks[0] += 1
        if result.simulations >= max_simulations:
            raise BudgetSpent("simulation budget")
        if time_budget_s is not None and time.perf_counter() - started > time_budget_s:
            raise BudgetSpent("time budget")

    def root_candidates(failed_goals: dict) -> list[Step]:
        nonlocal replayed_s
        key = repr(sorted((name, tuple(map(tuple, goals))) for name, goals in failed_goals.items()))
        if key in memo.candidates:
            steps, work = memo.candidates[key]
            work.replay(result, check_budget)
            replayed_s += work.seconds
            return steps
        before, began = _copy(result), time.perf_counter()
        steps = _candidates(env, failed_goals, result)
        memo.candidates[key] = (steps, _Work.between(before, result, 0, time.perf_counter() - began))
        return steps

    def visit(prefix: list[Step], check: bool) -> bool:
        if check and goal_test(env, result, check_budget):
            result.plan = list(prefix)
            return True
        if len(prefix) >= max_sweeps:
            return False
        failed_goals: dict[str, list[tuple[float, float]]] = {}
        tried: set[tuple] = set()
        for _ in range(1 + REPLANS_PER_STATE):
            if memo is not None and not prefix:
                candidates = root_candidates(failed_goals)
            else:
                candidates = _candidates(env, failed_goals, result)
            fresh = [c for c in candidates if _key(c) not in tried]
            if not fresh:
                break
            for step in fresh:
                tried.add(_key(step))
                if _try(step, prefix):
                    return True
                failed_goals.setdefault(step.cylinder, []).append(step.goal_xy)
        return False

    def _try(step: Step, prefix: list[Step]) -> bool:
        with retrieval_check.simulation_copy(env):
            if memo is not None and not prefix:
                return _try_root(step)
            if not simulate_step(env, step, result, check_budget, rule):
                return False
            return _deeper([*prefix, step])

    def _try_root(step: Step) -> bool:
        """A root candidate through the memo: replayed if stored, else simulated, goal-tested and stored."""
        nonlocal replayed_s
        child = memo.children.get(_key(step))
        if child is not None:
            child.work.replay(result, check_budget)
            replayed_s += child.work.seconds
            if not child.valid:
                return False
            retrieval_check.restore(env, child.state)
        else:
            before, began, checks_before = _copy(result), time.perf_counter(), checks[0]
            valid = simulate_step(env, step, result, check_budget, rule)
            retrievable = goal_test(env, result, check_budget) if valid else None
            child = _Child(_Work.between(before, result, checks[0] - checks_before, time.perf_counter() - began),
                           valid, retrieval_check.snapshot(env) if valid else None, retrievable)
            memo.children[_key(step)] = child
            if not valid:
                return False
        chain = [step]
        if len(chain) > len(result.deepest):
            result.deepest = chain
        if child.retrievable:
            result.plan = chain
            return True
        return visit(chain, check=False)

    def _deeper(chain: list[Step]) -> bool:
        if len(chain) > len(result.deepest):
            result.deepest = chain
        return visit(chain, check=True)

    try:
        result.found = visit([], check=not start_blocked)
        result.stop_reason = "retrievable" if result.found else "exhausted"
    except BudgetSpent as spent:
        result.stop_reason = str(spent)
    result.planning_s = time.perf_counter() - started + replayed_s
    return result


def plan_budgets(env, budgets: tuple[int, ...], max_simulations: int, start_blocked: bool = False,
                 rule: str = "strict") -> dict[int, Result]:
    """`plan` for each sweep budget from the same start, sharing the root's work through one RootMemo (smallest
    budget first). Each Result is what `plan` alone would return, but for wall times."""
    memo = RootMemo()
    return {budget: plan(env, budget, max_simulations, start_blocked=start_blocked, rule=rule, memo=memo)
            for budget in sorted(budgets)}


def _copy(result: Result) -> Result:
    """A copy of a Result's counters (for measuring what some work added)."""
    return Result(sweep_simulations=result.sweep_simulations, retrieval_checks=result.retrieval_checks,
                  refused=result.refused, cbs_calls=result.cbs_calls, cbs_failures=result.cbs_failures,
                  no_candidates=result.no_candidates, dropped=Counter(result.dropped),
                  invalid=Counter(result.invalid), relaxed_accepted=result.relaxed_accepted)


def first_valid(env, steps: list[Step], max_simulations: int, rule: str = "strict") -> Result:
    """Simulate the given sweeps in order from the current state, with the planner's validity rules, and stop at
    the first valid one ("heuristic + sim check" in study 14). found: one was valid within `max_simulations` sweep
    simulations; plan: [it]. The env is left as it was."""
    result = Result(stop_reason="exhausted")
    started = time.perf_counter()

    def check_budget() -> None:
        if result.sweep_simulations >= max_simulations:
            raise BudgetSpent("simulation budget")

    try:
        for step in steps:
            with retrieval_check.simulation_copy(env):
                valid = simulate_step(env, step, result, check_budget, rule)
                result.known_retrievable = None
            if valid:
                result.found, result.plan, result.stop_reason = True, [step], "valid sweep"
                break
    except BudgetSpent as spent:
        result.stop_reason = str(spent)
    result.planning_s = time.perf_counter() - started
    return result


def execute_plan(env, steps: list[Step], records: list[dict] | None = None) -> dict:
    """Run the sweeps from the current state, then grasp + pull unless a sweep failed. Leaves the env where it ended
    (callers wrap it in retrieval_check.simulation_copy). Returns the outcome by rule v2, retrieved, toppled. With
    `records`, one dict per executed sweep is appended: the corridor's blockers before it and which of them it moved
    (`moved_blockers`)."""
    env.log = RunLog()
    out = {"executed_sweeps": 0}
    for step in steps:
        env.phase = f"sweep {out['executed_sweeps'] + 1}"
        before = _blocker_positions(env) if records is not None else None
        failed = execute_sweep(env, step)
        if failed == "sweep refused":
            return {**out, "outcome": failed, "retrieved": False, "toppled": False}
        out["executed_sweeps"] += 1
        if records is not None:
            records.append(_moved(env, before))
        if failed is not None:
            return {**out, "outcome": failed, "retrieved": False, "toppled": failed == "toppled",
                    "max_tilt_deg": round(env.log.max_cylinder_tilt_deg, 1)}
    return {**out, **retrieve(env)}


def execute_sweep(env, step: Step) -> str | None:
    """Run one sweep in the env as it is; "sweep refused" (nothing moved), rule v2's failure, or None."""
    sweep_plan = sweep_skill.sweep_between(env, step.start_xy, step.end_xy)
    if sweep_plan.refused is not None:
        return "sweep refused"
    info = sweep_skill.execute(env, sweep_plan)
    if info["refused"] is not None:
        return "sweep refused"
    return random_sweeps.classify_v2(env.log, info["failure"])


def retrieve(env) -> dict:
    """Grasp + pull the red from the current state: outcome, retrieved, why, toppled (in the whole RunLog)."""
    env.phase = "pick + pull"
    result = retrieval_check.pick_and_pull(env, env.env.cylinder_pose(TARGET)["pos"][:2].copy())
    toppled = env.log.max_cylinder_tilt_deg > TOPPLE_DEG or "toppled" in result["reason"]
    return {"outcome": "retrieved" if result["success"] else "still blocked", "retrieved": result["success"],
            "retrieve_reason": result["reason"], "toppled": toppled,
            "max_tilt_deg": round(env.log.max_cylinder_tilt_deg, 1)}


def _blocker_positions(env) -> dict[str, np.ndarray]:
    """The corridor's blockers now (none if the pick plan fails IK) and where each stands."""
    corridor = ngr.retrieval_corridor(env)
    names = ngr.blockers(env, corridor) if corridor is not None else []
    return {n: env.env.cylinder_pose(n)["pos"][:2].copy() for n in names}


def _moved(env, before: dict[str, np.ndarray]) -> dict:
    """Which of the blockers in `before` moved at least BLOCKER_MOVED_M since."""
    moved = [n for n, xy in before.items()
             if np.linalg.norm(env.env.cylinder_pose(n)["pos"][:2] - xy) >= BLOCKER_MOVED_M]
    return {"blockers_before": list(before), "moved_blockers": moved}


def _candidates(env, failed_goals: dict[str, list[tuple[float, float]]], result: Result) -> list[Step]:
    """CBS from the current state, then the first sweep of each mover's path, earliest mover first."""
    corridor = ngr.retrieval_corridor(env)
    if corridor is None:
        result.dropped["no corridor (pick IK)"] += 1
        return []
    problem = cbs.shelf_problem(env, corridor, failed_goals=failed_goals, forbid_toward_robot=True)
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
        steps.append(Step(name, sweeps[0].start_xy, sweeps[0].end_xy, tuple(path[-1]), len(sweeps)))
    if not steps:
        result.no_candidates += 1
    return steps


def goal_test(env, result: Result, check_budget) -> bool:
    """The exact retrieval check (pick + pull simulated, state put back), counted against the budget; reuses the
    relaxed rule's check of this same state if `simulate_step` just made one."""
    if result.known_retrievable is not None:
        known, result.known_retrievable = result.known_retrievable, None
        return known
    check_budget()
    result.retrieval_checks += 1
    return retrieval_check.can_retrieve(env, mode="exact")[0]


def simulate_step(env, step: Step, result: Result, check_budget, rule: str = "strict") -> bool:
    """Run one sweep in physics from the current state (the caller holds a simulation_copy or a snapshot) and judge
    it, counting refusals, simulations and invalid outcomes in `result`. `check_budget` raises once the budget is
    spent. Valid ("strict"): rule v2 reports no failure, the arm never touched the red, the red moved under
    RED_MOVED_LIMIT_M. "relaxed": a sweep that only touched or moved the red is valid if the exact retrieval check
    then says yes (counted as a retrieval check; kept in `result.known_retrievable` for the next goal test)."""
    if rule not in RULES:
        raise ValueError(f"rule {rule!r} not in {RULES}")
    result.known_retrievable = None
    sweep_plan = sweep_skill.sweep_between(env, step.start_xy, step.end_xy)
    if sweep_plan.refused is not None:
        result.refused += 1
        return False
    env.log, env.phase = RunLog(), "sweep"
    red_before = env.env.cylinder_pose(TARGET)["pos"][:2].copy()
    check_budget()
    info = sweep_skill.execute(env, sweep_plan)
    if info["refused"] is not None:  # the env's path check, before any physics
        result.refused += 1
        return False
    result.sweep_simulations += 1
    why = _invalid(env, info, red_before)
    if why in RED_DISTURBED and rule == "relaxed":
        check_budget()
        result.retrieval_checks += 1
        if retrieval_check.can_retrieve(env, mode="exact")[0]:
            result.relaxed_accepted += 1
            result.known_retrievable = True
            return True
        why = f"{why}, not retrievable"
    if why is not None:
        result.invalid[why] += 1
        return False
    return True


def _invalid(env, info: dict, red_before: np.ndarray) -> str | None:
    """Why a simulated sweep is invalid, or None: rule v2's failure, the arm on the red, or the red moved."""
    failed = random_sweeps.classify_v2(env.log, info["failure"])
    if failed is not None:
        return failed
    if env.log.max_contact_force_n > 0:
        return "arm touched the red"
    if np.linalg.norm(env.env.cylinder_pose(TARGET)["pos"][:2] - red_before) >= RED_MOVED_LIMIT_M:
        return "red moved"
    return None


def _key(step: Step) -> tuple:
    return (step.cylinder, *(round(v * 1000 / CANDIDATE_KEY_MM) for v in (*step.start_xy, *step.end_xy)))
