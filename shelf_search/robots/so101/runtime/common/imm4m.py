"""Historical one-step CBS proposals. The full planner lives in planners.im4m."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


from shelf_search.robots.so101.runtime.common import cbs, ngr, push_from_path
from shelf_search.robots.so101.runtime.common.sweep_handoff import SweepPlanHandoff

RED_MOVED_LIMIT_M = (
    0.005  # a sweep that moves the red farther than this is invalid ("red not pushed")
)
BLOCKER_MOVED_M = (
    0.005  # execute_plan's records: a blocker counts as moved by a sweep from this far
)
REPLANS_PER_STATE = (
    1  # E-M4M: CBS runs again this many times at a state, with failed goals penalised
)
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
    # A just-built trajectory may be handed to the immediate evaluator.  It is
    # process-local, excluded from comparisons and explicitly cleared on pickle.
    sweep_handoff: SweepPlanHandoff | None = field(
        default=None, compare=False, repr=False, kw_only=True
    )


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
    no_candidates: int = (
        0  # CBS calls whose paths gave no sweep (all dropped, or nothing to move)
    )
    dropped: Counter = field(
        default_factory=Counter
    )  # why candidate paths had no first sweep
    invalid: Counter = field(
        default_factory=Counter
    )  # simulated sweeps by what made them invalid
    planning_s: float = 0.0
    relaxed_accepted: int = (
        0  # sweeps valid only under the relaxed rule (they touched or moved the red)
    )
    # the relaxed rule's retrieval check on the state just simulated, reused as its goal test (None: not checked)
    known_retrievable: bool | None = None

    @property
    def simulations(self) -> int:
        return self.sweep_simulations + self.retrieval_checks


def _candidates(
    env, failed_goals: dict[str, list[tuple[float, float]]], result: Result
) -> list[Step]:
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
                name, sweeps[0].start_xy, sweeps[0].end_xy, tuple(path[-1]), len(sweeps)
            )
        )
    if not steps:
        result.no_candidates += 1
    return steps


def _key(step: Step) -> tuple:
    return (
        step.cylinder,
        *(round(v * 1000 / CANDIDATE_KEY_MM) for v in (*step.start_xy, *step.end_xy)),
    )
