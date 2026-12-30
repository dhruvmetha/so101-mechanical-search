"""Known-state method interface and independent evaluator for Study 42."""

from time import perf_counter as clock
from copy import deepcopy
import numpy as np
from . import phim
from ..envs import transitions as tx
from ..envs.shelf import direct_plan


class Game:
    def __init__(self, p, executor, budget, depth, deadline):
        self.root, self.seed, self.depth = p.root, p.seed, depth
        self._problem, self._executor = p, executor
        self.budget, self.deadline = budget, deadline
        self.branches = {}
        self.refusals = {}
        self.report = dict(
            calls=0,
            physical=0,
            steps=0,
            cache_hits=0,
            attempts=[],
            waves=[],
            proposal_s=0.0,
            timeout=False,
        )

    def branch(self, state):
        if state not in self.branches:
            self.branches[state] = self._problem.node(state)
        return self.branches[state]

    def remaining(self):
        if self.deadline is not None and clock() >= self.deadline:
            self.report["timeout"] = True
            return 0
        return self.budget - self.report["calls"]

    def proposals(self, state):
        t = clock()
        result = tx.proposals(self.branch(state))
        self.report["proposal_s"] += clock() - t
        return result

    def counts(self, state, r, edge=None):
        if edge and edge.goal:
            return edge.info["terminal_counts"]
        return tx.counts(self.branch(state).node, r)

    def evaluate(self, jobs):
        r = self.report
        if not 0 < len(jobs) <= self.budget - r["calls"]:
            raise ValueError("wave exceeds remaining budget")
        t = clock()
        # Only CBS revisits the very same geometry at the same vertex.
        # Never cache or deduplicate a physical evaluation.
        key = None
        state, push, _, _ = jobs[0]
        if len(jobs) == 1 and push.radius is None and push.step is not None:
            key = (state, push.step)
        if key in self.refusals:
            edge = deepcopy(self.refusals[key])
            edge.info.update(attempt_s=0.0, cached_refusal=True)
            edges, metrics = [edge], {}
            r["cache_hits"] += 1
        else:
            edges, metrics = self._executor.run([(s, a) for s, a, _, _ in jobs])
            if key is not None and not edges[0].cost:
                self.refusals[key] = deepcopy(edges[0])
        elapsed = clock() - t
        fill = 0
        for (s, a, d, parent), edge in zip(jobs, edges, strict=True):
            info = edge.info
            if edge.cost != int(info["steps"] > 0):
                raise RuntimeError("inconsistent stroke charge")
            fill += edge.cost
            r["steps"] += info["steps"]
            info.update(
                radius=a.radius,
                direction=a.direction,
                action=a.step.pair if a.step else None,
            )
            if edge.successor is not None:
                info["state_sha"] = self._problem.fingerprint(edge.successor)
            r["attempts"].append([d, parent, edge.cost, edge.stage, info])
        r["calls"] += fill
        r["physical"] += fill
        r["waves"].append(
            dict(size=len(jobs), fill=fill, seconds=elapsed, backend=metrics)
        )
        return edges


def solve(
    problem,
    method,
    *,
    arm="serial",
    width=1,
    budget=32,
    depth=3,
    timeout=None,
):
    if method not in ("phim", "i_m4m") or any(
        type(x) != int or x < 1 for x in (width, budget, depth)
    ):
        raise ValueError("invalid configuration")
    if timeout is not None and (not np.isfinite(timeout) or timeout < 0):
        raise ValueError("invalid timeout")
    if arm == "serial" and width != 1 or method == "i_m4m" and arm != "serial":
        raise ValueError("invalid schedule")
    problem.reset()
    if arm == "serial" and hasattr(problem, "reserve_search"):
        problem.reserve_search(budget)
    start = clock()
    executor = tx.Executor(problem, arm, width)
    game = Game(
        problem, executor, budget, depth, None if timeout is None else start + timeout
    )
    try:
        plan = None
        if "retrieval" in problem.meta and game.remaining():
            plan = direct_plan(problem, game.report)
        if plan is None and ("retrieval" not in problem.meta or game.remaining()):
            if method == "phim":
                plan = phim.search(game, width)
            else:
                from .im4m import search

                plan = search(game)
        if game.deadline is not None and clock() >= game.deadline:
            # Cooperative deadlines never cancel physical work in flight.
            game.report.update(timeout=True, late_goal=plan is not None)
            plan = None
    finally:
        executor.close()
        problem.restore(problem.root)
    return game.report, plan
