"""Push-only I-M4M. Thesis §6.3.2 priority over §5 graph expansion."""

import heapq
import itertools
from dataclasses import dataclass, field
from time import perf_counter as clock
import numpy as np
from .phim import Push
from ..actions import Action
from . import cbs


@dataclass
class Vertex:
    state: object
    path: tuple
    index: int
    reexpands: int = 0
    invalid: set = field(default_factory=set)
    valid: set = field(default_factory=set)
    grid: object = None
    deadline: float | None = None

    def priority(self):
        return -len(self.path), self.reexpands, self.index


class Deadline(Exception):
    pass


class Grid:
    """Scene-local lattices. Remove precise invalid terminal cells, never transit cells."""

    def __init__(self, cbs, problem):
        self.cbs, self.problem = cbs, problem
        self.agents = {n: cbs._Agent(problem, i) for i, n in enumerate(problem.names)}

        self.memo = {n: {} for n in problem.names}
        self.hits = 0
        self.removed = set()
        self.deadline = None

    def low_level(self, agent, constraints, others, radius):
        if self.deadline is not None and clock() >= self.deadline:
            raise Deadline
        # Fixed lattice, radius and goals until invalidation. Paths include
        # all waits. The low level only consults the ordered XY time series.
        cache = self.memo[agent.name]
        key = constraints, tuple(a.tobytes() for a in others)
        if key in cache:
            self.hits += 1
            return cache[key]
        result = self.cbs._low_level(agent, constraints, others, radius)
        if len(cache) < 1024:
            cache[key] = result
        return result

    def solve(self, invalid):
        if not self.removed.issubset(invalid):
            raise ValueError("goal exclusions are monotone within one vertex")
        new = invalid - self.removed
        self.removed.update(new)
        changed = set()
        for n, xy in new:
            a = self.agents[n]
            cell = tuple(np.rint((np.asarray(xy) - a.origin) / a.grid).astype(int))
            if cell in a.goals:
                a.goals.remove(cell)
                changed.add(n)
        for n in changed:
            a = self.agents[n]
            a.distance = a._distance_to_goal()
            self.memo[n].clear()
        return solve(self.cbs, self.agents, self.problem.radius_m, self.low_level)


def solve(cbs, agents, radius, low_level):
    """Pinned CBS high level with precomputed agent-specific goal sets.
    Same low level, conflict splitting, caps and tie ordering as common.cbs.solve."""
    constraints = {n: cbs._Constraints() for n in agents}
    paths, costs = {}, {}
    for n, a in agents.items():
        choice = low_level(a, constraints[n], cbs._positions(agents, paths), radius)
        if choice is None:
            return None
        paths[n], costs[n] = choice
    serial = itertools.count()
    queue = [(sum(costs.values()), 0, next(serial), constraints, paths, costs)]
    for count in range(1, cbs.MAX_CT_NODES + 1):
        if not queue:
            break
        _, _, _, constraints, paths, costs = heapq.heappop(queue)
        conflict = cbs._first_conflict(agents, paths, radius)
        if conflict is None:
            return cbs.Solution(
                {
                    n: np.array([agents[n].world(c) for c in p])
                    for n, p in paths.items()
                },
                costs,
                count,
            )
        for n, more in cbs._split(conflict, agents, paths):
            child = {**constraints, n: constraints[n] | more}
            others = cbs._positions(agents, {k: p for k, p in paths.items() if k != n})
            choice = low_level(agents[n], child[n], others, radius)
            if choice is None:
                continue
            cp, cc = {**paths, n: choice[0]}, {**costs, n: choice[1]}
            heapq.heappush(
                queue,
                (
                    sum(cc.values()),
                    cbs._count_conflicts(agents, cp, radius),
                    next(serial),
                    child,
                    cp,
                    cc,
                ),
            )
    return None


def propose(branch, v, record):
    with branch.geometry() as geometry:
        env, corr, solver, paths = (
            geometry.env,
            geometry.corridor,
            geometry.solver,
            geometry.paths,
        )
        if corr is None:
            return []
        if v.grid is None:
            v.grid = Grid(
                cbs, solver.shelf_problem(env, corr, forbid_toward_robot=False)
            )
        v.grid.deadline = v.deadline
        hits = v.grid.hits
        solution = v.grid.solve(v.invalid)
        record["low_level_hits"] = v.grid.hits - hits
        if solution is None:
            record["mapf_failed"] = True
            return []
        record.update(ct=solution.ct_nodes, cost=solution.cost, paths=solution.paths)
        moves = []
        for name in solution.movers():
            path = solution.paths[name]
            sweeps, reason = paths.path_sweeps(env, v.grid.problem, name, path)
            action = None
            if sweeps:
                first = sweeps[0]
                action = Action(name, first.start_xy, first.end_xy)
            moves.append(
                (
                    (name, tuple(path[-1])),
                    Push(
                        action, None, name, None if action else reason or "no segment"
                    ),
                )
            )
        return moves


def search(game, generate=propose):
    root = Vertex(game.root, (), 0)
    queue = [(root.priority(), root)]
    ids = itertools.count(1)
    history = game.report["expansions"] = []
    while queue and game.remaining():
        priority, v = heapq.heappop(queue)
        record = dict(priority=priority, invalid=sorted(v.invalid))
        history.append(record)
        t = clock()
        v.deadline = getattr(game, "deadline", None)
        try:
            moves = generate(game.branch(v.state), v, record)
        except Deadline:
            game.report["timeout"] = True
            record["partial"] = True
            moves = []
        record["mapf_s"] = clock() - t
        game.report["proposal_s"] += record["mapf_s"]
        if not moves:
            continue
        failed = set()
        for key, push in moves:
            if not game.remaining():
                return None
            depth = len(v.path) + 1
            (edge,) = game.evaluate([(v.state, push, depth, v.index)])
            edge.info["mapf_goal"] = key
            if edge.goal:
                return v.path + (edge.command,)
            if edge.successor is None:
                failed.add(key)
            else:
                v.valid.add(key)
                if depth < game.depth:
                    child = Vertex(edge.successor, v.path + (edge.command,), next(ids))
                    edge.info["child"] = child.index
                    heapq.heappush(queue, (child.priority(), child))
        # §5.4. Invalid pushes first. When none are new, hallucinate
        # previous valid goals so that backtracking explores alternatives.
        new = (failed - v.invalid) or (v.valid - v.invalid)
        if new:
            v.invalid.update(new)
            v.reexpands += 1
            heapq.heappush(queue, (v.priority(), v))
    return None
