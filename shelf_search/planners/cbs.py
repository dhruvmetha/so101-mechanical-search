"""Conflict-Based Search (Sharon et al. 2015) for the gray cylinders: where each goes so the red's corridor is clear.

Agents are the grays on the board, discs of their real radius. Each agent moves on its own 1 cm lattice anchored at
its true centre (GRID_M; anchoring at the true centre keeps neighbours that start a few millimetres apart from
overlapping at t = 0 after snapping). A cell is free when a disc there stays WALL_GAP_M from the side and back walls,
lies wholly on the board and stays RED_GAP_M from the red (an obstacle, never moved); the start cell is always free.
Moves: the 4 neighbours or wait, one step per unit of time; `blocked_moves` can take some out (I-M4M takes out the
move toward the robot, a sweep the skill refuses). Goal for every agent: any free cell whose disc doesn't overlap the
corridor (`common.ngr.Corridor.overlap_m <= 0`). An agent already outside its goal set costs 0 standing still, so it
moves only when the others need it to.

Low level: A* in space-time on (cell, t) with the node's constraints; cost = the time the agent last arrives at its
goal cell, plus FAILED_GOAL_PENALTY_STEPS for each failed goal of that agent within FAILED_GOAL_RADIUS_M of the cell
(E-M4M's penalty on goals near ones that failed before). Heuristic: the breadth-first distance to the nearest goal
cell, which ignores the penalty and so stays admissible. Ties go to the path with fewer conflicts with the other
agents' current paths (the usual conflict-avoidance table).

High level: a constraint tree, cheapest total cost first. Its first conflict (earliest t) is two discs overlapping at
the same t (vertex) or at the half step between t and t + 1 (a swap or a crossing; edge). It splits into one child
per agent, each forbidding that agent its own cell (vertex) or its own move (edge) at that time; forbidding the exact
cell keeps the search complete for these large agents. When one of the two has already ended its path (most often a
gray standing where it started), the split is a target conflict (Li et al. 2021): either that agent must not end
there by t, or the other keeps its disc clear of it from t on (`_split`). Also complete, and much smaller: a gray
stepping aside for a blocker took 26 tree nodes instead of 5598 in the unit test's narrow bay. Two agents both still
on their start cells never conflict: the scene put them there.

    problem = shelf_problem(env, corridor, failed_goals={"cyl_gray_1": [(0.40, 0.05)]})
    solution = solve(problem)     # None if none was found within MAX_CT_NODES
    solution.paths["cyl_gray_1"]  # (T, 2) world xy per time step
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

GRID_M = 0.01  # lattice spacing
WALL_GAP_M = 0.005  # a disc keeps this far from the side and back walls (pushes into walls jam, study 05)
RED_GAP_M = 0.005  # and this far from the red
FAILED_GOAL_RADIUS_M = (
    0.02  # E-M4M: goal cells within this of a failed goal are penalised
)
FAILED_GOAL_PENALTY_STEPS = 20  # per failed goal nearby, in the cost's unit (steps)
HORIZON_EXTRA_STEPS = 80  # A* looks this many steps past the agent's last constraint
MAX_CT_NODES = 400  # constraint-tree nodes expanded before giving up
MAX_LOW_LEVEL_EXPANSIONS = (
    60_000  # A* expansions per call before giving up on that agent
)
MOVES = (
    (0, 0),
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
)  # wait, +x, -x, +y, -y in lattice steps
TOWARD_ROBOT_MOVE = (-1, 0)  # -x, toward the robot

Cell = tuple[int, int]


@dataclass(frozen=True)
class Problem:
    """Agents' names and start centres (world xy, m), their radius, which centres are free and which are goals."""

    names: tuple[str, ...]
    starts_xy: tuple[tuple[float, float], ...]
    radius_m: float
    bounds_m: tuple[
        float, float, float, float
    ]  # x_min, x_max, y_min, y_max of any centre considered
    free: Callable[[np.ndarray], bool]
    goal: Callable[[np.ndarray], bool]
    blocked_moves: frozenset[Cell] = frozenset()
    failed_goals: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    grid_m: float = GRID_M


@dataclass
class Solution:
    """Each agent's path as world xy per time step (agents stay on their last cell after it ends), the total cost,
    and how hard the search was."""

    paths: dict[str, np.ndarray]
    costs: dict[str, float]
    ct_nodes: int  # constraint-tree nodes expanded

    @property
    def cost(self) -> float:
        return float(sum(self.costs.values()))

    def movers(self) -> list[str]:
        """Agents whose path goes anywhere, earliest first move first (ties: cheaper path first, then name)."""

        def first_move(name: str) -> int:
            path = self.paths[name]
            moved = np.flatnonzero(np.any(np.abs(path - path[0]) > 1e-9, axis=1))
            return int(moved[0]) if moved.size else -1

        moving = [n for n in self.paths if first_move(n) >= 0]
        return sorted(moving, key=lambda n: (first_move(n), self.costs[n], n))


@dataclass(frozen=True)
class _Constraints:
    """One agent's constraints. vertex: not on `cell` at t. edge: not from `cell` to `next` between t and t + 1.
    keep_out: the disc stays clear of a disc at xy (positions and half steps) from t on. no_finish: may not end its
    path on `cell` at or before t."""

    vertex: frozenset[tuple[Cell, int]] = frozenset()
    edge: frozenset[tuple[Cell, Cell, int]] = frozenset()
    keep_out: frozenset[tuple[tuple[float, float], int]] = frozenset()
    no_finish: frozenset[tuple[Cell, int]] = frozenset()

    def __or__(self, other: "_Constraints") -> "_Constraints":
        return _Constraints(
            self.vertex | other.vertex,
            self.edge | other.edge,
            self.keep_out | other.keep_out,
            self.no_finish | other.no_finish,
        )


class _Agent:
    """One agent's lattice: free cells, goal cells, the heuristic and the goal penalty."""

    def __init__(self, problem: Problem, index: int) -> None:
        self.name = problem.names[index]
        self.origin = np.asarray(problem.starts_xy[index], dtype=np.float64)
        self.grid = problem.grid_m
        x_min, x_max, y_min, y_max = problem.bounds_m
        i_range = range(
            int(np.floor((x_min - self.origin[0]) / self.grid)),
            int(np.ceil((x_max - self.origin[0]) / self.grid)) + 1,
        )
        j_range = range(
            int(np.floor((y_min - self.origin[1]) / self.grid)),
            int(np.ceil((y_max - self.origin[1]) / self.grid)) + 1,
        )
        self.free = {
            (i, j) for i in i_range for j in j_range if problem.free(self.world((i, j)))
        } | {(0, 0)}
        self.goals = {c for c in self.free if problem.goal(self.world(c))}
        self.moves = [m for m in MOVES if m not in problem.blocked_moves]
        failed = np.asarray(
            problem.failed_goals.get(self.name, []), dtype=np.float64
        ).reshape(-1, 2)
        self.penalty = (
            dict.fromkeys(self.goals, 0)
            if not len(failed)
            else {
                c: FAILED_GOAL_PENALTY_STEPS
                * int(
                    np.sum(
                        np.linalg.norm(failed - self.world(c), axis=1)
                        <= FAILED_GOAL_RADIUS_M
                    )
                )
                for c in self.goals
            }
        )
        self.distance = self._distance_to_goal()
        self.positions = {c: self.world(c) for c in self.distance}

    def world(self, cell: Cell) -> np.ndarray:
        return self.origin + self.grid * np.asarray(cell, dtype=np.float64)

    def _distance_to_goal(self) -> dict[Cell, int]:
        """Breadth-first steps from each free cell to the nearest goal cell, using only the allowed moves."""
        distance = {c: 0 for c in self.goals}
        queue = deque(self.goals)
        while queue:
            cell = queue.popleft()
            for di, dj in self.moves:
                previous = (cell[0] - di, cell[1] - dj)
                if previous in self.free and previous not in distance:
                    distance[previous] = distance[cell] + 1
                    queue.append(previous)
        return distance


def solve(problem: Problem) -> Solution | None:
    """CBS over the problem's agents; None if an agent has no reachable goal or no solution was found within
    MAX_CT_NODES nodes."""
    agents = {name: _Agent(problem, i) for i, name in enumerate(problem.names)}
    radius = problem.radius_m
    constraints = {name: _Constraints() for name in problem.names}
    paths: dict[str, list[Cell]] = {}
    costs: dict[str, float] = {}
    for name in problem.names:
        planned = _low_level(
            agents[name], constraints[name], _positions(agents, paths), radius
        )
        if planned is None:
            return None
        paths[name], costs[name] = planned
    tie = itertools.count()
    open_nodes = [(sum(costs.values()), 0, next(tie), constraints, paths, costs)]
    expanded = 0
    while open_nodes and expanded < MAX_CT_NODES:
        _, _, _, constraints, paths, costs = heapq.heappop(open_nodes)
        expanded += 1
        conflict = _first_conflict(agents, paths, radius)
        if conflict is None:
            return Solution(
                {
                    n: np.array([agents[n].world(c) for c in paths[n]])
                    for n in problem.names
                },
                costs,
                expanded,
            )
        for name, added in _split(conflict, agents, paths):
            child = {**constraints, name: constraints[name] | added}
            others = _positions(agents, {n: p for n, p in paths.items() if n != name})
            planned = _low_level(agents[name], child[name], others, radius)
            if planned is None:
                continue
            child_paths, child_costs = (
                {**paths, name: planned[0]},
                {**costs, name: planned[1]},
            )
            heapq.heappush(
                open_nodes,
                (
                    sum(child_costs.values()),
                    _count_conflicts(agents, child_paths, radius),
                    next(tie),
                    child,
                    child_paths,
                    child_costs,
                ),
            )
    return None


# ---- low level -----------------------------------------------------------------------------------------------


def _low_level(
    agent: _Agent, constraints: _Constraints, others: list[np.ndarray], radius: float
) -> tuple[list[Cell], float] | None:
    """Space-time A* for one agent under its constraints. Returns (cells per time step, cost) or None."""
    vertex, edge = set(constraints.vertex), set(constraints.edge)
    keep_out = [(np.asarray(xy), t) for xy, t in constraints.keep_out]

    # Static keep-out discs take effect at a fixed time. Cache the first
    # such time per cell / directed half step for this constraint set.
    blocked = {}

    def blocked_from(key, here, there=None):
        if key not in blocked:
            xy = here if there is None else (here + there) / 2
            blocked[key] = min(
                (
                    since
                    for centre, since in keep_out
                    if np.linalg.norm(xy - centre) < 2 * radius
                ),
                default=np.inf,
            )
        return blocked[key]

    if ((0, 0), 0) in vertex or (0, 0) not in agent.distance:
        return None
    if keep_out and blocked_from((0, 0), agent.positions[0, 0]) <= 0:
        return None
    # All other paths hold their final cell indefinitely.
    last_move = max((len(p) - 1 for p in others), default=0)
    conflict_counts = {}
    # ending on a cell at t needs t past its last vertex, wait or no-finish constraint, and no keep-out over it
    last_on_cell: dict[Cell, float] = {}
    for cell, t in [
        *vertex,
        *((c[0], c[2]) for c in edge if c[0] == c[1]),
        *constraints.no_finish,
    ]:
        last_on_cell[cell] = max(t, last_on_cell.get(cell, -1))
    times = (
        [t for _, t in vertex]
        + [c[2] for c in edge]
        + [t for _, t in constraints.keep_out]
    )
    horizon = (
        max(times + [t for _, t in constraints.no_finish] + [0]) + HORIZON_EXTRA_STEPS
    )
    tie = itertools.count()
    # (f, conflicts so far, tie, cell, t, finished): a finished entry means "stay on this goal cell from t on"
    open_set = [(agent.distance[(0, 0)], 0, next(tie), (0, 0), 0, False)]
    parent: dict[tuple[Cell, int], tuple[Cell, int] | None] = {((0, 0), 0): None}
    conflicts_at: dict[tuple[Cell, int], int] = {((0, 0), 0): 0}
    expansions = 0
    while open_set and expansions < MAX_LOW_LEVEL_EXPANSIONS:
        f, conflicts, _, cell, t, finished = heapq.heappop(open_set)
        if finished:
            path = [cell]
            node = parent[(cell, t)]
            while node is not None:
                path.append(node[0])
                node = parent[node]
            return path[::-1], f
        expansions += 1
        here = agent.positions[cell]
        if (
            cell in agent.goals
            and t > last_on_cell.get(cell, -1)
            and (not keep_out or blocked_from(cell, here) == np.inf)
        ):
            heapq.heappush(
                open_set, (t + agent.penalty[cell], conflicts, next(tie), cell, t, True)
            )
        if t >= horizon:
            continue
        for di, dj in agent.moves:
            nxt = (cell[0] + di, cell[1] + dj)
            if (
                nxt not in agent.distance
                or (nxt, t + 1) in vertex
                or (cell, nxt, t) in edge
            ):
                continue
            there = agent.positions[nxt]
            if keep_out and (
                blocked_from(nxt, there) <= t + 1
                or blocked_from((cell, nxt), here, there) <= t + 0.5
            ):
                continue
            key = (nxt, t + 1)
            total = conflicts
            if others:
                check = (nxt, min(t + 1, last_move))
                if check not in conflict_counts:
                    conflict_counts[check] = _conflicts_at(
                        there, others, check[1], radius
                    )
                total += conflict_counts[check]
            if key in conflicts_at and conflicts_at[key] <= total:
                continue
            conflicts_at[key] = total
            parent[key] = (cell, t)
            heapq.heappush(
                open_set,
                (t + 1 + agent.distance[nxt], total, next(tie), nxt, t + 1, False),
            )
    return None


def _conflicts_at(
    xy: np.ndarray, others: list[np.ndarray], t: int, radius: float
) -> int:
    return sum(
        int(np.linalg.norm(p[min(t, len(p) - 1)] - xy) < 2 * radius) for p in others
    )


def _positions(
    agents: dict[str, _Agent], paths: dict[str, list[Cell]]
) -> list[np.ndarray]:
    return [np.array([agents[n].world(c) for c in p]) for n, p in paths.items()]


# ---- high level ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Conflict:
    kind: str  # "vertex" or "edge"
    t: int
    a: str
    b: str
    a_cells: tuple[Cell, Cell]  # (cell at t, cell at t + 1)
    b_cells: tuple[Cell, Cell]


def _pair_conflicts(
    agents: dict[str, _Agent], paths: dict[str, list[Cell]], radius: float
):
    """Every conflict, pair by pair, as (t, kind, a, b, a cells, b cells)."""
    length = max(len(p) for p in paths.values())
    padded = {n: p + [p[-1]] * (length + 1 - len(p)) for n, p in paths.items()}
    xy = {n: np.array([agents[n].world(c) for c in p]) for n, p in padded.items()}
    for a, b in itertools.combinations(sorted(paths), 2):
        both_home = np.array(
            [
                padded[a][t] == (0, 0) and padded[b][t] == (0, 0)
                for t in range(length + 1)
            ]
        )
        apart = np.linalg.norm(xy[a] - xy[b], axis=1)
        for t in np.flatnonzero((apart < 2 * radius) & ~both_home):
            yield (
                int(t),
                "vertex",
                a,
                b,
                (padded[a][t], padded[a][t]),
                (padded[b][t], padded[b][t]),
            )
        middle = np.linalg.norm(
            (xy[a][:-1] + xy[a][1:]) / 2 - (xy[b][:-1] + xy[b][1:]) / 2, axis=1
        )
        for t in np.flatnonzero(
            (middle < 2 * radius)
            & (apart[:-1] >= 2 * radius)
            & (apart[1:] >= 2 * radius)
        ):
            yield (
                int(t),
                "edge",
                a,
                b,
                (padded[a][t], padded[a][t + 1]),
                (padded[b][t], padded[b][t + 1]),
            )


def _first_conflict(
    agents: dict[str, _Agent], paths: dict[str, list[Cell]], radius: float
) -> _Conflict | None:
    found = min(
        _pair_conflicts(agents, paths, radius),
        default=None,
        key=lambda c: (c[0], c[1] == "edge", c[2], c[3]),
    )
    return (
        None
        if found is None
        else _Conflict(found[1], found[0], found[2], found[3], found[4], found[5])
    )


def _count_conflicts(
    agents: dict[str, _Agent], paths: dict[str, list[Cell]], radius: float
) -> int:
    return sum(1 for _ in _pair_conflicts(agents, paths, radius))


def _split(
    conflict: _Conflict, agents: dict[str, _Agent], paths: dict[str, list[Cell]]
) -> list[tuple[str, _Constraints]]:
    """The two children, as (agent, constraints added to it).

    Target conflict, when one agent (the stander) has already ended its path at t: either the stander doesn't end
    there by t (it must move on), or it does, stays for good, and the other agent keeps its disc clear of it from t
    on. Every solution satisfies one of the two, so the split keeps CBS complete, and the keep-out rules out every
    cell near the stander in one child instead of one cell per child. Otherwise: each agent loses its own cell
    (vertex) or move (edge) at t."""
    t, a, b = conflict.t, conflict.a, conflict.b
    ended = {n: len(paths[n]) - 1 <= t for n in (a, b)}
    if any(ended.values()):
        stander = min((n for n in (a, b) if ended[n]), key=lambda n: (len(paths[n]), n))
        mover = b if stander == a else a
        cell = paths[stander][-1]
        return [
            (stander, _Constraints(no_finish=frozenset({(cell, t)}))),
            (
                mover,
                _Constraints(
                    keep_out=frozenset({(tuple(agents[stander].world(cell)), t)})
                ),
            ),
        ]
    if conflict.kind == "vertex":
        return [
            (a, _Constraints(vertex=frozenset({(conflict.a_cells[0], t)}))),
            (b, _Constraints(vertex=frozenset({(conflict.b_cells[0], t)}))),
        ]
    return [
        (a, _Constraints(edge=frozenset({(*conflict.a_cells, t)}))),
        (b, _Constraints(edge=frozenset({(*conflict.b_cells, t)}))),
    ]
