"""One known-state shelf environment per worker. No implicit robot defaults."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..actions import Action, Edge
from ..proposals.registry import FIXED, Config, draw
from . import fixtures

FIXTURES = fixtures.DEFAULT_FIXTURES


@dataclass(frozen=True)
class Snapshot:
    """Opaque branch handle. Only the environment owns mutable simulator arrays."""

    _epoch: object
    index: int


@dataclass(frozen=True)
class Transition:
    cost: int
    stage: str
    state: Snapshot | None
    goal: bool
    reason: str | None


@dataclass(frozen=True)
class Proposals:
    """Interface passed to the method. No replay, uncharged rollout or future state."""

    positions: dict
    blockers: tuple
    floor: tuple
    metrics: dict
    generate: Callable
    sample: Callable
    wall: Callable
    order: Callable
    feedback: Callable
    dependencies: Callable
    historical: Callable
    sample_bank: Callable | None = None


@dataclass(frozen=True)
class Geometry:
    """Planner-specific shelf geometry bound to one live branch."""

    env: object
    corridor: object
    box: object
    solver: object
    paths: object


class BackendNode(Protocol):
    def geometry(self): ...

    positions: dict
    blockers: object
    floor: tuple
    metrics: dict
    generate: Callable
    sample: Callable
    wall: Callable
    order: Callable
    feedback: Callable
    dependencies: Callable
    historical: Callable

    def attempt(self, step: Action, measure: bool): ...


class Backend(Protocol):
    """Robot-specific geometry, dynamics and physical execution."""

    root: object
    meta: dict

    def fingerprint(self, state) -> str: ...
    def restore(self, state) -> None: ...
    def node(self, state) -> BackendNode: ...
    def replay(self, plan, path: Path) -> dict: ...


class Branch:
    def __init__(self, task, state):
        self.task = task
        self.state = state
        raw, terminal = task._read(state)
        if terminal:
            raise ValueError("terminal state")
        self.node = task.backend.node(raw)
        self.metrics = self.node.metrics

    def geometry(self):
        self.task._read(self.state)
        return self.node.geometry()

    def proposals(self):
        n = self.node
        return Proposals(
            dict(n.positions),
            tuple(n.blockers),
            n.floor,
            n.metrics,
            n.generate,
            n.sample,
            n.wall,
            n.order,
            n.feedback,
            n.dependencies,
            n.historical,
            getattr(n, "sample_bank", None),
        )

    def attempt(self, step, measure=False):
        self.task._read(self.state)
        xy = np.asarray([step.start_xy, step.end_xy], dtype=float)
        if xy.shape != (2, 2) or not np.isfinite(xy).all():
            raise ValueError("expected two finite XY endpoints")

        x0, x1, y0, y1 = self.node.floor
        if np.any(xy < [x0, y0]) or np.any(xy > [x1, y1]) or np.array_equal(*xy):
            return Edge(0, "entry", info={"reason": "outside_action_space", "steps": 0})
        edge = self.node.attempt(step, measure)
        if edge.cost not in (0, 1) or bool(edge.cost) != bool(
            edge.info.get("steps", 0)
        ):
            raise RuntimeError("stroke charge disagrees with integration steps")
        if edge.goal and (
            edge.command is None or not edge.cost or edge.successor is not None
        ):
            raise RuntimeError("invalid goal")
        if edge.successor is not None:
            if edge.command is None or not edge.cost:
                raise RuntimeError("uncertified successor")
            edge.successor = self.task._save(edge.successor)
        return edge


class Shelf:
    def __init__(self, backend: Backend, fixture, seed):
        self.backend = backend
        self.meta = dict(backend.meta, fixture=fixture)
        self.reset(seed)

    def reset(self, seed=None):
        if seed is not None:
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("invalid seed")
            self.seed = seed
        storage = getattr(self.backend, "storage", None)
        if storage is not None:
            storage.reset()
        self._epoch = object()
        self._states = []
        self.root = self._save(self.backend.root)
        self._current = self.root
        self._replayed = False
        return self.root

    def reserve_search(self, budget):
        """Reserve only at the beginning of a fresh epoch."""
        if len(self._states) != 1 or self._current != self.root:
            raise RuntimeError("Cannot recycle live snapshots")
        storage = getattr(self.backend, "storage", None)
        if storage is not None:
            storage.begin(budget)

    def _save(self, raw, terminal=False):
        self._states.append((raw, terminal))
        return Snapshot(self._epoch, len(self._states) - 1)

    def _read(self, state):
        if state._epoch is not self._epoch or not 0 <= state.index < len(self._states):
            raise ValueError("foreign or expired snapshot")
        return self._states[state.index]

    def fingerprint(self, state):
        raw, _ = self._read(state)
        return self.backend.fingerprint(raw)

    def snapshot(self):
        return self._current

    def restore(self, state):
        raw, terminal = self._read(state)
        if not terminal:
            self.backend.restore(raw)
        self._current = state

    def node(self, state):
        return Branch(self, state)

    def sample(self, family, index):

        if family not in FIXED or index < 0:
            raise ValueError("invalid sampler or index")
        view = self.node(self._current).proposals()
        step = draw(view, Config(family, self.meta["slot"], self.seed), family, index)
        return Action(step.cylinder, tuple(step.start_xy), tuple(step.end_xy))

    def transition(self, action: Action):
        edge = self.node(self._current).attempt(action)
        state = self._save(None, True) if edge.goal else edge.successor
        if state is not None:
            self.restore(state)
        return Transition(
            edge.cost, edge.stage, state, edge.goal, edge.info.get("reason")
        )

    def replay(self, plan, path):
        if self._replayed:
            raise RuntimeError("one terminal validation per search")
        self._replayed = True
        if Path(path).exists():
            raise FileExistsError(path)
        result = self.backend.replay(plan, path)
        if result["ok"] and (
            result["flags"] or not all(result.get("stroke_hits", [True]))
        ):
            raise RuntimeError("inconsistent physical outcome")
        return result

    def close(self):
        self._states.clear()
        if hasattr(self.backend, "close"):
            self.backend.close()


def make_env(
    *,
    task="shelf",
    robot,
    slot,
    fixture=None,
    seed=2311,
    posture=None,
    retrieval=None,
    min_clearance_m=None,
    sweep_planning="legacy",
):
    """Use the registered frozen panel. Robot-specific posture only applies to KUKA."""
    if sweep_planning not in ("legacy", "lazy"):
        raise ValueError("expected legacy or lazy sweep planning")
    if task != "shelf":
        raise ValueError("unsupported task")
    fixture = fixtures.resolve_fixture(robot, fixture)
    if type(slot) is not int or not 0 <= slot < 3200:
        raise ValueError("expected frozen scene slot in 0..3199")
    if retrieval is None and min_clearance_m is not None:
        raise ValueError("min_clearance_m requires an explicit retrieval policy")
    if robot != "so101" and retrieval is not None:
        raise ValueError("retrieval policy is SO-101 only")
    if robot == "so101":
        if posture is not None:
            raise ValueError("SO-101 posture is pinned")
        from ..robots.so101.adapter import SO101

        backend = SO101(
            slot, retrieval=retrieval, min_clearance_m=min_clearance_m,
            lazy=sweep_planning == "lazy",
            parked=fixture == "fresh33_parked",
        )
    else:
        from ..robots.kuka.adapter import Kuka, Posture

        backend = Kuka(slot, Posture(**(posture or {})), fixture=fixture)
    # KUKA already screens endpoints and defers full paths to attempt().
    if sweep_planning == "lazy":
        backend.meta["sweep_planning"] = sweep_planning
    return Shelf(backend, fixture, seed)


def direct_plan(problem, report):
    """Optional root gate, before creating a proposal stream or native tree."""
    from ..actions import DirectPlan

    if "retrieval" not in problem.meta:
        return None
    problem.restore(problem.root)
    commands, report["root_retrieval"] = problem.backend.direct()
    return None if commands is None else DirectPlan(*commands)
