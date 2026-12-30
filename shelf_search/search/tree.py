"""Traversal operates only on edge observations from a node-local generator."""

from ..robots.workspace import SlotPool
from ..actions import DrawExhausted, stroke_count
from ..envs.shelf import direct_plan
from dataclasses import dataclass, field
from math import log, sqrt
import random
import numpy as np
from time import perf_counter
from ..proposals.registry import policy, ADAPTIVE


class Stream:
    """Binding to Shelf. Keep all feedback and RNG cursors local to one history."""

    def __init__(self, shelf, state, cfg, left, generate=policy):
        self.shelf, self.state, self.cfg = shelf, state, cfg
        self.py = random.Random(cfg.seed).getstate()
        self.np = np.random.RandomState(cfg.seed).get_state()
        self.activate()
        self.branch = shelf.node(state)
        self.metrics = self.branch.metrics
        self.it = generate(self.branch.proposals(), cfg, left)
        self.feedback = None
        self.generation_s = 0.0
        self.save()

    def activate(self):
        self.shelf.restore(self.state)
        random.setstate(self.py)
        np.random.set_state(self.np)

    def save(self):
        self.py = random.getstate()
        self.np = np.random.get_state()

    def next(self):
        start = perf_counter()
        self.activate()
        try:
            source, step, more = self.it.send(self.feedback)
        except DrawExhausted as exc:
            self.metrics["exhausted_bank"] = str(exc)
            return None
        except StopIteration:
            return None
        finally:
            self.generation_s += perf_counter() - start
        self.save()
        self.activate()
        e = self.branch.attempt(step, measure=self.cfg.policy in ADAPTIVE)
        self.save()
        self.feedback = dict(
            e.info,
            source=source,
            start=tuple(step.start_xy),
            end=tuple(step.end_xy),
            target=step.cylinder,
            stage=e.stage,
            successor=e.successor is not None,
            cost=e.cost,
        )
        e.info = self.feedback.copy()
        return e, more


@dataclass(eq=False)
class Vertex:
    state: object
    number: int = 0
    parent: object = None
    path: tuple = ()
    rank: float = 0.0
    visits: int = 0
    total: float = 0.0
    spent: int = 0
    proposals: int = 0
    closed: bool = False
    children: list = field(default_factory=list)
    stream: object = None

    def backup(self, value):
        v = self
        while v is not None:
            v.visits += 1
            v.total += value
            v = v.parent

    def available(self):
        return not self.closed or any(c.available() for c in self.children)

    def score(self, c):
        return c.total / c.visits + sqrt(2 * log(self.visits) / c.visits)


class Search:
    def __init__(self, root, cfg, controlled, streams):
        self.cfg, self.controlled, self.streams = cfg, controlled, streams
        self.batch = cfg.policy.endswith("_batch")
        self._arena = SlotPool(lambda: Vertex(None))
        self._arena.reserve(min(cfg.budget, 4096) + 1 if cfg.depth > 1 else 1)
        first = self._arena.acquire()
        first.state = root
        self.vertices = [first]
        self.calls = 0
        self.rows, self.choices = [], []
        self.plan = None
        self.prep = 0.0

    def left(self):
        return self.cfg.budget - self.calls

    def live(self):
        return self.left() > 0 and self.plan is None

    def expand(self, v):
        """One proposal or one complete generation. Children committed in order."""
        d = len(v.path) + 1
        kids = []
        t = perf_counter()
        if v.stream is None:
            v.stream = self.streams(v.state, self.left)
        self.prep += perf_counter() - t
        for j in range(8 if self.batch else 1):
            assert self.left() > 0
            pair = v.stream.next()
            if pair is None:
                if j and "exhausted_bank" not in v.stream.metrics:
                    raise RuntimeError("incomplete batch")
                v.closed = True
                break
            e, more = pair
            assert more == (self.batch and j < 7)
            valid = e.successor is not None
            assert e.cost in (0, 1) and not (valid and e.goal)
            if valid or e.goal:
                assert e.command is not None and e.cost
            self.calls += e.cost
            v.spent += e.cost
            v.proposals += 1
            info = e.info
            info.update(rank=float(e.rank) if valid else None, goal=e.goal)
            self.rows.append([d, v.number, e.cost, e.stage, info])
            if e.goal and self.plan is None:
                self.plan = v.path + (e.command,)
            reward = 1.0 if e.goal else (0.5 / (1 + e.rank / 0.02) if valid else 0.0)
            if valid and d < self.cfg.depth:
                child = self._arena.acquire()
                child.state, child.number, child.parent = e.successor, len(self.vertices), v
                child.path, child.rank = v.path + (e.command,), e.rank
                self.vertices.append(child)
                v.children.append(child)
                kids.append(child)
                info["child"] = child.number
                child.backup(reward)
            else:
                v.backup(reward)
        if self.controlled and d < self.cfg.depth and (self.batch or v.spent >= 4):
            v.closed = True
        return kids

    def dfs(self, v):
        while self.live() and not v.closed:
            for child in self.expand(v):
                if not self.live():
                    return
                self.dfs(child)

    def breadth(self, root, beam):
        frontier = [root]
        while frontier and self.live():
            children = []
            for v in frontier:
                while self.live() and not v.closed:
                    children.extend(self.expand(v))
            frontier = (
                sorted(children, key=lambda c: c.rank)[: self.cfg.width]
                if beam
                else children
            )

    def uct(self, root):
        while self.live() and root.available():
            v = root
            while v.closed:
                live = [c for c in v.children if c.available()]
                chosen = max(live, key=v.score)
                if len(live) > 1:
                    self.choices.append(
                        (
                            len(self.rows),
                            v.number,
                            chosen.number,
                            [(c.number, c.visits, c.total, v.score(c)) for c in live],
                        )
                    )
                v = chosen
            self.expand(v)

    def run(self):
        root = self.vertices[0]
        s = self.cfg.traversal
        if s == "dfs":
            self.dfs(root)
        elif s == "uct":
            self.uct(root)
        elif s in ("bfs", "beam"):
            self.breadth(root, s == "beam")
        else:
            raise ValueError(s)
        nodes = [
            dict(
                id=v.number,
                parent=v.parent.number if v.parent else None,
                d=len(v.path),
                spent=v.spent,
                n=v.proposals,
                closed=v.closed,
                visits=v.visits,
                value=v.total,
                children=len(v.children),
                metrics=v.stream.metrics if v.stream else None,
            )
            for v in self.vertices
        ]
        return (
            dict(
                calls=self.calls,
                stream_setup_s=self.prep,
                proposal_s=sum(
                    v.stream.generation_s for v in self.vertices if v.stream
                ),
                attempts=self.rows,
                nodes=nodes,
                choices=self.choices,
                depth=stroke_count(self.plan),
            ),
            self.plan,
        )


def solve(p, cfg, controlled, generate=policy):
    p.reset()
    if hasattr(p, "reserve_search"):
        p.reserve_search(cfg.budget)
    q = Search(
        p.root, cfg, controlled, lambda s, left: Stream(p, s, cfg, left, generate)
    )
    try:
        details = {}
        q.plan = direct_plan(p, details)
        report, plan = q.run()
        return {**report, **details}, plan
    finally:
        p.restore(p.root)
