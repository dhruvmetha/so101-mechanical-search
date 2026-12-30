"""PHIM (Vieira v1 IV-A, v3 §4). No simulator imports or validation access."""

import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Push:
    step: object
    radius: float | None
    direction: str
    dropped: str | None = None


def reward(before, after, *, literal=False):
    """(blockers, components) at the selected radius. v3 strict gate."""
    b = before[0] - after[0]
    if literal:
        b = -b
    return b + (max(0, after[1] - before[1]) if b > 0 else 0)


@dataclass(eq=False)
class Node:
    state: object
    path: tuple = ()
    parent: object = None
    number: int = 0
    visits: int = 0
    total: float = 0
    pending: int = 0
    actions: list | None = None
    reserved: set = field(default_factory=set)
    children: dict = field(default_factory=dict)
    dead: bool = False

    def lineage(self):
        v = self
        while v is not None:
            yield v
            v = v.parent

    def score(self, child):
        # WU counts affect exploration only. Pending children are invisible.
        return child.total / child.visits + math.sqrt(2) * math.sqrt(
            2 * math.log(self.visits + self.pending) / (child.visits + child.pending)
        )

    def reserve(self, proposals, rng):
        if self.dead:
            return
        if self.actions is None:
            self.actions = proposals(self.state)
        remaining = [
            i
            for i in range(len(self.actions))
            if i not in self.children and i not in self.reserved
        ]
        if remaining:
            i = rng.choice(remaining)
            self.reserved.add(i)
            for v in self.lineage():
                v.pending += 1
            return self, i
        live = [c for c in self.children.values() if not c.dead]
        while live:
            best = max(map(self.score, live))
            tied = [c for c in live if self.score(c) == best]
            c = rng.choice(tied) if len(tied) > 1 else tied[0]
            pair = c.reserve(proposals, rng)
            if pair:
                return pair
            live.remove(c)
        self.dead = not self.pending

    def release(self, i):
        self.reserved.remove(i)
        for v in self.lineage():
            v.pending -= 1

    def backup(self, value):
        for v in self.lineage():
            v.total += value
            v.visits += 1


def search(game, width=1):
    root = Node(game.root)
    rng = random.Random(game.seed)
    nodes = [root]
    game.report["tree"] = []
    plan = None
    while not plan and game.remaining():
        wave = []
        try:
            for _ in range(min(width, game.remaining())):
                pair = root.reserve(game.proposals, rng)
                if not pair:
                    break
                wave.append(pair)
            if not wave or not game.remaining():
                break
            jobs = [(v.state, v.actions[i], len(v.path) + 1, v.number) for v, i in wave]
            results = game.evaluate(jobs)
            for (parent, i), edge in zip(wave, results, strict=True):
                push = parent.actions[i]
                valid = edge.goal or edge.successor is not None
                path = parent.path + (edge.command,)
                child = Node(
                    edge.successor,
                    path,
                    parent,
                    len(nodes),
                    dead=not valid or edge.goal or len(path) >= game.depth,
                )
                value = 0
                if valid:
                    before = game.counts(parent.state, push.radius)
                    after = game.counts(edge.successor, push.radius, edge)
                    value = reward(before, after)
                    edge.info.update(before=before, after=after)
                child.backup(value)
                parent.children[i] = child
                nodes.append(child)
                edge.info.update(reward=value, index=i)
                if edge.goal and plan is None:
                    plan = path
        finally:
            for v, i in wave:
                v.release(i)
    game.report["tree"] = [(v.visits, v.total) for v in nodes]
    return plan
