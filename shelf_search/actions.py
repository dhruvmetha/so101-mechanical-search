"""The commanded stroke and the outcome of a single attempted transition."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    cylinder: str
    start_xy: tuple
    end_xy: tuple
    fallback: bool = False

    @property
    def pair(self):
        return self.start_xy, self.end_xy


@dataclass
class Edge:
    cost: int
    stage: str
    command: object = None
    successor: object = None
    rank: float = 0.0
    goal: bool = False
    info: object = None


class DrawExhausted(RuntimeError):
    """Sampler could not fill its bank within the draw bound."""


@dataclass(frozen=True)
class DirectPlan:
    """A terminal retrieval with no sweep prefix. None still means abstention."""

    pick: object
    pull: object


def stroke_count(plan):
    return 0 if plan is None or isinstance(plan, DirectPlan) else len(plan)
