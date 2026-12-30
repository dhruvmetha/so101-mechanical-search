"""Generate endpoint proposals. Only Branch.attempt may validate a transition."""

from collections.abc import Callable
from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np

from ..actions import Action, DrawExhausted
from ..proposals.registry import FIXED


@dataclass(frozen=True)
class SweepScreen:
    """Node-local geometry for straight sweeps in metres.

    The adapter supplies the sampling box, hand offset calculation and endpoint
    reachability. A pass here is never a motion plan or a collision certificate.
    """

    positions: dict
    blockers: object
    length: tuple[float, float]
    sideways: float
    extra_back: float
    uniform: Callable
    offsets: Callable
    accepts: Callable
    metrics: dict

    def bank(self, cfg, pool):
        if len(pool) not in (64, 192):
            raise ValueError("expected a 64 or 192 action bank")
        streams = []
        for index in range(len(pool)):
            family, i = (
                (index % 3, index // 3) if len(pool) == 64 else divmod(index, 64)
            )
            rng = np.random.default_rng([cfg.seed, cfg.slot, family, i])
            streams.append((FIXED[family], rng))
        return self._fill(pool, streams)

    def sample(self, label, rng):
        return self._fill([None], [(label, rng)])[0]

    def _fill(self, pool, streams):
        names = tuple(self.positions)
        pending = list(range(len(streams)))
        retries = [0] * len(streams)
        for _ in range(500):
            conditioned, targets, draws = [], [], []
            for i in pending:
                label, rng = streams[i]
                if label == "uniform":
                    pool[i] = self.uniform(rng)
                    continue
                choices = (
                    self.blockers if label == "blocker" and self.blockers else names
                )
                name = choices[int(rng.integers(len(choices)))]
                angle = radians(float(rng.uniform(-180.0, 180.0)))
                conditioned.append(i)
                targets.append(name)
                draws.append(
                    (
                        *self.positions[name],
                        cos(angle),
                        sin(angle),
                        rng.uniform(*self.length),
                        rng.uniform(-self.sideways, self.sideways),
                        rng.uniform(0, self.extra_back),
                    )
                )
            if draws:
                rows = self.offsets(targets, draws)
                for i, name, row in zip(conditioned, targets, rows, strict=True):
                    back, x, y, u, v = row
                    fallback = streams[i][0] == "blocker" and not self.blockers
                    pool[i] = Action(name, (x, y), (u, v), fallback) if back else None
            pending = [
                i for i in pending if pool[i] is None or not self.accepts(*pool[i].pair)
            ]
            if not pending:
                break
            for i in pending:
                retries[i] += 1
        # Preserve the serial draw budget and first exhausted slot.
        count = sum(retries[: pending[0] + 1] if pending else retries)
        if count:
            self.metrics["redraws"] = self.metrics.get("redraws", 0) + count
        if pending:
            raise DrawExhausted("sweep endpoint draw exhausted")
        return pool
