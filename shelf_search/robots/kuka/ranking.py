"""Adapt the Study 25/32 geometry cues to a parallel +X insertion."""

from collections.abc import Mapping
from math import hypot

import numpy as np

from . import bindings
from . import features as feedback23
from .features import _projection, ranks, segments
from .geometry import grasp_graph
from .vamp import kernel_enabled


class Ranking:
    def __init__(self, c):
        self.c = c
        self.x0, self.x1, _, self.wall = c.floor
        self.r = c.s.r
        self.ry = c.positions["o0"][1]
        self.half = max(abs(c.corridor.right_l_m), abs(c.corridor.left_l_m)) + self.r
        self.touch = self.r + c.tip / 2
        self.graph = bindings.bind_contact(
            _projection=_projection,
            _contacts=self.contacts,
            CONTACT=2 * self.r,
        ).contact_graph

    def contacts(self, pos, a, b):
        hits = []
        for name, xy in pos.items():
            t, d, length, _ = _projection(xy, a, b)
            if d <= self.touch:
                chord = (self.touch ** 2 - d * d) ** 0.5
                if t + chord >= 0 and t - chord <= length:
                    hits.append((max(0, t - chord), name))
        return sorted(hits)

    def score(self, pos, blockers, a, b):
        value = -0.5 * hypot(b[0] - a[0], b[1] - a[1])
        for name, xy in pos.items():
            d, t, length = segments(xy, a, b)
            entry = max(0, 1 - segments(xy, (self.x0, a[1]), a)[0] / self.touch)
            if name == "o0":
                value -= 2 * entry + 2 * max(0, 1 - d / (self.touch + 0.005))
                continue
            value -= 0.35 * entry
            contact = np.clip((self.touch - d) / self.r, 0, 1)
            if name not in blockers:
                value -= 0.25 * contact
                continue
            shift = (b[1] - a[1]) * np.clip((length - t + self.r) / length, 0, 1)
            old = abs(xy[1] - self.ry)
            new = abs(xy[1] + shift - self.ry)
            gain = min(1, (new - old) / max(self.r, self.half - old))
            value += contact * (
                0.4
                + gain
                + 0.5 * (new > self.half)
                - 0.8 * (abs(xy[1] + shift) > self.wall - self.r)
            )
        return value

    def predict(self, pos, a, b):
        edges, travel = self.graph(pos, a, b)
        _, _, _, (ux, uy) = _projection(a, a, b)
        moved = {
            n: (x + travel[n] * ux, y + travel[n] * uy)
            for n, (x, y) in pos.items()
            if n != "o0" and travel[n] > 0
        }
        risk = (
            int("o0" in edges["jaw"])
            + int(travel["o0"] > 0)
            + sum(
                x < self.x0 + self.r
                or x > self.x1 - self.r
                or abs(y) > self.wall - self.r
                for x, y in moved.values()
            )
        )
        return moved, risk

    def analytic(self, a, b):
        """Directional displacement predictor including collateral entry into corridor."""
        pos = self.c.positions
        _, _, length, (ux, uy) = _projection(a, a, b)
        value = -0.15 * length - 4 * max(
            0, 1 - segments(pos["o0"], a, b)[0] / self.touch
        )
        for n, (x, y) in pos.items():
            if n == "o0":
                continue
            d, t, _ = segments((x, y), a, b)
            contact = np.clip((self.touch - d) / (0.8 * self.r), 0, 1)
            before = abs(y - self.ry)
            if not contact:
                if n in self.c.blockers:
                    value -= 0.35 * max(0, 1 - before / self.half)
                continue
            if t < -self.r or t > length + self.r:
                contact *= 0.2
            across = abs((x - a[0]) * uy - (y - a[1]) * ux)
            travel = min(
                self.half,
                max(
                    0, length - max(0, t - max(0, self.touch ** 2 - across ** 2) ** 0.5)
                ),
            )
            px, py = x + travel * ux, y + travel * uy
            after = abs(py - self.ry)
            wall = max(0, abs(py) + self.r - self.wall, px + self.r - self.x1) / (
                0.8 * self.r
            )
            value -= 3 * contact * np.clip((self.x0 + self.r - px) / self.r, 0, 1)
            if n in self.c.blockers:
                gain = max(0, (1 if y >= self.ry else -1) * travel * uy) / self.half
                value += 0.15 + contact * (
                    0.55 + min(1.5, gain) + 0.65 * (after >= self.half) - 1.2 * wall
                )
            else:
                value -= contact * (
                    0.30
                    + 0.55 * wall
                    + 0.50
                    * max(0, 1 - after / self.half)
                    * max(0, before - after)
                    / self.half
                )
        return value

    def chain(self, a, b):
        pos = self.c.positions
        edges, travel = self.graph(pos, a, b)
        if not edges["jaw"]:
            return -99
        _, _, _, (ux, uy) = _projection(a, a, b)
        hazard = 0
        residual = []
        for n, (x, y) in pos.items():
            if n == "o0":
                continue
            px, py = x + ux * travel[n], y + uy * travel[n]
            hazard += (
                max(
                    0,
                    self.x0 + self.r - px,
                    px + self.r - self.x1,
                    abs(py) + self.r - self.wall,
                )
                / self.r
            )
            if n in self.c.blockers or travel[n] > 0:
                residual.append(
                    max(0, self.c.corridor.overlap_m((px, py), self.r)) / self.half
                )
        return (
            -sum(residual)
            - max(residual, default=0)
            - hazard
            - 5 * ("o0" in edges["jaw"])
            - 2 * (travel["o0"] > 0)
        )

    def access(self):
        pos = self.c.positions
        parents = {
            n: {g for _, g in self.contacts(pos, (self.x0, y), (x, y)) if pos[g][0] < x}
            for n, (x, y) in pos.items()
        }
        parents["o0"] = set(self.c.blockers)
        needed = set(self.c.blockers)
        for _ in pos:
            needed |= {k for n in needed for k in parents[n] if k != "o0"}

        def priority(a, b):
            hits = self.contacts(pos, a, b)
            if not hits or any(n == "o0" for _, n in hits):
                return (-2 if hits else -1,)
            at, n = hits[0]
            _, _, length, (_, uy) = _projection(a, a, b)
            y = pos[n][1] - self.ry
            return (
                n in needed,
                -len(parents[n]),
                n in self.c.blockers,
                sum(parents[k] == {n} for k in needed),
                abs(y + uy * (length - at)) - abs(y),
            )

        return priority

    def feedback(self, steps, mode):
        gen = bindings.bind_feedback(
            Mapping=Mapping,
            score=self.score,
            _paths=feedback23._paths,
            _rank_utility=feedback23._rank_utility,
            _diversity=feedback23._diversity,
            _failure_penalty=feedback23._failure_penalty,
        )
        return gen.order(
            self.c.positions,
            self.c.blockers,
            [(s.start_xy, s.end_xy) for s in steps],
            mode,
        )

    def order(self, mode, steps, paths):
        pairs = [(s.start_xy, s.end_xy) for s in steps]
        pos, blockers = self.c.positions, self.c.blockers
        if mode in ("aware", "geometry") and kernel_enabled("rank"):
            from .vamp.ranking import order

            return order(self, pairs, paths if mode == "aware" else [])
        if mode == "aware":
            # The pinned pure ranker uses cyl_red for the target key only.
            view = {"cyl_red" if k == "o0" else k: v for k, v in pos.items()}
            scene = {"positions": view, "blocker_names": blockers}
            return bindings.bind_rank(
                score=lambda _, bs, a, b: self.score(pos, bs, a, b),
                predict=lambda _, a, b: self.predict(pos, a, b),
            ).rank(scene, paths, dict(enumerate(pairs)))

        def geometry(a, b):
            return self.score(pos, blockers, a, b)

        ids = list(range(len(pairs)))
        if mode.startswith("sinks"):
            weights = ranks(*grasp_graph(self.c), start="o0")
            if mode == "sinks_geo":
                ids.sort(key=lambda i: geometry(*pairs[i]), reverse=True)

            def priority(a, b):
                hits = self.contacts(pos, a, b)
                return weights.get(hits[0][1], 0) if hits else 0

        elif mode == "access":
            priority = self.access()
        else:
            priority = {
                "predict": self.analytic,
                "geometry": geometry,
                "chain": self.chain,
            }[mode]
        return sorted(ids, key=lambda i: priority(*pairs[i]), reverse=True)
