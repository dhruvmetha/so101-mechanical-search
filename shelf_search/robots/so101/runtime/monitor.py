"""Replay ambiguous early failures only, using the frozen study 23 runtime."""

import math

from shelf_search.robots.so101.runtime.common import measures

from shelf_search.robots.so101.runtime import scoring


class Trace(scoring.Monitor):
    def reset(self):
        super().reset()
        self.events = {}
        self.last_phase = None

    def _sweep_sample(self, geom, kinds, mask, phase):
        super()._sweep_sample(geom, kinds, mask, phase)
        self.last_phase = phase
        for name, flag in (
            ("red", mask & scoring.RED),
            ("shelf", mask & scoring.SHELF),
            ("topple", self.tilt > scoring.TOPPLE_DEG),
            ("jam", measures.is_wall_jam(self.jam, None)),
            ("glitch", measures.is_blowup(self.peak, math.sqrt(self.velocity2))),
        ):
            if flag:
                self.events.setdefault(name, phase)
