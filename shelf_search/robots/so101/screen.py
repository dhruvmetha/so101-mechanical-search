"""Connect SO-101 geometry to the shared endpoint proposal stage."""

from math import atan2

from ...actions import Action
from ..sampling import SweepScreen
from . import lazy
from .runtime import land_samples
from .runtime.skills import sweep
from .runtime.so101sim.primitives import Unreachable


def screen(node):
    env = node.env
    box = land_samples.bounds(env)

    def uniform(rng):
        a, b = land_samples._uniform_points(box, rng)
        return Action("", tuple(a), tuple(b))

    def offsets(targets, draws):
        for name, (x, y, ux, uy, length, sideways, extra) in zip(
            targets, draws, strict=True
        ):
            try:
                back = lazy.distance(
                    env, (x, y), atan2(uy, ux), sweep.SWEEP_HEIGHTS_M[0], name
                )
            except Unreachable:
                yield (0.0,) * 5
                continue
            a = x - (back + extra) * ux - sideways * uy
            b = y - (back + extra) * uy + sideways * ux
            yield back, a, b, a + length * ux, b + length * uy

    return SweepScreen(
        node.positions,
        node.blockers,
        land_samples.LENGTH_RANGE_M,
        land_samples.START_SIDEWAYS_M,
        land_samples.START_BACK_M,
        uniform,
        offsets,
        lambda a, b: lazy.accepts(env, a, b),
        node.metrics,
    )
