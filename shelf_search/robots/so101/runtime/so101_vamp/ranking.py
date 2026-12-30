"""SO-101 geometric scores and path obstructions with stable tie breaking."""

import ctypes as ct
from functools import lru_cache
from math import hypot

import numpy as np

from .... import ranking
from ..dependency import BACK, FRONT, RADIUS, WALL
from ..land_rank import PAN_X
from . import _library


class _Scene(ct.Structure):
    _fields_ = [
        (k, ct.c_double) for k in ("front", "back", "wall", "radius", "pan", "nx", "ny")
    ]


@lru_cache(maxsize=1)
def _native():
    lib = _library()
    return ranking.bind(lib.so101_rank_v1, lib.so101_obstructions_v1, _Scene)


def evaluate(positions, blockers, pairs, paths, *, buffers=None):
    names = list(positions)
    pos = np.array(list(positions.values()), dtype=float)
    n = len(names)
    if (
        not n
        or names[0] != "cyl_red"
        or pos.shape != (n, 2)
        or not np.isfinite(pos).all()
    ):
        raise ValueError("expected finite SO-101 positions with target first")
    count = len(pairs)
    pairs = np.ascontiguousarray(pairs, dtype=float)
    if not count:
        pairs = np.empty((0, 2, 2))
    if pairs.shape != (count, 2, 2) or not np.isfinite(pairs).all():
        raise ValueError("expected finite SO-101 endpoint pairs")
    start = pairs[:, 0]
    front = np.empty_like(start)
    front[:, 0] = FRONT
    front[:, 1] = start[:, 1] * (FRONT - PAN_X) / (start[:, 0] - PAN_X)
    dx, dy = pos[0, 0] - PAN_X, pos[0, 1]
    norm = hypot(dx, dy)
    if not norm:
        raise ValueError("target lies on the pan axis")
    scene = _Scene(FRONT, BACK, WALL, RADIUS, PAN_X, -dy / norm, dx / norm)
    return ranking.evaluate(
        _native(), scene, names, pos, blockers, pairs, front, paths, buffers=buffers
    )


def order(positions, blockers, pairs, paths, *, buffers=None):
    return ranking.order(*evaluate(positions, blockers, pairs, paths, buffers=buffers))
