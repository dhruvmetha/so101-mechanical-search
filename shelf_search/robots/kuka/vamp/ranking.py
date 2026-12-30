"""Batch geometric scores and path obstructions with the pinned ordering."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from ... import ranking
from ..features import _paths
from . import _library


class _Scene(ct.Structure):
    _fields_ = [
        (k, ct.c_double) for k in ("front", "back", "wall", "radius", "half", "touch")
    ]


@lru_cache(maxsize=1)
def _native():
    lib = _library()
    return ranking.bind(lib.iiwa_rank_v1, lib.iiwa_obstructions_v1, _Scene)


def evaluate(r, pairs, paths, *, buffers=None):
    scene = _Scene(r.x0, r.x1, r.wall, r.r, r.half, r.touch)
    names = list(r.c.positions)
    pos = np.array(list(r.c.positions.values()), dtype=float)
    n = len(names)
    if not n or names[0] != "o0" or pos.shape != (n, 2) or not np.isfinite(pos).all():
        raise ValueError("expected KUKA XY positions with target first")
    pairs = np.ascontiguousarray(_paths(pairs))
    start = pairs[:, 0]
    front = start.copy()
    front[:, 0] = r.x0
    return ranking.evaluate(
        _native(), scene, names, pos, r.c.blockers, pairs, front, paths, buffers=buffers
    )


def order(r, pairs, paths):
    storage = getattr(r.c, "storage", None)
    buffers = storage.ranking if storage is not None else None
    return ranking.order(*evaluate(r, pairs, paths, buffers=buffers))
