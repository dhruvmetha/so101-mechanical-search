"""Batch independent indexed draws without changing any NumPy RNG stream."""

import ctypes as ct
from functools import lru_cache
from math import cos, sin

import numpy as np

from ...sampling import SweepScreen
from ..model import FRONT, Refusal
from . import _library


@lru_cache(maxsize=1)
def _native():
    fn = _library().iiwa_sample_v1
    flags = ("C_CONTIGUOUS", "ALIGNED")
    ids = np.ctypeslib.ndpointer(np.int32, ndim=1, flags=flags)
    matrix = np.ctypeslib.ndpointer(np.float64, ndim=2, flags=flags)
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ids,
        ct.c_int,
        ct.c_double,
        ct.c_size_t,
        ids,
        matrix,
        matrix,
    ]
    fn.restype = ct.c_bool
    return fn


class Sampler:
    def __init__(self, c):
        self.c = c
        self.hand = np.array(c.hand, dtype=np.int32)
        self.ids = {name: c.m.geom(name).id for name in c.positions}

    def sweeps(self, names, draws):
        rows = np.ascontiguousarray(draws, dtype=np.float64)
        if rows.shape != (len(names), 7) or not np.isfinite(rows).all():
            raise ValueError("expected one seven-element draw per cylinder")
        objects = np.array([self.ids[n] for n in names], dtype=np.int32)
        out = np.empty((len(names), 5))
        if not _native()(
            self.c.m._address,
            self.c.d._address,
            self.hand,
            len(self.hand),
            FRONT,
            len(names),
            objects,
            rows,
            out,
        ):
            raise ValueError("invalid hand or cylinder geometry")
        return out

    def distance(self, name, heading):
        draw = (0, 0, cos(heading), sin(heading), 0, 0, 0)
        back = self.sweeps([name], [draw])[0, 0]
        if not back:
            raise Refusal("start_distance")
        return float(back)

    def bank(self, cfg, size):
        c = self.c
        radius = c.s.r
        limit = min(0.8 * c.s.depth, c.s.width / 2)
        storage = getattr(c, "storage", None)
        pool = storage.bank(size) if storage is not None else [None] * size
        screen = SweepScreen(
            c.positions,
            c.blockers,
            (radius, limit),
            radius / 2,
            radius / 2,
            c.uniform,
            self._offsets,
            c.accepts,
            vars(c.metrics),
        )
        return screen.bank(cfg, pool)

    def _offsets(self, targets, draws):
        return self.sweeps(targets, draws).tolist()
