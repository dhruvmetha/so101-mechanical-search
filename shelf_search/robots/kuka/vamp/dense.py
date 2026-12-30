"""ABI and optional diagnostic counters for packed KUKA trajectory checks."""

import ctypes as ct
import os
import threading
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import numpy as np

from . import _library

_worker = threading.local()
_statistics = ContextVar("iiwa_dense_counts", default=None)


@contextmanager
def statistics():
    counts = {"paths": 0, "exact": 0, "certified": 0}
    token = _statistics.set(counts)
    try:
        yield counts
    finally:
        _statistics.reset(token)


@lru_cache(maxsize=1)
def _native():
    # The same library and pinned ABI as the RRT planner.
    lib = _library()
    fn = lib.iiwa_dense_v1
    buf = np.ctypeslib.ndpointer
    flags = ("C_CONTIGUOUS", "ALIGNED")
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        buf(np.float64, ndim=2, flags=flags),
        ct.c_int,
        buf(np.uint8, ndim=2, flags=flags),
        ct.c_int,
        ct.c_int,
        buf(np.float64, shape=(7,), flags=flags),
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_int,
        buf(np.int32, shape=(2,), flags=flags),
    ]
    fn.restype = ct.c_int
    if hasattr(lib, "iiwa_dense_v2"):
        lib.iiwa_dense_v2.argtypes = [ct.c_void_p, *fn.argtypes]
        lib.iiwa_dense_v2.restype = ct.c_int
        lib.iiwa_dense_create_v1.argtypes = []
        lib.iiwa_dense_create_v1.restype = ct.c_void_p
        lib.iiwa_dense_destroy_v1.argtypes = [ct.c_void_p]
        lib.iiwa_dense_destroy_v1.restype = None
    return lib


class _Workspace:
    def __init__(self, lib):
        self.handle = lib.iiwa_dense_create_v1()
        if not self.handle:
            raise MemoryError("Creating KUKA dense workspace")
        weakref.finalize(self, lib.iiwa_dense_destroy_v1, self.handle)
        self.lib = lib
        self.busy = False


def _check(*args):
    lib = _native()
    if os.environ.get("KUKA_DENSE_REUSE") == "0" or not hasattr(lib, "iiwa_dense_v2"):
        return lib.iiwa_dense_v1(*args)
    workspace = getattr(_worker, "workspace", None)
    if workspace is None or workspace.lib is not lib:
        workspace = _worker.workspace = _Workspace(lib)
    # A MuJoCo callback can re-enter validation on the same thread.
    if workspace.busy:
        return lib.iiwa_dense_v1(*args)
    workspace.busy = True
    try:
        return lib.iiwa_dense_v2(workspace.handle, *args)
    finally:
        workspace.busy = False


@lru_cache(maxsize=1)
def _packer():
    fn = getattr(_library(), "iiwa_pack_v1", None)
    if fn is not None:
        matrix = np.ctypeslib.ndpointer(
            np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED")
        )
        fn.argtypes = [matrix, ct.c_size_t, ct.c_bool, ct.c_double, matrix]
        fn.restype = ct.c_size_t
    return fn


def configurations(rows, aperture, *, buffers=None):
    """Match routes.dense, including exact duplicate suppression and 2 ms samples."""
    v = np.asarray(rows, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 8 or not len(v):
        raise ValueError("expected nonempty 8-column trajectory")
    if buffers is not None and (pack := _packer()) is not None:
        # Only Checks borrows this view, until the end of the current phase.
        q = buffers.array("dense", (5 * (len(v) - 1) + 1, 13))
        n = pack(
            np.ascontiguousarray(v),
            len(v),
            aperture is not None,
            0.0 if aperture is None else aperture,
            q,
        )
        return q[:n]
    moving = np.any(v[1:] != v[:-1], axis=1)
    a, b = v[:-1][moving], v[1:][moving]
    q = np.empty((5 * len(a) + 1, 13))
    q[0, :8] = v[0]
    q[1:, :8] = (
        a[:, None] + (b - a)[:, None] * np.arange(1, 6)[None, :, None] / 5
    ).reshape(-1, 8)
    if aperture is not None:
        q[:, 7] = np.minimum(q[:, 7], aperture)
    q[:, 8::2] = -q[:, 7, None]
    q[:, 9::2] = q[:, 7, None]
    return q


def validate(model, data, q, rules, payload, pads, min_z):
    if (
        q.shape[1] != 13
        or not 0 < len(q) < 2**31
        or rules.shape != (model.ngeom, model.ngeom)
    ):
        raise ValueError("incompatible trajectory or collision table")
    offset = np.zeros(7) if payload is None else np.concatenate(payload)
    if not np.isfinite(offset).all():
        raise ValueError("invalid attachment")
    audit = os.environ.get("KUKA_SIMD_AUDIT") == "1"
    counts = np.zeros(2, dtype=np.int32)
    end = _check(
        model._address,
        data._address,
        q,
        len(q),
        rules,
        model.geom("o0").id,
        model.body("palm").id,
        offset,
        payload is not None,
        pads,
        min_z,
        audit,
        counts,
    )
    if not 0 <= end <= len(q):
        raise RuntimeError(f"SIMD trajectory error {end}, checks {counts.tolist()}")
    stats = _statistics.get()
    if stats is not None:
        stats["paths"] += 1
        stats["exact"] += int(counts[0])
        stats["certified"] += int(counts[1])
    return end
