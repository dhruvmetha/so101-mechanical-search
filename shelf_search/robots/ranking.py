"""Shared batch geometry, native ranking buffers and Aware priorities."""

import ctypes as ct
from math import hypot

import numpy as np

from .workspace import Buffers


def bind(rank, obstacles, scene_type):
    """Bind the common array layout around each robot's own scene parameters."""
    flags = ("C_CONTIGUOUS", "ALIGNED")
    doubles = np.ctypeslib.ndpointer(np.float64, flags=flags)
    mask = np.ctypeslib.ndpointer(np.uint8, ndim=1, flags=flags)
    ints = np.ctypeslib.ndpointer(np.int32, ndim=1, flags=flags)
    size = ct.c_size_t
    indices = np.ctypeslib.ndpointer(np.uintp, ndim=1, flags=flags)
    rank.argtypes = [
        ct.POINTER(scene_type),
        size,
        doubles,
        mask,
        size,
        doubles,
        doubles,
        doubles,
        ct.c_bool,
        doubles,
        ints,
        doubles,
        doubles,
        indices,
    ]
    rank.restype = None
    obstacles.argtypes = [size, size, doubles, size, doubles, mask, ints]
    obstacles.restype = None
    return rank, obstacles


def _length(x, y):
    # Neither C++ nor NumPy hypot always rounds like CPython's compensated sum.
    result = map(hypot, x.ravel().tolist(), y.ravel().tolist())
    return np.fromiter(result, dtype=float, count=x.size).reshape(x.shape)


def _segments(pos, start, end):
    dx, dy = (end - start).T[:, :, None]
    x, y = (pos[:, None] - start).T
    length = _length(dx, dy)
    divisor = np.maximum(length, 1e-10)
    along = (x * dx + y * dy) / divisor
    u = np.clip(along / divisor, 0.0, 1.0)
    return length, _length(x - u * dx, y - u * dy), along


def evaluate(
    functions, scene, names, pos, blockers, pairs, front, paths, *, buffers=None
):
    """Measure approach and stroke segments, then count obstructions per path."""
    rank, obstacles = functions
    work = Buffers() if buffers is None else buffers
    n = len(names)
    start, end = pairs[:, 0], pairs[:, 1]
    length, distance, along = _segments(pos, start, end)
    _, entry, _ = _segments(pos, front, start)
    distances = work.array("distances", (*distance.shape, 3))
    distances[..., 0], distances[..., 1], distances[..., 2] = distance, along, entry
    if not np.isfinite(distances).all() or not np.isfinite(length).all():
        raise ValueError("nonfinite segment geometry")
    blockers = np.array([name in blockers for name in names], dtype=np.uint8)
    count = len(pairs)
    base = work.array("base", count)
    risks = work.array("risks", count, np.int32, clear=True)
    moves = work.array("moves", (count, n, 3), clear=True)
    rank(
        scene,
        n,
        pos,
        blockers,
        count,
        pairs,
        length,
        distances,
        bool(paths),
        base,
        risks,
        moves,
        work.array("along", n),
        work.array("indices", n, np.uintp),
    )

    counts = work.array("counts", (len(paths), count), np.int32)
    for path, row in zip(paths, counts):
        footprint = np.ascontiguousarray(path["footprint"], dtype=float)
        if (
            footprint.ndim != 2
            or footprint.shape[1] != 3
            or not np.isfinite(footprint).all()
        ):
            raise ValueError("Invalid swept footprint")
        blocked = np.array([name in path["blockers"] for name in names], dtype=np.uint8)
        obstacles(count, n, moves, len(footprint), footprint, blocked, row)
    return base, risks, moves, counts


def order(base, risks, moves, counts):
    """Preserve proposal order for equal priorities."""
    if not len(counts):
        return np.argsort(-base, kind="stable").tolist()
    keys = (-base, counts.sum(0), -(counts == 0).sum(0), counts.min(0), risks)
    return np.lexsort(keys).tolist()
