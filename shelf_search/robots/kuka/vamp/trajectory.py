"""Generate several 100 Hz command phases in a single batch."""

import ctypes as ct
import threading
from functools import lru_cache
from math import hypot, pi

import numpy as np

from ...workspace import Buffers, scratch
from ..model import OFFSET, Refusal, rot
from . import _library

_worker = threading.local()
_LIMITS = np.deg2rad([170, 120, 170, 120, 170, 120, 175]) - 0.002
_HORIZONTAL = rot(1, pi / 2)


@lru_cache(maxsize=1)
def _native():
    lib = _library()
    flags = ("C_CONTIGUOUS", "ALIGNED")
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags=flags)
    sizes = np.ctypeslib.ndpointer(dtype=np.uintp, flags=flags)
    interpolate = lib.iiwa_trajectory_v1
    interpolate.argtypes = [
        ct.c_size_t,
        sizes,
        doubles,
        ct.c_bool,
        ct.c_double,
        doubles,
    ]
    interpolate.restype = None
    arm = lib.iiwa_arm_v1
    arm.argtypes = [ct.c_size_t, doubles, doubles, doubles, doubles]
    arm.restype = ct.c_size_t
    wrist = lib.iiwa_wrist_v1
    wrist.argtypes = [ct.c_size_t, doubles, doubles, doubles]
    wrist.restype = ct.c_bool
    return interpolate, arm, wrist


def segments(specs, linear=False):
    """Each spec is (phase, start pose, end pose, seconds), in execution order."""
    interpolate, arm, wrist = _native()
    counts = [int(np.ceil(seconds / 0.01)) + 1 for _, _, _, seconds in specs]
    if any(n < 0 for n in counts):
        raise ValueError("negative trajectory sample count")
    pairs = np.array([(a, b) for _, a, b, _ in specs], dtype=np.float64)
    if pairs.shape != (len(specs), 2, 5):
        raise ValueError("expected pairs of five-element poses")
    size = sum(counts)
    # Pure interpolation has no live scene. Each thread retains one set of
    # temporaries. Only the output commands survive this call.
    work = scratch(_worker, "trajectory", None, Buffers)
    poses = work.array("poses", (size, 5))
    interpolate(
        len(specs), np.array(counts, dtype=np.uintp), pairs, linear, OFFSET, poses
    )

    # CPython's compensated hypot and NumPy's matrix products can each differ
    # by an ulp from scalar C++ math. Keep those operations on the same backend.
    radii = np.fromiter(
        map(hypot, poses[:, 0].tolist(), poses[:, 1].tolist()), float, count=size
    )
    factors = work.array("factors", (3, size, 3, 3))
    rows = np.empty((size, 8))
    end = arm(size, poses, radii, factors, rows)
    pitch, yaw, roll = factors[:, :end]
    rotation = work.array("rotation", (size, 3, 3))[:end]
    np.matmul(pitch, yaw, out=rotation)
    np.matmul(rotation, _HORIZONTAL, out=pitch)
    np.matmul(pitch, roll, out=rotation)
    if not wrist(end, rotation, _LIMITS, rows):
        raise Refusal("joint_limit")
    if end < size:
        raise Refusal("reach")

    result = []
    start = 0
    for (phase, *_), count in zip(specs, counts):
        result.append((phase, rows[start : start + count] if count else np.empty(0)))
        start += count
    return result
