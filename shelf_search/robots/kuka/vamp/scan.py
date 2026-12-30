"""Path-local blocker accumulation for the ranking pass only."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from ...workspace import Buffers
from ..model import Refusal
from . import _library


@lru_cache(maxsize=1)
def _native():
    fn = _library().iiwa_scan_v1
    buf = np.ctypeslib.ndpointer
    flags = ("C_CONTIGUOUS", "ALIGNED")
    floats = buf(np.float64, flags=flags)
    mask = buf(np.uint8, ndim=1, flags=flags)
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        floats,
        ct.c_int,
        floats,
        ct.c_int,
        floats,
        ct.c_int,
        buf(np.int32, ndim=1, flags=flags),
        ct.c_int,
        mask,
        mask,
        ct.c_int,
        floats,
        floats,
    ]
    fn.restype = ct.c_int
    return fn


class ScanBuffers(Buffers):
    """Scratch owned by one Checks instance. No borrowed views escape _scan."""

    def prepare(self, rows, frames, width):
        return (
            self.array("commands", (rows, 13)),
            self.array("positions", (frames, width, 3)),
            self.array("rotations", (frames, width, 9)),
        )


class Blockers:
    """Keep only the union of contacts seen so far in a single nominal grasp."""

    def __init__(self, probe, arm, gray, payload, *, buffers=None):
        self.probe = probe
        self.arm = np.ascontiguousarray(arm, dtype=np.int32)
        self.palm = probe.m.body("palm").id
        if buffers is None:
            buffers = Buffers()
        self.gray = buffers.array("gray", probe.m.ngeom, np.uint8, clear=True)
        self.gray[list(gray)] = 1
        self.hits = buffers.array("hits", probe.m.ngeom, np.uint8, clear=True)
        self.payload = np.concatenate(payload)
        if self.payload.shape != (7,) or probe.base.shape != (7,):
            raise ValueError("invalid payload transform")

    def phase(self, q, held, pos, rot):
        count = len(pos)
        if (
            q.shape != (len(q), 13)
            or len(q) > np.iinfo(np.int32).max
            or pos.shape != (count, len(self.arm), 3)
            or rot.shape != (count, len(self.arm), 9)
            or not pos.flags.writeable
            or not rot.flags.writeable
        ):
            raise ValueError("invalid scan buffer")
        p = self.probe
        n = _native()(
            p.m._address,
            p.d._address,
            q,
            len(q),
            p.base,
            self.palm,
            self.payload,
            held,
            self.arm,
            len(self.arm),
            self.gray,
            self.hits,
            count,
            pos,
            rot,
        )
        if n == -2:
            raise Refusal("joint_limit")
        if n == -3:
            raise Refusal("payload_tilt")
        if n != count:
            raise RuntimeError(f"nominal path scan failed ({n})")
        p.samples += len(q)
        return n

    def names(self):
        return sorted(self.probe.tags[g] for g in np.flatnonzero(self.hits))
