"""Batch SO-101 approach probes and preserve independent per-slot RNG streams."""

import ctypes as ct
from functools import lru_cache

import mujoco
import numpy as np

from shelf_search.proposals.registry import FIXED

from ..so101sim.primitives import GRIP_CLOSE, _grip_rad
from . import _library


@lru_cache(maxsize=1)
def _native():
    flags = ("C_CONTIGUOUS", "ALIGNED")
    ids = np.ctypeslib.ndpointer(np.int32, ndim=1, flags=flags)
    mask = np.ctypeslib.ndpointer(np.uint8, ndim=1, flags=flags)
    angles = np.ctypeslib.ndpointer(np.float64, ndim=2, flags=flags)
    fn = _library().so101_sample_v2
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ids,
        mask,
        ct.c_int,
        ct.c_double,
        ct.c_size_t,
        angles,
        ids,
    ]
    fn.restype = ct.c_int
    return fn


class ApproachProbe:
    """Scratch data for a sequence of static contact queries on one model."""

    def __init__(self, env):
        self.model = model = env.model
        self.data = mujoco.MjData(model)
        self.adr = np.asarray(env.env._qpos_adr, dtype=np.int32)
        if self.adr.shape != (6,):
            raise ValueError("expected six SO-101 joint addresses")
        self.arm = np.zeros(model.ngeom, dtype=np.uint8)
        self.arm[list(env.env._arm_ids)] = 1
        self.grip = _grip_rad(model, GRIP_CLOSE)
        self.masks = np.empty(2 * model.nbody + model.ngeom, dtype=np.int32)

    def clear(self, target, angles):
        angles = np.ascontiguousarray(angles, dtype=float)
        if angles.ndim != 2 or angles.shape[1] != 5 or not np.isfinite(angles).all():
            raise ValueError("expected finite five-joint arm poses")
        result = _native()(
            self.model._address,
            self.data._address,
            self.adr,
            self.arm,
            target,
            self.grip,
            len(angles),
            angles,
            self.masks,
        )
        if result < 0:
            raise ValueError("invalid SO-101 target or joint address")
        return bool(result)


def bank(node, cfg, size):
    # Each slot owns its generator. Fill in registry order so even an
    # exhaustion stops at the original slot with the same redraw count.
    pool = node.robot.storage.bank(size)
    for index in range(size):
        family, i = divmod(index, 64) if size != 64 else (index % 3, index // 3)
        rng = np.random.default_rng([cfg.seed, cfg.slot, family, i])
        pool[index] = node._sample(FIXED[family], rng, None)
    return pool
