"""Batched SO-101 path queries. Each environment owns its own probe storage."""

import ctypes as ct
from enum import IntEnum
from functools import lru_cache

import mujoco
import numpy as np

from shelf_search.robots.footprint import footprints
from shelf_search.robots.workspace import Buffers, scratch

from ..so101sim import units
from ..so101sim.shelf import TARGET, TOPPLE_DEG
from . import _library


class Query(IntEnum):
    ENTRY, APPROACH, MARGIN, CARRY, BLOCKERS = range(5)


class _Path(ct.Structure):
    _fields_ = [
        ("addresses", ct.c_void_p),
        ("offset", ct.c_void_p),
        ("roles", ct.c_void_p),
        ("min_vertical", ct.c_double),
        ("board_epsilon", ct.c_double),
        ("count", ct.c_int),
        ("query", ct.c_int),
        ("attached", ct.c_int),
    ]


@lru_cache(maxsize=1)
def _native():
    fn = _library().so101_geometry_v1
    array = np.ctypeslib.ndpointer

    def buf(dtype):
        return array(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))

    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Path),
        buf(np.float64),
        buf(np.int32),
        buf(np.int32),
        ct.c_int,
        buf(np.uint8),
        buf(np.uint8),
        ct.c_int,
        buf(np.float64),
        buf(np.float64),
    ]
    fn.restype = ct.c_int
    return fn


class Workspace:
    """Cache model topology only. Restore the live qpos before every query."""

    def __init__(self, model, inner):
        self.model = model
        self.buffers = Buffers()
        self.data = mujoco.MjData(model)
        self.red = inner._geom[TARGET]
        self.board = model.geom("shelf_board").id
        self.addresses = np.array(
            [
                *inner._qpos_adr,
                inner._qadr[TARGET],
                model.site("gripperframe").bodyid.item(),
                self.red,
                self.board,
            ],
            dtype=np.int32,
        )
        if self.addresses.shape != (10,):
            raise ValueError("Expected a six-joint SO-101")
        self.offset = np.zeros(7)
        self.roles = np.zeros(model.ngeom, dtype=np.uint8)
        for i, ids in enumerate((inner._arm_ids, inner._shelf_ids)):
            self.roles[list(ids)] |= 1 << i
        self.arm = np.array(sorted(inner._arm_ids), dtype=np.int32)
        self.carry = np.array([*self.arm, self.red], dtype=np.int32)
        self.gray = np.zeros_like(self.roles)
        self.hits = np.zeros_like(self.roles)
        self.result = np.zeros(3, dtype=np.int32)
        self.positions = self.rotations = np.empty(0)
        self.path = _Path(
            self.addresses.ctypes.data,
            self.offset.ctypes.data,
            self.roles.ctypes.data,
            np.cos(np.deg2rad(TOPPLE_DEG)),
        )

    def commands(self, rows, gripper_range):
        """Borrow converted commands until the next query."""
        q = self.buffers.array("commands", (len(rows), 6))
        if np.shape(rows) != q.shape:
            raise ValueError("Expected six-column SO-101 trajectory")
        np.copyto(q, rows)
        return units.to_rad(q, gripper_range, out=q)

    def run(self, env, query, q, held=None, *, epsilon=0.0):
        q = np.ascontiguousarray(q, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 6 or not 0 < len(q) < 2**31:
            raise ValueError("Expected SO-101 commands of shape (frames, 6)")
        valid = self.buffers.array("valid", q.shape, np.bool_)
        if not np.isfinite(q, out=valid).all():
            raise ValueError("Expected finite SO-101 commands of shape (frames, 6)")
        self.data.qpos[:] = env.data.qpos
        # reset_scene can change active cylinders without replacing the model.
        if query in (Query.ENTRY, Query.APPROACH):
            self.roles &= 3
            self.roles[list(env.env._cyl_geoms)] |= 4
        ids = self.arm
        if held is not None:
            red, wrist, pos, quat, board = held
            if (red, board) != (self.red, self.board):
                raise ValueError("Incompatible payload geometry")
            self.addresses[7] = wrist
            self.offset[:3], self.offset[3:] = pos, quat
            ids = self.carry
        frames = 0
        if query == Query.BLOCKERS:
            self.hits.fill(0)
            self.gray.fill(0)
            for name in env.env.grays:
                self.gray[env.env._geom[name]] = 1
            frames = len(q) // 2 + 1
            cells = frames * len(ids)
            if self.positions.size < 3 * cells:
                self.positions = self.buffers.array("positions", 3 * cells)
                self.rotations = self.buffers.array("rotations", 9 * cells)
        path = self.path
        path.count, path.query = len(q), query
        path.board_epsilon, path.attached = epsilon, held is not None
        status = _native()(
            self.model._address,
            self.data._address,
            path,
            q,
            self.result,
            ids,
            len(ids),
            self.gray,
            self.hits,
            frames,
            self.positions,
            self.rotations,
        )
        if status < 0 or (
            query == Query.BLOCKERS and (status or self.result[0] != frames)
        ):
            raise RuntimeError(f"SO-101 {query.name} query failed ({status})")
        return status

    def scan(self, env, q, held, radius, floor, top):
        self.run(env, Query.BLOCKERS, q, held)
        ids = self.carry if held is not None else self.arm
        cells = int(self.result[0]) * len(ids)
        discs = footprints(
            self.model,
            self.positions[: 3 * cells].reshape(-1, len(ids), 3),
            self.rotations[: 9 * cells],
            ids,
            radius,
            floor,
            top,
            buffers=self.buffers,
        )
        return sorted(n for n in env.env.grays if self.hits[env.env._geom[n]]), discs


def workspace(env, *, probe=False):
    model = env._probe_model if probe else env.model
    name = "_probe_geometry" if probe else "_scene_geometry"
    return scratch(env, name, model, lambda: Workspace(model, env.env))


def collision(env, trajectory, query):
    if not len(trajectory):
        return None
    work = workspace(env, probe=True)
    q = work.commands(trajectory, env.env._gripper_range)
    if not work.run(env, query, q):
        return None
    frame, a, b = map(int, work.result)
    other = b if work.roles[a] & 1 else a
    name = work.model.geom(other).name
    return frame, name if query == Query.MARGIN else (name or f"geom_{other}")


def carry_collision(env, q, held, epsilon):
    work = workspace(env)
    status = work.run(env, Query.CARRY, q, held, epsilon=epsilon)
    if not status:
        return work.data, None
    frame, a, b = map(int, work.result)
    if status == 2:
        return work.data, {"reason": "tilt", "frame": frame}
    reason = {3: "arm_collision", 4: "red_collision"}[status]
    return work.data, {
        "reason": reason,
        "frame": frame,
        "pair": [work.model.geom(a).name, work.model.geom(b).name],
    }
