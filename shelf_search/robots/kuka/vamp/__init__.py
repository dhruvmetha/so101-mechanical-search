"""VAMP RRT-Connect for a fixed-aperture iiwa14 in a MuJoCo scene."""

import ctypes as ct
import os
from functools import lru_cache
from numbers import Integral
from pathlib import Path

import mujoco
import numpy as np

from shelf_search.robots.workspace import route_buffers

JOINTS = tuple(f"joint{i}" for i in range(1, 8))
STATUS = ("path", "start_collision", "goal_collision", "exhausted", "edge_invalid")


class JointLimitError(ValueError):
    """An otherwise well-formed query has an unreachable endpoint."""


@lru_cache(maxsize=1)
def _library():
    if mujoco.mj_versionString() != "3.8.1":
        raise RuntimeError("Use MuJoCo 3.8.1 with this native adapter")
    default = Path(__file__).with_name("_rrtc.so")
    return ct.CDLL(os.environ.get("IIWA_VAMP_LIB", str(default)))


@lru_cache(maxsize=1)
def _load():
    fn = _library().iiwa_solve_v2
    array = np.ctypeslib.ndpointer

    def buf(dtype):
        return array(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))

    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        buf(np.int32),
        buf(np.uint8),
        buf(np.float64),
        buf(np.float32),
        buf(np.float32),
        ct.c_uint,
        ct.c_int,
        buf(np.float32),
        buf(np.int32),
        buf(np.int32),
        buf(np.float64),
    ]
    fn.restype = ct.c_int
    return fn


def _moving_bodies(model, names):
    root = model.joint(names[0]).bodyid.item()
    moving = {root}
    for i in range(root + 1, model.nbody):
        if model.body_parentid[i] in moving:
            moving.add(i)
    if any(model.joint(name).bodyid.item() not in moving for name in names):
        raise ValueError("First joint must root the moving arm subtree")
    return moving


def arm_geometry(model, names=JOINTS):
    """Select the pan link and all descendants including wrist attachments."""
    return np.flatnonzero(
        np.isin(model.geom_bodyid, list(_moving_bodies(model, names)))
    )


def _attachment_buffers(model, bodies, moving, attachment):
    """Validate payload topology and the carrier-relative pose before crossing the ABI."""
    held = np.full(4, -1, dtype=np.int32)
    offset = np.zeros(7, dtype=np.float64)
    if attachment is not None:
        geom, frame, pos, quat, board = attachment
        if not all(isinstance(x, Integral) for x in (geom, frame, board)):
            raise ValueError("Expected integer attachment ids")
        if np.shape(pos) != (3,) or np.shape(quat) != (4,):
            raise ValueError("Invalid body-relative attachment transform shape")
        if not (
            0 <= geom < model.ngeom
            and 0 < frame < model.nbody
            and 0 <= board < model.ngeom
        ):
            raise ValueError("Invalid attachment ids")
        body = model.geom_bodyid[geom]
        if (
            frame not in bodies
            or moving[board]
            or board == geom
            or model.body_geomnum[body] != 1
            or model.body_weldid[model.geom_bodyid[board]] != 0
        ):
            raise ValueError(
                "Expected arm carrier, single-geom payload and fixed board"
            )
        jid = model.body_jntadr[body]
        if jid < 0 or model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE or moving[geom]:
            raise ValueError("Expected a free object")
        held[:] = [geom, model.jnt_qposadr[jid], frame, board]
        offset[:3], offset[3:] = pos, quat
        if not np.isfinite(offset).all() or abs(np.linalg.norm(offset[3:]) - 1) > 1e-6:
            raise ValueError("Invalid body-relative attachment transform")
    return held, offset


def solve(
    model, qpos, start, goal, *, seed=0, iterations=1200, joints=JOINTS, attachment=None
):
    """Plan seven arm joints in radians. Other joints stay fixed except for a payload.

    Optional attachment is (geom_id, carrier_body_id, relative_xyz,
    relative_wxyz, board_geom_id) for one free single-geom payload.
    The payload follows the carrier. Only distal payload-pad
    contacts are allowed. Other arm or payload contacts are forbidden. Returns (waypoints or None, log).
    """
    if not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit seed")
    if not isinstance(iterations, Integral):
        raise ValueError("Expected an integer iteration budget")
    seed, iterations = int(seed), int(iterations)
    if len(joints) != 7 or len(set(joints)) != 7 or not 1 <= iterations <= 1000000:
        raise ValueError(
            "Expected seven distinct arm joints and a positive iteration limit"
        )
    js = [model.joint(name) for name in joints]
    if not all(
        j.type.item() == mujoco.mjtJoint.mjJNT_HINGE and j.limited.item() for j in js
    ):
        raise ValueError("All seven joints must be limited hinges")
    limits = np.array([j.range for j in js], dtype=np.float64)
    addresses = np.array([j.qposadr.item() for j in js], dtype=np.int32)
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.shape != (model.nq,) or not np.isfinite(qpos).all():
        raise ValueError("Invalid scene qpos")
    endpoints = np.ascontiguousarray([start, goal], dtype=np.float32)
    if endpoints.shape != (2, 7) or not np.isfinite(endpoints).all():
        raise ValueError("Expected two finite seven-joint vectors in radians")
    if np.any(endpoints < limits[:, 0] - 1e-6) or np.any(
        endpoints > limits[:, 1] + 1e-6
    ):
        raise JointLimitError("Arm joints outside mechanical limits")
    moving = np.zeros(model.ngeom, dtype=np.uint8)
    bodies = _moving_bodies(model, joints)
    moving[np.isin(model.geom_bodyid, list(bodies))] = 1
    if not moving.any():
        raise ValueError("No moving geometry")
    for pad in ("A3", "B3", "C3"):
        index = model.geom(pad).id
        if not moving[index]:
            raise ValueError("Pad outside moving subtree")
        moving[index] = 2
    held, offset = _attachment_buffers(model, bodies, moving, attachment)
    with route_buffers(model, len(joints)) as (probe, out, info):
        probe.qpos[:] = qpos
        status = _load()(
            model._address,
            probe._address,
            addresses,
            moving,
            limits,
            *endpoints,
            seed,
            iterations,
            out,
            info,
            held,
            offset,
        )
        k, count, checks, g1, g2, raw = map(int, info)
        if status == 5:
            raise RuntimeError("VAMP SIMD clearance disagrees with MuJoCo")
        if status not in range(len(STATUS)) or not 0 <= k <= len(out):
            raise RuntimeError("Invalid VAMP status or path length")
        # The returned path must outlive subsequent queries on this thread.
        path = None if status else out[:k].astype(float)
    log = dict(
        status=STATUS[status],
        iterations=min(count, iterations),
        checks=checks or status,
        raw_nodes=raw,
        seed=int(seed),
        budget=iterations,
    )
    if status in (1, 2):
        log["collision"] = [
            model.geom(i).name or f"geom_{i}"
            if i >= 0
            else ("tilt" if i == -2 else "flex")
            for i in (g1, g2)
        ]
    if status:
        return None, log
    if (
        k < 2
        or not np.allclose(path[[0, -1]], endpoints, atol=2e-6, rtol=0)
        or not np.isfinite(path).all()
    ):
        raise RuntimeError("Invalid VAMP solution")
    if np.any(path < limits[:, 0] - 1e-6) or np.any(path > limits[:, 1] + 1e-6):
        raise RuntimeError("VAMP path outside joint limits")
    log["path_rad"] = path.tolist()
    return path, log


def accelerated():
    """Opt into the KUKA implementation. Never silently substitute a stale binary."""
    return os.environ.get("KUKA_SIMD") == "1"


@lru_cache(maxsize=16)
def _kernels(value):
    requested = frozenset(group.strip() for group in value.split(",") if group.strip())
    unknown = requested - {"scan", "stroke", "trajectory", "sample", "rank"}
    if unknown:
        raise ValueError(f"Unknown KUKA_KERNELS entries: {sorted(unknown)}")
    return requested


def kernel_enabled(name):
    """Select native operations independently for paired measurements."""
    return name in _kernels(os.environ.get("KUKA_KERNELS", ""))
