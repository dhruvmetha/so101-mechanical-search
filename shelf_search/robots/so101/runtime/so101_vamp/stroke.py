"""Batched search strokes. Physical replay always uses Monitor.apply."""

import ctypes as ct
import math
from functools import lru_cache

import numpy as np

from shelf_search.robots.workspace import Buffers, scratch

from .. import scoring
from ..commands import StrokeControl, trajectory
from ..common import measures
from ..so101sim import rest, shelf, units
from . import _library


class _Settings(ct.Structure):
    _fields_ = [
        ("rows", ct.c_int),
        ("substeps", ct.c_int),
        ("linear", ct.c_int),
        ("release", ct.c_int),
        ("waits", ct.c_int),
        ("rest_frames", ct.c_int),
        ("objects", ct.c_int),
        ("tip_a", ct.c_int),
        ("tip_b", ct.c_int),
        ("speed", ct.c_double),
        ("spin", ct.c_double),
        ("front", ct.c_double),
        ("back", ct.c_double),
        ("half_width", ct.c_double),
        ("tilt_guard", ct.c_double),
    ]


class _Trace(ct.Structure):
    _fields_ = [
        ("peak", ct.c_double),
        ("jam", ct.c_double),
        ("velocity2", ct.c_double),
        ("sin2", ct.c_double),
        ("tip", ct.c_double * 3),
        ("force", ct.c_double * 6),
        ("bits", ct.c_int),
        ("first", ct.c_int),
        ("hit", ct.c_int),
        ("violation", ct.c_int),
        ("frames", ct.c_int),
        ("quiet", ct.c_int),
        ("contacts", ct.c_int),
    ]


@lru_cache(maxsize=1)
def _native():
    fn = _library().so101_stroke_v2
    flags = ("C_CONTIGUOUS", "ALIGNED")
    buf = np.ctypeslib.ndpointer
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Settings),
        buf(np.float64, ndim=2, flags=flags),
        buf(np.uint8, ndim=2, flags=flags),
        buf(np.uint8, ndim=1, flags=flags),
        buf(np.int32, ndim=2, flags=flags),
        buf(np.int32, ndim=2, flags=flags),
        buf(np.float64, ndim=1, flags=flags),
        buf(np.uint8, ndim=1, flags=flags),
        buf(np.float64, ndim=2, flags=flags),
        ct.POINTER(_Trace),
    ]
    fn.restype = ct.c_int
    return fn


def _record(log, trace, motion):
    model = log.env.model
    log.bits["stroke"] = trace.bits
    log.last_phase = "stroke"
    log.peak, log.jam = trace.peak, trace.jam
    log.velocity2, log.sin2 = trace.velocity2, trace.sin2
    log.last_tip = np.array(trace.tip)
    log.force[:] = trace.force
    if trace.first >= 0:
        log.first_phase = "stroke"
        log.first_object = model.geom(trace.first).name
    if trace.contacts:
        log.speeds["stroke"] = [
            float(np.linalg.norm(delta)) / model.opt.timestep
            for delta in motion[: trace.contacts]
        ]
    if log.release_start is not None and trace.frames > log.release_start:
        log.backoff_violation = bool(trace.violation)
        log.release_pairs = log._cylinder_pairs()
    # Every substep belongs to the same phase. These flags use the union of
    # contacts and the cumulative peaks, as in monitor.Trace.
    for name, flag in (
        ("red", trace.bits & scoring.RED),
        ("shelf", trace.bits & scoring.SHELF),
        ("topple", log.tilt > shelf.TOPPLE_DEG),
        ("jam", measures.is_wall_jam(log.jam, None)),
        ("glitch", measures.is_blowup(log.peak, math.sqrt(log.velocity2))),
    ):
        if flag:
            log.events[name] = "stroke"


class _StrokeWorkspace:
    """One model with changing sets of live cylinders and trajectory lengths."""

    def __init__(self, model):
        self.buffers = Buffers()
        self.names = None
        n = model.ngeom
        self.roles = np.zeros(n, dtype=np.uint8)
        self.last_seen = np.empty((n, n), dtype=np.int32)
        self.forces = np.empty(n)
        self.walls = np.empty(n, dtype=np.uint8)

    def reset(self, inner, ticks):
        names = tuple(inner.cyls)
        if self.names != names:
            self.objects = self.buffers.array("objects", (len(names), 3), np.int32)
            for i, c in enumerate(names):
                self.objects[i] = inner._geom[c], inner._qadr[c], inner._dofadr[c]
            self.roles.fill(0)
            self.roles[list(inner._arm_ids)] = 1
            self.roles[self.objects[:, 0]] = 2
            self.names = names
        self.last_seen.fill(0)
        self.forces.fill(0)
        self.walls.fill(0)
        self.motion = self.buffers.array("motion", (ticks, 3))


def run_isolated(log, actions, out, settle):
    env, inner = log.env, log.inner
    model, layout = env.model, inner.layout
    actions = trajectory(actions, "stroke")
    waits = round(rest.REST_SECONDS * rest.FRAME_HZ) if settle else 0
    ticks = (len(actions) + waits) * inner._n_substeps
    n = model.ngeom
    if not 0 < ticks <= (2**31 - 1) // 6 or log.tags.shape != (n, n):
        raise ValueError("Invalid stroke dimensions")
    workspace = scratch(
        env, "_stroke_workspace", model, lambda: _StrokeWorkspace(model)
    )
    workspace.reset(inner, ticks)
    settings = _Settings(
        len(actions),
        inner._n_substeps,
        log.stroke_control == StrokeControl.LINEAR,
        -1 if log.release_start is None else log.release_start,
        waits,
        rest.REST_FRAMES,
        len(workspace.objects),
        *log.tips,
        rest.REST_SPEED,
        rest.REST_SPIN,
        layout.front_x,
        layout.back_x,
        layout.half_width,
        # Return early to check even borderline tilts with ShelfEnv.tilt.
        math.cos(math.radians(shelf.TOPPLE_DEG - 1)),
    )
    box = inner.action_space
    targets = workspace.buffers.array("targets", actions.shape)
    np.clip(actions, box.low, box.high, out=targets)
    units.to_rad(targets, inner._gripper_range, out=targets)
    trace = _Trace(first=-1, hit=-1)
    args = (
        model._address,
        env.data._address,
        settings,
        targets,
        log.tags,
        workspace.roles,
        workspace.objects,
        workspace.last_seen,
        workspace.forces,
        workspace.walls,
        workspace.motion,
        trace,
    )
    term, failure = False, None
    while True:
        status = _native()(*args)
        if status not in (0, 1):
            raise RuntimeError(f"Invalid native SO-101 stroke status {status}")
        # Every skipped frame was upright and on the board, hence could
        # neither fail nor contribute to retrieval behind the front edge.
        if trace.frames - inner._steps > status:
            inner._streak = 0
        inner._steps = trace.frames
        inner._hit = None if trace.hit < 0 else model.geom(trace.hit).name
        if not status:
            break
        failure = inner._failure()
        if failure is None:
            inner._streak = inner._streak + 1 if inner._target_retrieved() else 0
        if failure is not None or inner._streak >= shelf.SUCCESS_FRAMES:
            term = True
            break
    env._last_grip = float(actions[min(trace.frames, len(actions)) - 1, 5])
    out["frames"] += trace.frames
    if trace.frames > len(actions):
        log.last = trace.frames
        out.update(
            settle_frames=trace.frames - len(actions),
            settled=trace.quiet >= rest.REST_FRAMES,
        )
    _record(log, trace, workspace.motion)
    return term, {"failure": failure}
