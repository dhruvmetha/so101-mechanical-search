"""Native stepping for one isolated stroke. Full replay stays in motion.run."""

import ctypes as ct
import threading
from functools import lru_cache

import mujoco as mj
import numpy as np

from ...workspace import scratch
from ..model import BOARD, FRONT, place
from ..motion import check_execution, kind, names
from . import _library


class _Event(ct.Structure):
    _fields_ = [
        ("time", ct.c_double),
        ("a", ct.c_int),
        ("b", ct.c_int),
        ("first", ct.c_int),
        ("last", ct.c_int),
        ("interrupted", ct.c_int),
    ]


class _Peaks(ct.Structure):
    _fields_ = [
        ("tau", ct.c_double * 7),
        ("tilt2", ct.c_double),
        ("penetration", ct.c_double),
        ("coupling", ct.c_double),
        ("speed", ct.c_double),
        ("tracking", ct.c_double),
        ("off_gray", ct.c_int),
        ("joint_limit", ct.c_int),
        ("quiet", ct.c_int),
    ]


@lru_cache(maxsize=1)
def _native():
    fn = _library().iiwa_stroke_v1
    buf = np.ctypeslib.ndpointer
    flags = ("C_CONTIGUOUS", "ALIGNED")
    ids = buf(np.int32, ndim=1, flags=flags)
    fn.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        buf(np.float64, ndim=2, flags=flags),
        ct.c_int,
        ct.c_int,
        ids,
        ids,
        ct.c_int,
        buf(np.float64, shape=(4,), flags=flags),
        ct.POINTER(_Peaks),
        ct.POINTER(_Event),
        ct.c_int,
    ]
    fn.restype = ct.c_int
    return fn


def _contacts(phase, events, tags, ticks, monitor, flags, first):
    contacts = []
    touching = set()
    hit = False
    for event in events:
        a, b = pair = (tags[event.a], tags[event.b])
        contacts.append(f"{a}/{b}")
        first[f"{phase}/{a}/{b}"] = event.time
        if kind(a) == 0:
            if kind(b) == 0:
                flags.add("self")
            elif kind(b) == 2:
                flags.add("fixture/" + b)
            else:
                if b == "o0":
                    flags.add("target_contact")
                elif phase == "stroke":
                    hit = True
                elif event.last > 200:
                    flags.add("unreleased")
                if event.last == ticks:
                    touching.add(pair)
                if phase == "stroke":
                    if event.first > monitor.advance_steps[0]:
                        flags.add("new_dwell_contact")
                elif (
                    event.first > 1 or event.interrupted or pair not in monitor.previous
                ):
                    flags.add("separation_contact")
        elif a == "o0" or b == "o0":
            flags.add("target_" + ("fixture" if kind(b) == 2 else "gray"))
        elif kind(b) == 2:
            flags.add("gray_fixture")
    monitor.previous = touching
    return sorted(contacts), hit


_worker = threading.local()


class _StrokeWorkspace:
    """One private MuJoCo arena and contact table per worker and current model."""

    def __init__(self, m):
        self.data = mj.MjData(m)
        # Different collision geoms on the same link share a contact label.
        geom_names = names(m)
        self.tags = list(dict.fromkeys(geom_names))
        ids = {name: i for i, name in enumerate(self.tags)}
        self.labels = np.array([ids[name] for name in geom_names], dtype=np.int32)
        self.kinds = np.array([kind(name) for name in self.tags], dtype=np.int32)
        self.floor = ids["floor"]
        self.events = (_Event * len(self.tags) ** 2)()
        self.bounds = np.empty(4)
        self.busy = False


def run_isolated(m, s, plan, monitor):
    work = scratch(_worker, "stroke", m, lambda: _StrokeWorkspace(m))
    if work.busy:
        # A simulation callback can enter the same worker recursively.
        return _run(m, s, plan, monitor, _StrokeWorkspace(m))
    work.busy = True
    try:
        return _run(m, s, plan, monitor, work)
    finally:
        work.busy = False


def _run(m, s, plan, monitor, work):
    d = work.data
    mj.mj_resetData(m, d)
    monitor.initialize(m, d, plan, True)
    for _, rows in plan:
        if rows.dtype != np.float64:
            raise ValueError("expected float64 commands")
        if rows.ndim != 2 or rows.shape[1] != 8 or len(rows) > (2**31 - 1) // 10:
            raise ValueError("expected an 8-column trajectory with int32 step count")
    place(m, d, plan[0][1][0])
    events = work.events
    work.bounds[:] = (
        FRONT + s.r - 0.0005,
        FRONT + s.depth - s.r + 0.0005,
        s.width / 2 - s.r + 0.0005,
        BOARD + s.height / 2 - 0.002,
    )
    peaks = _Peaks()
    flags = set()
    settled, contacts, first = {}, {}, {}
    q = d.qpos[13:].reshape(-1, 7)
    for phase, rows in plan:
        release = phase == "release"
        ticks = (len(rows) - 1) * 10
        n = _native()(
            m._address,
            d._address,
            np.ascontiguousarray(rows),
            len(rows),
            release,
            work.labels,
            work.kinds,
            work.floor,
            work.bounds,
            peaks,
            events,
            len(events),
        )
        if not 0 <= n <= len(events):
            raise RuntimeError(f"invalid native stroke status {n}")
        monitor.steps += ticks
        monitor.quiet = peaks.quiet
        pairs, hit = _contacts(
            phase, events[:n], work.tags, ticks, monitor, flags, first
        )
        if pairs:
            contacts[phase] = pairs
        if not release:
            stroke_hit = hit
        monitor.end(m, d, phase, flags)
        speed = float(abs(d.qvel[13:]).max())
        settled[phase] = {"red": q[0, :3].tolist(), "held": 0.0, "max_obj_speed": speed}
        if release:
            settled[phase]["objects"] = q[:, :3].tolist()
            if speed > 0.08:
                flags.add("moving")

    if peaks.off_gray:
        flags.add("off_gray")
    if peaks.joint_limit:
        flags.add("joint_limit")
    tilt = check_execution(
        d,
        plan,
        flags,
        tilt_squared=peaks.tilt2,
        peak_tau=np.array(peaks.tau),
        speed=peaks.speed,
        penetration=peaks.penetration,
        coupling=peaks.coupling,
        stroke_hits=[stroke_hit],
    )
    monitor.finish(m, d, True, flags)
    return {
        "stroke_hits": [stroke_hit],
        "peak_tau": list(peaks.tau),
        "peak_closing": 0.0,
        "ok": not flags,
        "flags": sorted(flags),
        "tilt": tilt,
        "penetration_mm": peaks.penetration * 1000,
        "coupling": peaks.coupling,
        "speed": peaks.speed,
        "tracking": peaks.tracking,
        "phases": settled,
        "contacts": contacts,
        "first": first,
        "force_N": {},
        "pad_mm": {},
        "qpos": q.ravel().tolist(),
    }
