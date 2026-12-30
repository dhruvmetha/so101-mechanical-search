"""Geometric checks only. No calls to the integrator or free-body forces."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import pairwise

import mujoco as mj
import numpy as np

from . import vamp as iiwa_vamp
from .model import BOARD, PUSH, Refusal, aperture, ik, reach
from .motion import kind, names, pick, segment, standby
from .vamp import dense as native

PADS = {"A3", "B3", "C3"}


@lru_cache(maxsize=32)
def _rules(tags, pads, pulling):
    """Mirror _check_contacts in a read-only lookup table for packed paths."""
    rules = np.zeros((len(tags), len(tags)), dtype=np.uint8)
    for i, x in enumerate(tags):
        for j, y in enumerate(tags):
            a, b = sorted((x, y), key=kind)
            if kind(a) == 0:
                rules[i, j] = pads and a in PADS and b == "o0"
            elif kind(a) == 1:
                if b == "floor" and not (a == "o0" and pulling):
                    rules[i, j] = 2
                elif kind(b) == 1 and "o0" not in (a, b):
                    rules[i, j] = 1
            else:
                rules[i, j] = 1
    rules.flags.writeable = False
    return rules


@dataclass(frozen=True)
class Posture:
    z: float = 0.069
    roll: float = 0.0
    offset: float = 0.030
    finger: float = PUSH
    speed: float = 0.085
    reverse: float = 0.003

    dwell: int = 12
    ramp: float = 0.0

    def __post_init__(self):
        if not (
            0 < self.z < 0.18
            and abs(self.roll) <= np.pi
            and -0.05 <= self.offset <= 0.08
            and 0.0523 <= self.finger <= 1.2217
            and 0.005 <= self.speed <= 0.15
            and 0 <= self.reverse <= 0.005
            and type(self.dwell) is int
            and 0 <= self.dwell <= 50
            and 0 <= self.ramp <= 0.5
        ):
            raise ValueError("invalid KUKA sweep configuration")

    def palm(self, xy):
        return (
            xy[0] - reach(self.finger) + self.offset,
            xy[1],
            BOARD + self.z,
            self.roll,
            self.finger,
        )

    def pose(self, xy):
        *xyzr, q = self.palm(xy)
        return np.array(ik(*xyzr) + [q])

    def travel(self, start, end, length):
        """Symmetric acceleration ramps, preserving peak speed and the XY line."""
        cruise = length / self.speed
        if not self.ramp:
            return segment("stroke", start, end, cruise, True)[1]
        ramp = min(self.ramp, cruise)
        total = cruise + ramp
        t = np.linspace(0, total, int(np.ceil(total * 100)) + 1)
        until_midpoint = np.minimum(t, total - t)
        distance = np.where(
            until_midpoint < ramp,
            until_midpoint**2 / (2 * ramp),
            until_midpoint - ramp / 2,
        )
        frac = np.where(t <= total / 2, distance / cruise, 1 - distance / cruise)
        poses = np.outer(1 - frac, start) + np.outer(frac, end)
        return np.array([ik(*pose[:4]) + [pose[4]] for pose in poses])

    def stroke(self, a, b):
        length = np.linalg.norm(np.subtract(a, b))
        if length < 0.005:
            raise Refusal("too_short")
        start, end = self.palm(a), self.palm(b)
        pre = (standby()[0], *start[1:])
        entry = [
            segment("align", standby(), pre, 1.15),
            segment("enter", pre, start, (start[0] - pre[0]) / 0.10),
            segment("wait", start, start, 0.18),
        ]
        # Retrace only a short suffix, then hold. Never extend the stroke.
        retreat = min(self.reverse, length / 4)
        stop = self.palm(b + (np.asarray(a) - b) * (retreat / length))
        reverse = segment("release", end, stop, 0.09)[1]
        release = np.vstack([reverse, np.tile(reverse[-1], (14, 1))])
        # Finish deceleration before separation, with no extra forward target.
        rows = self.travel(start, end, length)
        push = [
            ("stroke", np.vstack([rows, np.tile(rows[-1], (self.dwell, 1))])),
            ("release", release),
        ]
        post = (standby()[0], *stop[1:])
        leave = [
            segment("exit", stop, post, (stop[0] - post[0]) / 0.10),
            segment("reset", post, standby(), 1.15),
        ]
        return entry, push, leave


def joints(u):
    return np.r_[u[:7], [u[7], -u[7]] * 3]


def dense(rows, n=5):
    # 100 Hz target stream, include both endpoints at 2 ms resolution.
    yield rows[0]
    for a, b in pairwise(rows):
        if np.array_equal(a, b):
            continue
        yield from a + (b - a) * np.arange(1, n + 1)[:, None] / n


def retime(path, a, b):
    path[[0, -1]] = [a[:7], b[:7]]
    points = [a]
    for u, v in pairwise(path):
        seconds = max(0.12, 1.5 * np.max(abs(v - u)) / 0.55)
        t = np.linspace(0, 1, int(np.ceil(seconds * 100)) + 1)[1:]
        points.extend(
            np.c_[u + (v - u) * (t * t * (3 - 2 * t))[:, None], np.full(len(t), a[-1])]
        )
    return np.asarray(points)


class Checks:
    def __init__(self, m, s, state, seed):
        self.m, self.s, self.d, self.seed = m, s, mj.MjData(m), seed
        state.restore(self.d)
        self.tags = names(m)
        self.pairs = {
            (i, j): tuple(sorted((a, b), key=kind))
            for i, a in enumerate(self.tags)
            for j, b in enumerate(self.tags)
        }
        self.q = aperture(s.diameter)
        self.base = state.pose[:7].copy()
        self.log = []
        self.samples = 0
        self.limits = m.jnt_range[:13]

    @cached_property
    def scan_buffers(self):
        from .vamp.scan import ScanBuffers

        return ScanBuffers()

    @cached_property
    def fixture_data(self):
        """Static arm/fixture queries need no contacts with movable cylinders.

        Keep a separate query buffer with cylinders spaced above the workspace.
        Filtering their contacts after narrow-phase collision detection would
        still expose the solver to deeply overlapping sweep configurations.
        """
        data = mj.MjData(self.m)
        cylinders = data.qpos[13:].reshape(-1, 7)
        cylinders[:, 2] = 2.0 + np.arange(len(cylinders))
        return data

    def forward(self, q, payload=None, *, empty=False):
        if empty and payload is not None:
            raise ValueError("payload requires the populated scene")
        d, m = self.fixture_data if empty else self.d, self.m
        if (
            not np.isfinite(q).all()
            or (q < self.limits[:, 0]).any()
            or (q > self.limits[:, 1]).any()
        ):
            raise Refusal("joint_limit")
        d.qpos[:13] = q
        if not empty:
            d.qpos[13:20] = self.base
        if payload is not None:
            mj.mj_kinematics(m, d)
            body = d.body("palm")
            mj.mju_mulPose(
                d.qpos[13:16], d.qpos[16:20], body.xpos, body.xquat, *payload
            )
            if sum(d.qpos[17:19] ** 2) > np.sin(np.deg2rad(10)) ** 2:
                raise Refusal("payload_tilt")
        mj.mj_fwdPosition(m, d)
        self.samples += 1
        return d

    def attachment(self, hold):
        self.forward(joints(np.r_[hold[:7], self.q]))
        b = self.d.body("palm")
        x, q = np.empty(3), np.empty(4)
        mj.mju_negPose(x, q, b.xpos, b.xquat)
        r, t = np.empty(3), np.empty(4)
        mj.mju_mulPose(r, t, x, q, self.base[:3], self.base[3:])
        return r, t

    def check(self, q, phase, payload=None, empty=False):
        data = self.forward(q, payload, empty=empty)
        self._check_contacts(data, phase)

    def grasp_contacts(self, q):
        """Reject invalid fixture geometry but expose all object contacts to ranking."""
        data = self.forward(q)
        self._check_contacts(data, "open", observe_objects=True)
        return data.contact

    def _check_contacts(self, data, phase, observe_objects=False):
        for c in data.contact:
            a, b = self.pairs[tuple(c.geom)]
            if observe_objects and (kind(a) == 1 or kind(b) == 1):
                continue
            if kind(a) == 0:
                if (
                    b == "o0"
                    and a in PADS
                    and phase in ("close", "hold", "lift", "pull", "finish")
                ):
                    continue
            elif kind(a) == 1:
                if (
                    b == "floor"
                    and c.dist >= -0.0005
                    and not (a == "o0" and phase in ("pull", "finish"))
                ):
                    continue
                if a != "o0" and b != "o0" and kind(b) == 1:
                    continue
            else:
                continue
            raise Refusal(f"{phase}/{a}/{b}")

    def _packed(self, phase, rows, payload=None, *, empty=False):
        pads = phase in ("close", "hold", "lift", "pull", "finish")
        pulling = phase in ("pull", "finish")
        rules = _rules(tuple(self.tags), pads, pulling)
        q = native.configurations(
            rows, self.q if pads else None, buffers=self.scan_buffers
        )
        data = self.fixture_data if empty else self.d
        if not empty:
            data.qpos[13:20] = self.base
        end = native.validate(
            self.m,
            data,
            q,
            rules,
            payload,
            pads,
            self.base[2] + 0.004 if pulling else -np.inf,
        )
        self.samples += end
        if end < len(q):
            # Preserve the exact first refusal and phase diagnostics.
            self.check(q[end], phase, payload, empty=empty)
            if pulling and self.d.qpos[15] < self.base[2] + 0.004:
                raise Refusal("payload_low")
            raise RuntimeError(f"native and reference disagree at {phase} sample {end}")

    def fixture_path(self, rows):
        if iiwa_vamp.accelerated():
            return self._packed("stroke", rows, empty=True)
        for u in dense(rows):
            self.check(joints(u), "stroke", empty=True)

    def path(self, phase, rows, payload=None):
        if len(rows) > 1 and iiwa_vamp.accelerated():
            return self._packed(phase, rows, payload)
        for u in dense(rows):
            q = joints(u)
            if phase in ("close", "hold", "lift", "pull", "finish"):
                q[7:] = [min(self.q, u[-1]), -min(self.q, u[-1])] * 3
            self.check(q, phase, payload)
            if phase in ("pull", "finish") and self.d.qpos[15] < self.base[2] + 0.004:
                raise Refusal("payload_low")

    def route(self, phase, rows, payload=None):
        """Refuse invalid endpoints before asking RRT-Connect for a repair."""
        a, b = rows[[0, -1]]
        for u in (a, b):
            self.path(phase, [u], payload)
        try:
            self.path(phase, rows, payload)
            return phase, rows
        except Refusal as error:
            blocked = str(error)
        if a[7] != b[7]:
            raise Refusal(blocked)
        m = self.m
        self.forward(
            joints(a) if payload is None else joints(np.r_[a[:7], self.q]), payload
        )
        held = (
            None
            if payload is None
            else (m.geom("o0").id, m.body("palm").id, *payload, m.geom("floor").id)
        )
        path, log = iiwa_vamp.solve(
            m,
            self.d.qpos,
            a[:7],
            b[:7],
            seed=self.seed,
            iterations=1600,
            attachment=held,
        )
        self.log.append(dict(log, phase=phase, blocked=blocked))
        if path is None:
            raise Refusal(f"{blocked}/vamp_{log['status']}")
        repaired = retime(path, a, b)
        self.path(phase, repaired, payload)
        self.log[-1]["dense"] = True
        return phase, repaired

    def entry(self, plan):
        self.path(*plan[0])
        self.path(*plan[2])
        return [plan[0], self.route(*plan[1]), plan[2]]

    def leave(self, plan, actual):
        for q in np.linspace(actual, joints(plan[0][1][0]), 11):
            self.check(q, "achieved")
        self.path(*plan[1])
        return [self.route(*plan[0]), plan[1]]

    def grasp(self, plan):
        ready, approach, close, hold, lift, pull, finish = plan
        payload = self.attachment(hold[1][-1])
        self.path("approach", [approach[1][-1]])
        for part in (ready, close, hold):
            self.path(*part)
        approach = self.route(*approach)
        for part in (lift, finish):
            self.path(*part, payload)
        return [ready, approach, close, hold, lift, self.route(*pull, payload), finish]


def grasps(s, xy, *, picker=pick):
    # Original five KUKA controls. Grid adds axial and height combinations.
    prior = [
        (0.069, 0, 0),
        (0.072, 0, -0.006),
        (0.068, 0, 0.005),
        (0.074, 0.06, 0),
        (0.074, -0.06, 0),
    ]
    grid = [
        (z, r, x)
        for z in (0.068, 0.072, 0.076)
        for r in (0.0, -0.045, 0.045)
        for x in (0.0, -0.005, 0.005)
    ]
    for i, params in enumerate(dict.fromkeys(prior + grid)):
        yield "original" if not i else str(i), picker(s, xy, *params)
