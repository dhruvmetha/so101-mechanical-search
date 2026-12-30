"""Geometric command planning and separate physical evaluator."""

import itertools
from collections import defaultdict
from functools import lru_cache

import mujoco as mj
import numpy as np

from .model import BOARD, DT, FRONT, PUSH, Refusal, aperture, ik, place, reach
from .vamp import kernel_enabled, trajectory

# The two finger widths are shared across all grasps of the same diameter.
_cached_aperture = lru_cache(maxsize=32)(aperture)


# A waypoint is a palm pose and a coupled aperture. Interpolate every 10 ms.
def segment(phase, a, b, seconds, linear=False):
    if kernel_enabled("trajectory"):
        return trajectory.segments([(phase, a, b, seconds)], linear)[0]
    return _scalar_segment(phase, a, b, seconds, linear)


def _scalar_segment(phase, a, b, seconds, linear=False):
    n = int(np.ceil(seconds / 0.01))
    rows = []
    for t in np.linspace(0, 1, n + 1):
        f = t if linear else t * t * (3 - 2 * t)
        x, y, z, roll, q = np.array(a) * (1 - f) + np.array(b) * f
        rows.append(ik(x, y, z, roll) + [q])
    return phase, np.array(rows)


def standby():
    return (FRONT - 0.233, 0.0, BOARD + 0.075, 0.0, 0.57)


def pick(s, xy, h, roll=0, offset=0):
    x, y = xy[0]
    native = kernel_enabled("trajectory")
    opening = _cached_aperture if native else aperture
    q = opening(s.diameter)
    op = opening(s.diameter + 0.019)
    # Force command beyond contact. Keep the geometric carry at nominal width.
    grasp = (x - reach(q) + offset, y, BOARD + h, roll, op)
    pre = (standby()[0], *grasp[1:])
    shut = (*grasp[:4], q + 0.026)
    lifted = (*shut[:2], shut[2] + 0.017, *shut[3:])
    end = (standby()[0], *lifted[1:])
    travel = (grasp[0] - pre[0]) / 0.10
    specs = [
        ("ready", standby(), pre, 1.25),
        ("approach", pre, grasp, travel),
        ("close", grasp, shut, 0.45),
        ("hold", shut, shut, 0.24),
        ("lift", shut, lifted, 0.42),
        ("pull", lifted, end, travel),
        ("finish", end, end, 0.4),
    ]
    if native:
        return trajectory.segments(specs)
    return [_scalar_segment(*spec) for spec in specs]


def stroke(a, b, z=0.048, offset=0.030):
    def pose(p):
        return (p[0] - reach(PUSH) + offset, p[1], BOARD + z, 0.0, PUSH)

    start, end = pose(a), pose(b)
    pre = (standby()[0], *start[1:])
    post = (standby()[0], *end[1:])
    entry = [
        segment("align", standby(), pre, 1.15),
        segment("enter", pre, start, (start[0] - pre[0]) / 0.10),
        segment("wait", start, start, 0.18),
    ]
    sweep = [
        segment("stroke", start, end, np.linalg.norm(np.subtract(b, a)) / 0.085, True),
        segment("release", end, end, 0.23),
    ]
    exit_path = [
        segment("exit", end, post, (end[0] - post[0]) / 0.1),
        segment("reset", post, standby(), 1.15),
    ]
    return entry, sweep, exit_path


def names(m):
    return [m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]


def kind(n):
    if n.startswith("o"):
        return 1
    if n.startswith(("side", "floor", "roof", "back", "table")):
        return 2
    return 0


def geometry(m, s, plan, initial=None, ignore_gray=False):
    """Sample every command, including nominal rigid payload during carry only."""
    d = mj.MjData(m)
    if initial is not None:
        d.qpos[13:] = initial
    tags = names(m)
    q = aperture(s.diameter)
    arm = np.array(
        [i for i, n in enumerate(tags) if kind(n) == 0 and m.geom_contype[i]]
        + [m.geom("o0").id]
    )
    gray = [i for i, n in enumerate(tags) if kind(n) == 1 and n != "o0"]
    walls = [i for i, n in enumerate(tags) if n.startswith(("back", "side", "roof"))]
    origin = None
    base = d.qpos[13:16].copy()
    for phase, rows in plan:
        for u in rows:
            u = u.copy()
            close = phase in ("close", "hold", "lift", "pull", "finish")
            if close:
                u[-1] = min(u[-1], q)
            place(m, d, u)
            if phase == "hold":
                origin = d.body("palm").xpos.copy()
            if phase in ("lift", "pull", "finish"):
                d.qpos[13:16] = base + d.body("palm").xpos - origin
                mj.mj_forward(m, d)
            for c in d.contact:
                a, b = sorted((tags[i] for i in c.geom), key=kind)
                if ignore_gray and any(t.startswith("o") and t != "o0" for t in (a, b)):
                    continue
                if kind(a) == 0:
                    if close and b == "o0" and a in ("A3", "B3", "C3"):
                        continue
                elif kind(a) == 1:
                    if b == "floor" and c.dist > -0.001:
                        continue
                    if a != "o0" and b != "o0":
                        continue
                else:
                    continue
                raise Refusal(f"{phase}/{a}/{b}")
            if phase in (
                "ready",
                "approach",
                "close",
                "hold",
                "lift",
                "pull",
                "finish",
            ):
                if not ignore_gray:
                    for j in gray:
                        dif = d.geom_xpos[arm] - d.geom_xpos[j]
                        near = (dif * dif).sum(axis=1) < (
                            m.geom_rbound[arm] + m.geom_rbound[j] + 0.005
                        ) ** 2
                        for i in arm[near]:
                            if mj.mj_geomDistance(m, d, i, j, 0.01, None) < 0.005:
                                raise Refusal(f"{phase}/margin/{tags[i]}/{tags[j]}")
                if close:
                    for j in walls:
                        if mj.mj_geomDistance(m, d, arm[-1], j, 0.01, None) < 0.003:
                            raise Refusal(f"{phase}/payload_margin/{tags[j]}")


def freeze(plan, path):
    np.savez_compressed(path, **dict(plan))
    with np.load(path) as r:
        return [(k, r[k]) for k in r.files]


def check_execution(
    d, plan, flags, *, tilt_squared, peak_tau, speed, penetration, coupling, stroke_hits
):
    """Apply the same physical thresholds to isolated sweeps and full replays."""
    tilt = float(np.rad2deg(2 * np.arcsin(min(1.0, tilt_squared**0.5))))
    if tilt > 20:
        flags.add("topple")
    if np.any(peak_tau > [176, 176, 110, 110, 80, 40, 40]):
        flags.add("torque")
    if speed > 2:
        flags.add("speed")
    if penetration > 0.002:
        flags.add("penetration")
    if coupling > 0.01:
        flags.add("coupling")
    if not all(stroke_hits):
        flags.add("miss")
    if (
        d.warning.number.any()
        or not np.isfinite(d.qpos).all()
        or abs(d.time - sum((len(a) - 1) * 0.01 for _, a in plan)) > 0.001
    ):
        flags.add("simulation")
    return tilt


def run(m, s, plan, sweep_only=False, record=False, *, initial=None, monitor=None):
    """Rebuild initial state. Only actuators move robot and free cylinders after reset."""
    d = mj.MjData(m)
    if initial is not None:
        d.qpos[13:] = initial
    if monitor is not None:
        monitor.initialize(m, d, plan, sweep_only)
    place(m, d, plan[0][1][0])
    tags = names(m)
    pairs = {}
    for i, a in enumerate(tags):
        for j, b in enumerate(tags):
            pairs[i, j] = (a, b) if kind(a) <= kind(b) else (b, a)
    flags = set()
    contacts = defaultdict(set)
    tilt = penetration = coupling = speed = tracking = 0.0
    peak_tau = np.zeros(7)
    peak_pad_speed = 0.0
    prev = None
    forces = defaultdict(float)
    frames = {}
    settled = {}
    events = {}
    samples = defaultdict(list)
    stroke_hits = []
    q = d.qpos[13:].reshape(-1, 7)
    limits = m.jnt_range[:13]
    for p, rows in plan:
        if p == "stroke":
            stroke_hits.append(False)
        pushing = p in ("stroke", "release")
        entering = p in ("align", "enter", "wait", "exit", "reset")
        held = 0
        count = 0
        for u, v in itertools.pairwise(rows):
            delta = (v - u) / 10
            for k in range(1, 11):
                cmd = u + k * delta
                d.ctrl[:7] = cmd[:7]
                d.ctrl[7:] = cmd[7]
                mj.mj_step(m, d)
                count += 1
                peak_tau = np.maximum(
                    peak_tau, abs(d.qfrc_actuator[:7] + d.qfrc_gravcomp[:7])
                )
                if p == "close":
                    width = np.linalg.norm(
                        d.site("A").xpos - (d.site("B").xpos + d.site("C").xpos) * 0.5
                    )
                    if prev is not None:
                        peak_pad_speed = max(peak_pad_speed, abs(width - prev) / DT)
                    prev = width
                pads = defaultdict(float)
                for i, c in enumerate(d.contact):
                    a, b = pairs[tuple(c.geom)]
                    penetration = max(penetration, -c.dist)
                    if a.startswith("o") and b == "floor":
                        continue
                    contacts[p].add(a + "/" + b)
                    events.setdefault(p + "/" + a + "/" + b, float(d.time))
                    if kind(a) == 0:
                        if kind(b) == 0:
                            flags.add("self")
                        elif kind(b) == 2:
                            flags.add("fixture/" + b)
                        elif entering:
                            flags.add(p + "_contact")
                        elif pushing:
                            if b == "o0":
                                flags.add("target_contact")
                            elif p == "stroke":
                                stroke_hits[-1] = True
                            elif p == "release" and count > 200:
                                flags.add("unreleased")
                        elif b != "o0":
                            flags.add("gray_" + p)
                        elif p in ("ready", "approach"):
                            flags.add("early_target")
                        elif a not in ("A3", "B3", "C3"):
                            flags.add("nonpad")
                        else:
                            f = np.empty(6)
                            mj.mj_contactForce(m, d, i, f)
                            # Oriented from finger toward cylinder along the closure axis.
                            n = c.frame[:3] * (1 if tags[c.geom[0]] == a else -1)
                            inward = d.body("palm").xmat.reshape(3, 3)[:, 0] * (
                                -1 if a == "A3" else 1
                            )
                            if n @ inward > 0.7:
                                pads[a] += f[0]
                            if p in ("hold", "finish") and count % 20 == 0:
                                forces[p + "/" + a] = max(
                                    forces[p + "/" + a], float(f[0])
                                )
                                samples[p + "/" + a].append(
                                    c.pos.copy() - d.xpos[m.body("o0").id]
                                )
                    elif a == "o0" or b == "o0":
                        flags.add("target_" + ("fixture" if kind(b) == 2 else "gray"))
                    elif kind(b) == 2:
                        flags.add("gray_fixture")
                if monitor is not None:
                    monitor.step(m, d, p, pairs, flags)
                held += len(pads) == 3 and min(pads.values()) > 0.1
                tilt = max(tilt, float(np.max(q[:, 4] ** 2 + q[:, 5] ** 2)))
                if len(q) > 1:
                    gr = q[1:]
                    if (
                        (gr[:, 0] < FRONT + s.r - 0.0005).any()
                        or (gr[:, 0] > FRONT + s.depth - s.r + 0.0005).any()
                        or (abs(gr[:, 1]) > s.width / 2 - s.r + 0.0005).any()
                        or (gr[:, 2] < BOARD + s.height / 2 - 0.002).any()
                    ):
                        flags.add("off_gray")
                if (d.qpos[:13] < limits[:, 0] - 0.0001).any() or (
                    d.qpos[:13] > limits[:, 1] + 0.0001
                ).any():
                    flags.add("joint_limit")
                coupling = max(
                    coupling, float(np.max(abs(d.qpos[7:13:2] + d.qpos[8:13:2])))
                )
                speed = max(speed, float(np.max(abs(d.qvel[:7]))))
                tracking = max(tracking, float(np.max(abs(d.qpos[:7] - cmd[:7]))))
                if p in ("pull", "finish") and q[0, 2] < BOARD + s.height / 2 + 0.004:
                    flags.add("not_lifted")
        if p in ("hold", "lift", "pull", "finish") and held / count < 0.95:
            flags.add("bad_grasp")
        if monitor is not None:
            monitor.end(m, d, p, flags)
        if record:
            frames[p] = d.qpos.copy()
        settled[p] = {
            "red": q[0, :3].tolist(),
            "held": held / count,
            "max_obj_speed": float(abs(d.qvel[13:]).max()),
        }
        if p == "release":
            settled[p]["objects"] = q[:, :3].tolist()
            if abs(d.qvel[13:]).max() > 0.08:
                flags.add("moving")
    tilt = check_execution(
        d,
        plan,
        flags,
        tilt_squared=tilt,
        peak_tau=peak_tau,
        speed=speed,
        penetration=penetration,
        coupling=coupling,
        stroke_hits=stroke_hits,
    )
    if not sweep_only and settled["finish"]["held"] < 0.99:
        flags.add("bad_grasp")
    if not sweep_only and q[0, 0] + s.r >= FRONT:
        flags.add("incomplete")
    if monitor is not None:
        monitor.finish(m, d, sweep_only, flags)
    return {
        "stroke_hits": stroke_hits,
        "peak_tau": peak_tau.tolist(),
        "peak_closing": float(peak_pad_speed),
        "ok": not flags,
        "flags": sorted(flags),
        "tilt": tilt,
        "penetration_mm": penetration * 1000,
        "coupling": coupling,
        "speed": speed,
        "tracking": tracking,
        "phases": settled,
        "contacts": {k: sorted(v) for k, v in contacts.items()},
        "first": events,
        "force_N": dict(forces),
        "pad_mm": {k: (np.mean(v, axis=0) * 1000).tolist() for k, v in samples.items()},
        "qpos": q.ravel().tolist(),
    }, frames
