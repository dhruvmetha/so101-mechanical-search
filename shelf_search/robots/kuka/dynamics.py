"""Additional physical invariants for v4, shared by isolated strokes and replay."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .model import FRONT, Scene
from .motion import run
from .vamp import kernel_enabled


@dataclass(frozen=True)
class Objects:
    pose: np.ndarray
    velocity: np.ndarray
    warmstart: np.ndarray

    def empty_like(self):
        return Objects(
            *(np.empty_like(a) for a in (self.pose, self.velocity, self.warmstart))
        )

    @classmethod
    def read(cls, d, destination=None):
        if destination is not None:
            destination.pose[:] = d.qpos[13:]
            destination.velocity[:] = d.qvel[13:]
            destination.warmstart[:] = d.qacc_warmstart[13:]
            return destination
        return cls(d.qpos[13:].copy(), d.qvel[13:].copy(), d.qacc_warmstart[13:].copy())

    @property
    def xy(self):
        return self.pose.reshape(-1, 7)[:, :2]

    def restore(self, d):
        d.qpos[13:] = self.pose
        d.qvel[13:] = self.velocity
        d.qacc_warmstart[13:] = self.warmstart


def extent(q, scene: Scene):
    """Support of the entire tilted red cylinder in the insertion direction."""
    w, x, y, z = q[3:]
    axis = abs(2 * (x * z + w * y))
    return scene.height / 2 * axis + scene.r * np.sqrt(max(0, 1 - axis**2))


class Monitor:
    def __init__(self, s, initial=None, destination=None):
        self.destination = destination
        self.scene, self.initial = s, initial
        self.previous = set()
        self.steps = self.quiet = 0
        self.releases = []

    def initialize(self, m, d, plan, isolated):
        if self.initial is not None:
            self.initial.restore(d)
        for (_, a), (_, b) in pairwise(plan):
            if not np.allclose(a[-1], b[0], rtol=0, atol=1e-9):
                raise ValueError("discontinuous command")
        for phase, rows in plan:
            if len(rows) < 2 or not np.isfinite(rows).all():
                raise ValueError(f"invalid {phase}")
        self.advance_steps = []
        for phase, rows in plan:
            if phase == "stroke":
                self.advance_steps.append(
                    int(np.flatnonzero(np.any(np.diff(rows, axis=0), axis=1))[-1] + 1)
                    * 10
                )
        self.stroke_tick = 0
        self.stroke_pairs = set()
        if isolated and [k for k, _ in plan] != ["stroke", "release"]:
            raise ValueError("expected one stroke including release")

    def step(self, m, d, phase, pairs, flags):
        self.steps += 1
        if phase not in ("stroke", "release"):
            return
        touching = {pairs[tuple(c.geom)] for c in d.contact}
        touching = {
            (a, b) for a, b in touching if b.startswith("o") and not a.startswith("o")
        }
        if phase == "release":
            if touching - self.previous:
                flags.add("separation_contact")
            v = d.qvel[13:].reshape(-1, 6)
            quiet = (
                not touching
                and np.max(abs(v[:, :3])) < 0.002
                and np.max(abs(v[:, 3:])) < 0.08
            )
            self.quiet = self.quiet + 1 if quiet else 0
        else:
            self.quiet = 0
            self.stroke_tick += 1
            if self.stroke_tick <= self.advance_steps[len(self.releases)]:
                self.stroke_pairs.update(touching)
            elif touching - self.stroke_pairs:
                flags.add("new_dwell_contact")
        self.previous = touching

    def end(self, m, d, phase, flags):
        if phase == "release":
            if self.quiet < 30:
                flags.add("unsettled")
            self.stroke_tick = 0
            self.stroke_pairs.clear()
            self.successor = Objects.read(d, self.destination)
            self.achieved = d.qpos[:13].copy()
            self.releases.append(
                {
                    "quiet_ms": self.quiet,
                    "qpos": d.qpos.tolist(),
                    "qvel": d.qvel.tolist(),
                }
            )

    def finish(self, m, d, isolated, flags):
        q = d.qpos[13:20]
        self.gap = float(FRONT - q[0] - extent(q, self.scene))
        if not isolated and self.gap <= 0:
            flags.add("incomplete")
        if not np.isfinite(d.qvel).all():
            flags.add("simulation")


def execute(m, s, plan, initial=None, *, destination=None):
    monitor = Monitor(s, initial, destination)
    if initial is not None and kernel_enabled("stroke"):
        from .vamp.stroke import run_isolated

        result = run_isolated(m, s, plan, monitor)
    else:
        result, _ = run(m, s, plan, sweep_only=initial is not None, monitor=monitor)
    if result["peak_closing"] > 0.110:
        result["flags"].append("closing_speed")
        result["ok"] = False
    result.update(steps=monitor.steps, releases=monitor.releases, gap_m=monitor.gap)
    return result, monitor
