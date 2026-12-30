"""Low straight sweeps and exact clean retrieval checks for the pinned SO-101 model."""

from collections import defaultdict
import math

from unittest.mock import patch

import mujoco
import numpy as np
from shelf_search.robots.so101.runtime.common import measures, retrieval_check
from shelf_search.robots.so101.runtime.skills import sweep
from shelf_search.robots.so101.runtime.so101sim import ik, side_primitives, units
from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET, TOPPLE_DEG

from shelf_search.robots.so101.runtime.commands import StrokeControl

GRAY, RED_GRAY, RED, SHELF, WALL = 1, 2, 4, 8, 16


def rear_extent(radius, half_height, axis_x):
    return half_height * abs(axis_x) + radius * math.sqrt(max(0.0, 1.0 - axis_x**2))


def clearance(env):
    inner = env.env
    adr = inner._qadr[TARGET]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, env.data.qpos[adr + 3 : adr + 7])
    radius, half_height = env.model.geom_size[inner._geom[TARGET], :2]
    return float(
        inner.layout.front_x
        - env.data.qpos[adr]
        - rear_extent(radius, half_height, rotation[2])
    )


def stroke_frames(env, plan, *, bridged=None):
    """Identify the two identical end-hold commands, then locate start in the slow segment."""
    trail = plan.trajectory
    if bridged is None:
        bridged = side_primitives.bridge(env.model, env.geo, env.env.joint_state, trail)
    bridge = len(bridged) - len(trail)
    repeats = np.flatnonzero(np.all(trail[1:] == trail[:-1], axis=1))
    points = sweep._jaw_midpoints(env.model, np.deg2rad(trail[:, :5].astype(float)))
    end = min(
        (i for i in repeats if i + 1 in repeats),
        key=lambda i: np.linalg.norm(points[i, :2] - plan.end_xy_m),
    )
    last = end + sweep.END_HOLD_FRAMES
    slow = last - plan.slow_frames
    if slow < 0 or np.linalg.norm(points[end, :2] - plan.end_xy_m) > 0.002:
        raise ValueError("Sweep end hold not identified")
    start = slow + np.argmin(
        np.linalg.norm(points[slow : last + 1, :2] - plan.start_xy_m, axis=1)
    )
    return bridge + start + 1, bridge + last + 1


def release_violation(previous, current):
    """During backoff only continuous contact with the same pairs is allowed."""
    return not current.issubset(previous)


class Monitor:
    """Apply joint targets and observe every physics step, including interpolated strokes."""

    def __init__(self, env, *, stroke_control=StrokeControl.HOLD):
        self.stroke_control = StrokeControl(stroke_control)
        self.backoff = False
        self.release_start = None
        self.env = env
        self.inner = inner = env.env
        model = env.model
        tags = np.zeros((model.ngeom, model.ngeom), dtype=np.uint8)
        red = inner._geom[TARGET]
        arm = list(inner._arm_ids)
        for gray in inner._cyl_geoms - {red}:
            tags[arm, gray] = GRAY
            tags[red, gray] = RED_GRAY
        tags[arm, red] = RED
        tags[np.ix_(arm, list(inner._shelf_ids))] = SHELF
        walls = [model.geom(n).id for n in measures.WALL_GEOMS]
        tags[np.ix_(list(inner._cyl_geoms), walls)] = WALL
        self.tags = tags | tags.T
        self.q = np.array([inner._qadr[n] for n in inner.cyls]) + 4
        self.v = np.array([inner._dofadr[n] for n in inner.cyls])[:, None] + np.arange(
            3
        )
        self.tips = [model.geom(g).id for g in ik.JAW_TIP_GEOMS]
        self.force = np.zeros(6)
        self.reset()

    def reset(self):
        self.phase = "pick"
        self.bits = defaultdict(int)
        self.peak = self.jam = self.velocity2 = self.sin2 = 0.0
        self.speeds = defaultdict(list)
        self.last_tip = None
        self.first_object = None
        self.first_phase = None
        self.backoff_hit = self.backoff_violation = False
        self.release_pairs = None

    @property
    def tilt(self):
        return math.degrees(2 * math.asin(min(1.0, math.sqrt(self.sin2))))

    def _sweep_sample(self, geom, kinds, mask, phase):
        data = self.env.data
        self.velocity2 = max(
            self.velocity2, float(np.max(np.sum(data.qvel[self.v] ** 2, axis=1)))
        )
        i, j = self.tips
        tip = (data.geom_xpos[i] + data.geom_xpos[j]) * 0.5
        if mask & (GRAY | RED) and self.last_tip is not None:
            self.speeds[phase].append(
                float(np.linalg.norm(tip - self.last_tip)) / self.env.model.opt.timestep
            )
        self.last_tip = tip
        forces, walls = {}, set()
        for index, kind in enumerate(kinds):
            mujoco.mj_contactForce(self.env.model, data, index, self.force)
            f = float(self.force[0])
            self.peak = max(self.peak, f)
            if kind & (GRAY | RED | WALL):
                a, b = geom[index]
                obj = a if a in self.inner._cyl_geoms else b
                if kind & WALL:
                    walls.add(obj)
                else:
                    if self.first_object is None:
                        self.first_object = self.env.model.geom(obj).name
                        self.first_phase = phase
                    forces[obj] = forces.get(obj, 0.0) + f
        for obj, f in forces.items():
            self.peak = max(self.peak, f)
            if obj in walls:
                self.jam = max(self.jam, f)

    def _cylinder_pairs(self):
        return {
            tuple(sorted(pair))
            for pair in self.env.data.contact.geom
            if self.tags[tuple(pair)] & (RED | GRAY)
        }

    def apply(self, action):
        inner, data = self.inner, self.env.data
        target = units.to_rad(
            np.clip(action, inner.action_space.low, inner.action_space.high),
            inner._gripper_range,
        )
        inner._hit = None
        phase = self.phase
        if phase == "sweep":
            phase = (
                "entry"
                if inner._steps < self.first
                else "exit"
                if inner._steps >= self.last
                else "stroke"
            )
        steps = inner._n_substeps
        # Ramp from the preceding command, never from a contact-deflected joint pose.
        # Keep the original clock and reach the exact waypoint on the last substep.
        ramp = phase == "stroke" and self.stroke_control == StrokeControl.LINEAR
        if ramp:
            start = data.ctrl.copy()
            delta = target - start
        else:
            data.ctrl[:] = target
        releasing = self.backoff and phase == "stroke" and inner._steps == self.last - 1
        disengaging = (
            phase == "stroke"
            and self.release_start is not None
            and inner._steps >= self.release_start
        )
        if releasing:
            previous = self._cylinder_pairs()
        for k in range(1, steps + 1):
            if ramp:
                data.ctrl[:] = target if k == steps else start + delta * (k / steps)
            mujoco.mj_step(self.env.model, data)
            if disengaging:
                # mj_step reports contacts at the beginning of this substep.
                # Only the same continuous contacts may persist through separation.
                current = self._cylinder_pairs()
                if self.release_pairs is not None:
                    self.backoff_violation |= release_violation(
                        self.release_pairs, current
                    )
                self.release_pairs = current
            if releasing:
                current = self._cylinder_pairs()
                self.backoff_hit |= bool(current)
                self.backoff_violation |= release_violation(previous, current)
                previous = current
            geom = data.contact.geom
            kinds = self.tags[geom[:, 0], geom[:, 1]]
            mask = int(np.bitwise_or.reduce(kinds, initial=0))
            self.bits[phase] |= mask
            if mask & SHELF and inner._hit is None:
                inner._hit = inner.arm_hit()
            # For a unit quaternion, sin(tilt/2)^2 = qx^2 + qy^2.
            q = data.qpos
            self.sin2 = max(
                self.sin2, float((q[self.q] ** 2 + q[self.q + 1] ** 2).max())
            )
            if self.phase == "sweep":
                self._sweep_sample(geom, kinds, mask, phase)


class Evaluator:
    """A scene-local memo of physical outcomes. Each policy pays the full logical cost."""

    def __init__(self, env, *, monitor=None, frozen_sweep=None):
        self.env = env
        self.frozen_sweep = frozen_sweep
        self.cache = {}
        self.log = (monitor or Monitor)(env)
        self.apply = self.log.apply

    def __call__(self, step):
        key = None if step is None else (tuple(step.start_xy), tuple(step.end_xy))
        if key not in self.cache:
            with (
                patch.object(self.env.env, "_apply", self.apply),
                patch.object(self.env, "on_frame", None),
                retrieval_check.simulation_copy(self.env),
            ):
                self.cache[key] = self._evaluate_step(key, step)
        return {
            **self.cache[key],
            "target": step.cylinder if step else None,
            "fallback": bool(getattr(step, "fallback", False)),
        }

    def _evaluate_step(self, key, step):
        return self._run(key)

    def _run(self, key):
        env, log = self.env, self.log
        log.reset()
        out = dict(
            cost=0,
            clean=False,
            strict=False,
            isolated=False,
            full=False,
            toppled=False,
            stroke_hit=False,
            exit_hit=False,
            entry_hit=False,
            sweep_arm_red=False,
        )

        def finish(stage, reason=None):
            return dict(
                out,
                stage=stage,
                reason=reason,
                peak_tilt_deg=round(log.tilt, 5),
                toppled=bool(log.tilt > TOPPLE_DEG or "toppled" in str(reason)),
            )

        if key:
            out.update(start=key[0], end=key[1])
            if self.frozen_sweep is None:
                plan = sweep.sweep_between(env, *key)
            else:
                plan, log.first, log.last = self.frozen_sweep
            if plan.refused:
                return finish("refused", plan.refused)
            if self.frozen_sweep is None:
                log.first, log.last = stroke_frames(env, plan)
            log.phase = "sweep"
            info = sweep.execute(env, plan)
            if info["refused"]:
                return finish("refused", info["refused"])
            out.update(
                cost=1,
                height_m=plan.height_m,
                frames=info["frames"],
                first_object=log.first_object,
                first_phase=log.first_phase,
                peak_force_n=round(log.peak, 4),
                wall_force_n=round(log.jam, 4),
                sweep_arm_red=any(
                    log.bits[p] & RED for p in ("entry", "stroke", "exit")
                ),
            )
            for phase in ("entry", "stroke", "exit"):
                out[phase + "_hit"] = bool(log.bits[phase] & (GRAY | RED))
                speeds = log.speeds[phase]
                out[phase + "_contact_median_mm_s"] = (
                    round(float(np.median(speeds)) * 1000, 3) if speeds else None
                )
            if log.release_start is not None and log.backoff_violation:
                return finish("sweep", "separation_contact")
            if log.backoff:
                out.update(
                    backoff=True,
                    backoff_hit=log.backoff_hit,
                    backoff_violation=log.backoff_violation,
                )
                if log.backoff_violation:
                    return finish("sweep", "backoff_contact")
            if info["failure"]:
                return finish("sweep", info["failure"])
            if measures.is_blowup(log.peak, math.sqrt(log.velocity2)):
                return finish("glitch")
            if log.tilt > TOPPLE_DEG:
                return finish("sweep", "toppled")
            if measures.is_wall_jam(log.jam, None):
                return finish("jam")

        log.phase = "pick"
        out["cost"] += 1
        xy = env.env.cylinder_pose(TARGET)["pos"][:2].copy()
        _, _, term, _, pick = env.step(("pick", xy, 0.0))
        out.update(
            held_pick=bool(env.env.held(TARGET)),
            pick_arm_gray=bool(log.bits["pick"] & GRAY),
            pick_red_gray=bool(log.bits["pick"] & RED_GRAY),
            red_xy=xy.tolist(),
        )
        if term or pick["refused"]:
            return finish("pick", pick["failure"] or pick["refused"])
        log.phase = "pull"
        _, _, _, _, pull = env.step(("pull", np.zeros(2), 0.0))
        gap = clearance(env)
        out.update(
            held_end=bool(env.env.held(TARGET)),
            gap_mm=round(1000 * gap, 5),
            pull_arm_gray=bool(log.bits["pull"] & GRAY),
            pull_red_gray=bool(log.bits["pull"] & RED_GRAY),
            simulator_success=bool(pull["is_success"]),
        )
        if not out["held_pick"]:
            return finish("bad grasp", pull["failure"] or pull["refused"])
        if not out["simulator_success"] or not out["held_end"]:
            return finish("pull", pull["failure"] or pull["refused"])
        if gap <= 0:
            return finish("incomplete extraction")
        if log.tilt > TOPPLE_DEG:
            return finish("retrieval", "toppled")
        out["full"] = True
        for phase in ("pick", "pull"):
            if log.bits[phase] & (GRAY | RED_GRAY):
                return finish(phase + " gray contact")
        out["clean"] = True
        out["strict"] = not out["entry_hit"] and out["stroke_hit"]
        out["isolated"] = (
            out["strict"] and not out["exit_hit"] and not out["sweep_arm_red"]
        )
        return finish("clean")
