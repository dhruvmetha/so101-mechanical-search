"""Forward simulate only the low straight stroke. Freeze full commands on acceptance."""

import dataclasses
import math
import time
import zlib
from functools import partial
from unittest.mock import patch

import mujoco
import numpy as np

from shelf_search.robots.so101.runtime import entry, release, scoring, so101_vamp
from shelf_search.robots.so101.runtime.commands import StrokeControl, SweepCommands
from shelf_search.robots.so101.runtime.common import measures, retrieval_check
from shelf_search.robots.so101.runtime.common.sweep_handoff import SweepPlanHandoff
from shelf_search.robots.so101.runtime.monitor import Trace
from shelf_search.robots.so101.runtime.motion import _route_from_actual_state
from shelf_search.robots.so101.runtime.seeding import endpoint_seed
from shelf_search.robots.so101.runtime.skills import sweep
from shelf_search.robots.so101.runtime.so101sim import rest, units
from shelf_search.robots.so101.runtime.so101sim import side_primitives as sp
from shelf_search.robots.so101.runtime.so101sim.shelf import TOPPLE_DEG


def pose_arm(env, row):
    """Set a geometrically reached configuration without advancing time or objects."""
    inner = env.env
    joints = [env.model.joint(n).id for n in units.JOINT_NAMES]
    dofs = env.model.jnt_dofadr[joints]
    q = units.to_rad(row, inner._gripper_range)
    env.data.qpos[inner._qpos_adr] = q
    env.data.qvel[dofs] = 0.0
    env.data.qacc_warmstart[dofs] = 0.0
    env.data.ctrl[:] = q
    env._last_grip = float(row[5])
    mujoco.mj_forward(env.model, env.data)


def forbidden_step(*args, **kw):
    raise AssertionError("Search attempted a non-stroke primitive")


class StrokeEvaluator(scoring.Evaluator):
    def __init__(
        self,
        env,
        *,
        slot=None,
        retrieval=None,
        stroke_control=StrokeControl.LINEAR,
        check_release=False,
        plan_backoff=False,
        settle=False,
        disengage=False,
        margins=True,
        retain_prefix=False,
        storage=None,
    ):
        from shelf_search.robots.so101.runtime import approach

        super().__init__(env, monitor=partial(Trace, stroke_control=stroke_control))
        self.storage = storage
        self.slot = slot
        self.retrieval = retrieval or approach.plan
        self.disengage = disengage
        self.margins = disengage and margins
        self.retain_prefix = retain_prefix
        if retain_prefix and not disengage:
            raise ValueError("Intermediate states require a disengaged hand")
        if disengage and self.log.stroke_control != StrokeControl.LINEAR:
            raise ValueError("Disengagement requires interpolated stroke commands")
        settle = settle or disengage
        self.settle = settle
        self.check_release = check_release or plan_backoff or settle
        if settle and plan_backoff:
            raise ValueError("Endpoint settling requires a stationary final command")
        self.plan_backoff = plan_backoff
        if plan_backoff and self.log.stroke_control != StrokeControl.LINEAR:
            raise ValueError("Planned backoff requires interpolated control")
        self.sweep_screen_cpu = self.distance = None
        self.clearance_cpu = 0.0
        self.measure = self.capture_terminal = False
        self.started = time.process_time()

    def _evaluate_step(self, key, step):
        handoff = getattr(step, "sweep_handoff", None)
        plan = (
            handoff.take(self.env, *key, sweep)
            if isinstance(handoff, SweepPlanHandoff)
            else None
        )
        return self._run(key, plan=plan)

    def _run(self, key, *, plan=None):
        env, log = self.env, self.log
        log.reset()
        log.backoff = False
        out = {
            "start": key[0],
            "end": key[1],
            "cost": 0,
            "entry_hit": False,
            "exit_hit": False,
            "stroke_hit": False,
            "sweep_arm_red": False,
            "full": False,
            "clean": False,
            "isolated": False,
            "toppled": False,
            "stroke_complete": False,
        }

        def finish(stage, reason=None):
            if log.stroke_control != StrokeControl.HOLD:
                out["stroke_control"] = log.stroke_control.value
            return dict(
                out,
                stage=stage,
                reason=reason,
                peak_tilt_deg=round(log.tilt, 5),
                toppled=bool(log.tilt > TOPPLE_DEG or "toppled" in str(reason)),
            )

        plan = sweep.sweep_between(env, *key) if plan is None else plan
        if plan.refused:
            out["entry_plan"] = {"status": "base_refused"}
            return finish("refused", plan.refused)
        slot = self.slot
        seed = zlib.crc32(np.asarray(key, dtype="<f8").tobytes(), 2600 + slot)
        entry_env = (
            release.geometric_view(env, release.ENTRY_M) if self.margins else env
        )
        plan, out["entry_plan"] = entry.route(
            entry_env, plan, endpoint_seed(slot, key[0])
        )
        if plan.refused:
            return finish("refused", plan.refused)
        full = sp.bridge(env.model, env.geo, env.env.joint_state, plan.trajectory)
        first, last = scoring.stroke_frames(env, plan, bridged=full)
        cut = last - (len(full) - len(plan.trajectory))
        if not (0 < first < last < len(full) and plan.height_m == 0.023):
            raise ValueError("Expected a bounded low stroke at 23 mm")
        out["entry_plan"]["prefix"] = zlib.crc32(
            np.asarray(full[:first], dtype="<f4").tobytes()
        )
        self.sweep_screen_cpu = time.process_time() - self.started
        pose_arm(env, full[first - 1])
        out.update(cost=1, frames=0, stroke_length_m=plan.length_m)
        with patch.object(env, "step", forbidden_step):
            stroke = full[first:last].copy()
            extra = 0
            if self.disengage:
                try:
                    reverse = release.reverse(stroke)
                except release.IncompleteStroke:
                    out.update(cost=0, release_targets=len(stroke))
                    return finish("refused", "release38_no_reverse")
                extra = len(reverse)
                log.release_start = len(stroke)
                stroke = np.vstack((stroke, reverse))
                out["release_frames"] = extra
            began = time.perf_counter()
            rejection = self._stroke(stroke, out)
            out["stroke_s"] = time.perf_counter() - began
            if not rejection and self.capture_terminal:
                self.post_stroke = retrieval_check.snapshot(env)
            if rejection:
                return finish(*rejection)
            before = env.data.time
            tail, commands, rejection = self._withdraw_and_plan(full[last:], seed, out)
            if env.data.time != before:
                raise RuntimeError("Geometric planning advanced physics")
            if rejection and tail is None:
                return finish(*rejection)
            wait = out.get("settle_frames", 0)
            if wait:
                stroke = np.vstack((stroke, np.repeat(stroke[-1:], wait, axis=0)))
            if self.retain_prefix:
                # Keep the entire approved motion, including its initial bridge.
                # The geometric exit already posed the arm at the next standoff.
                out["_prefix"] = (
                    np.vstack((full[:first], stroke, tail)),
                    int(first),
                    int(last),
                    extra,
                    wait,
                )
            if rejection:
                destination = self.storage.snapshot() if self.storage is not None else None
                successor = retrieval_check.snapshot(env, destination)
                successor.inner["_steps"] = 0
                out["_successor"] = successor
                return finish(*rejection)
            pick, pull = commands
            stitched = dataclasses.replace(
                plan,
                trajectory=np.vstack(
                    (plan.trajectory[: cut - (last - first)], stroke, tail)
                ),
            )
            out["_commands"] = SweepCommands(
                stitched,
                first,
                last + extra + wait,
                pick,
                pull,
                log.stroke_control,
                log.backoff,
                wait,
                extra,
            )
            # Only for the old ordering interface. No physical success label
            # or simulated grasp is available in search.
            out["isolated"] = True
            return finish("geometric_accept")

    def _stroke(self, actions, out):
        """Run only the stroke and end hold. Report the first rejection, if any."""
        env, log = self.env, self.log
        start_time = env.data.time
        log.phase = "sweep"
        log.first, log.last = 0, len(actions)
        if (
            so101_vamp.kernel_enabled("stroke")
            and not self.plan_backoff
            and env.on_frame is None
            and env.env._steps == 0
        ):
            from .so101_vamp.stroke import run_isolated

            term, info = run_isolated(log, actions, out, self.settle)
        else:
            term, info = self._python_frames(actions, out)
        out.update(
            stroke_hit=bool(log.bits["stroke"] & (scoring.RED | scoring.GRAY)),
            sweep_arm_red=bool(log.bits["stroke"] & scoring.RED),
            first_phase=log.first_phase,
            first_object=log.first_object,
            peak_force_n=round(log.peak, 4),
            wall_force_n=round(log.jam, 4),
        )
        elapsed = env.data.time - start_time
        expected = out["frames"] * env.env._n_substeps * env.model.opt.timestep
        if abs(elapsed - expected) >= 1e-7 or log.bits["entry"] or log.bits["exit"]:
            raise RuntimeError("Search advanced outside its stroke interval")
        if self.disengage and log.backoff_violation:
            return "stroke_abort", "separation_contact"
        if log.backoff:
            out.update(
                backoff=True,
                backoff_hit=log.backoff_hit,
                backoff_violation=log.backoff_violation,
            )
            if log.backoff_violation:
                return "stroke_abort", "backoff_contact"
        if term:
            return ("stroke_abort", info.get("failure") or "unexpected termination")
        if measures.is_blowup(log.peak, math.sqrt(log.velocity2)):
            return ("stroke_abort", "glitch")
        if log.tilt > TOPPLE_DEG:
            return ("stroke_abort", "toppled")
        if measures.is_wall_jam(log.jam, None):
            return ("stroke_abort", "jam")
        out["stroke_complete"] = True
        if self.measure:
            t = time.process_time()
            self.distance = retrieval_check.min_gray_clearance(env)
            self.clearance_cpu = time.process_time() - t
        if out["sweep_arm_red"]:
            return "stroke_red", None
        if not out["stroke_hit"]:
            return "stroke_miss", None
        if self.settle and not out["settled"]:
            return "stroke_abort", "settle_timeout"
        return None

    def _python_frames(self, actions, out):
        env, log = self.env, self.log
        for i, action in enumerate(actions):
            if (
                self.disengage
                and i == log.release_start
                and not log.bits["stroke"] & scoring.GRAY
            ):
                break
            # Freeze the decision made after the first endpoint hold. Reuse the
            # final hold tick to retrace two slow waypoints (at most ~1.33 mm).
            # No additional simulation frame or later policy decision is needed.
            if (
                self.plan_backoff
                and i == len(actions) - 1
                and len(actions) >= 5
                and self._touching_cylinder()
            ):
                if not np.all(actions[-3:] == actions[-1]):
                    raise ValueError("Backoff requires exactly two endpoint holds")
                log.backoff = True
                actions[-1] = actions[-5]
            term, info = env._frame(action)
            out["frames"] += 1
            if term:
                break
        # The stationary hold cannot turn a missed sweep into a hit. Keep
        # advancing through the same safety monitor and charge every frame.
        if (
            self.settle
            and not term
            and log.bits["stroke"] & scoring.GRAY
            and not (log.bits["stroke"] & scoring.RED)
        ):
            quiet = 0
            for count in range(1, round(rest.REST_SECONDS * rest.FRAME_HZ) + 1):
                log.last += 1
                term, info = env._frame(actions[-1])
                out["frames"] += 1
                quiet = quiet + 1 if env.env.at_rest() else 0
                if (
                    term
                    or quiet >= rest.REST_FRAMES
                    or log.bits["stroke"] & scoring.RED
                ):
                    break
            out.update(settle_frames=count, settled=quiet >= rest.REST_FRAMES)
        return term, info

    def _touching_cylinder(self):
        """Check the first withdrawal state without integrating or mutating it."""
        # mj_step leaves contacts at the previous integration point. The first
        # commanded withdrawal waypoint also misses this boundary state.
        model = self.env.model
        probe = mujoco.MjData(model)
        probe.qpos[:] = self.env.data.qpos
        mujoco.mj_fwdPosition(model, probe)
        g = probe.contact.geom
        tags = self.log.tags[g[:, 0], g[:, 1]]
        return bool(np.any(tags & (scoring.RED | scoring.GRAY)))

    def _withdraw_and_plan(self, original, seed, out):
        """Freeze objects for both withdrawal and retrieval geometry checks."""
        env = self.env
        t = time.process_time()
        if self.check_release and self._touching_cylinder():
            out["withdraw_cpu"] = time.process_time() - t
            out["exit_hit"] = True
            out["exit_plan"] = {"status": "blocked", "reason": "contact_at_release"}
            return None, None, ("withdrawal_blocked", "contact_at_release")
        if self.disengage:
            exit_env = (
                release.geometric_view(env, release.EXIT_M) if self.margins else env
            )
            tail, meta = _route_from_actual_state(exit_env, original, seed, dense=True)
        else:
            tail, meta = _route_from_actual_state(env, original, seed)
        out["withdraw_cpu"] = time.process_time() - t
        out["exit_plan"] = {
            k: v
            for k, v in meta.items()
            if k in ("status", "reason", "collision", "frames")
        }
        if meta["status"] == "fallback":
            out["exit_hit"] = True
            return None, None, ("withdrawal_blocked", meta["reason"])
        pose_arm(env, tail[-1])
        t = time.process_time()
        grasp_env = (
            release.geometric_view(env, release.RETRIEVE_M, retrieval=True)
            if self.margins
            else env
        )
        commands, detail = self.retrieval(grasp_env, seed)
        out["retrieval_cpu"] = time.process_time() - t
        out["retrieval_plan"] = detail
        if commands is None:
            stage = (
                "carry_blocked"
                if "carry" in detail or "carry" in str(detail.get("status"))
                else "grasp_blocked"
            )
            return (
                (tail if self.retain_prefix else None),
                None,
                (stage, detail.get("reason", detail["status"])),
            )
        return tail, commands, None
