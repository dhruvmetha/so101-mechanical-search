"""KUKA bindings for shared online search, one private state per node."""

import hashlib
import io
import zlib
from contextlib import contextmanager
from time import perf_counter

import mujoco as mj
import numpy as np

from ...actions import Edge
from ...envs.fixtures import layout as read_layout
from ...envs.shelf import Geometry
from ..workspace import SearchStorage
from .candidates import Candidates
from .dynamics import Objects, execute
from .model import Refusal, Scene, build
from .reuse import GraspReuse
from .routes import Checks, Posture, grasps, joints
from .vamp import accelerated


def freeze_sequence(plan):
    archive = io.BytesIO()
    np.savez_compressed(
        archive, **{f"{i}_{phase}": rows for i, (phase, rows) in enumerate(plan)}
    )
    with np.load(io.BytesIO(archive.getvalue()), allow_pickle=False) as data:
        return [
            (key.split("_", 1)[1], data[key]) for key in data.files
        ], archive.getvalue()


SCENES = {
    "kuka02": Scene(),
    "kuka_wide": Scene(
        width=0.60, depth=0.25, opening=0.23, diameter=0.070, height=0.120
    ),
}


class Kuka:
    def __init__(self, slot, posture=None, *, fixture="kuka02"):
        layout = read_layout("kuka_iiwa14_robotiq3f", slot, fixture=fixture)
        self.xy = np.array(layout["xy"])
        self.s, self.p = SCENES[fixture], posture or Posture()
        self.m = build(self.s, self.xy)
        self.reuse = GraspReuse() if accelerated() else None
        self.root = Objects.read(mj.MjData(self.m))
        self.storage = SearchStorage(self.root.empty_like)
        self.meta = {
            "robot": "kuka_iiwa14_robotiq3f",
            "slot": slot,
            "blockers": layout["blockers"],
            "panel": layout["panel"],
            "xy": layout["xy"],
            "posture": vars(self.p),
        }
        if not (
            layout["slot"] == slot and layout["red_only"] and layout["direct_flags"]
        ):
            raise ValueError(f"layout is not an eligible {fixture} scene")

    def fingerprint(self, state):
        h = hashlib.sha256()
        for a in (state.pose, state.velocity, state.warmstart):
            h.update(np.asarray(a).tobytes())
        return h.hexdigest()

    def restore(self, state):
        """Each KUKA node constructs fresh MuJoCo data from its own object state."""

    def node(self, state):
        return KukaNode(self, state)

    def replay(self, plan, path):
        actions = [phase for stroke in plan for phase in stroke]
        frozen, archive = freeze_sequence(actions)
        path.write_bytes(archive)
        result, _ = execute(build(self.s, self.xy), self.s, frozen)
        if len(result["stroke_hits"]) != len(plan):
            raise ValueError("missing stroke")
        return result


class KukaNode:
    def __init__(self, robot, state):
        self.robot = robot
        self.state = state
        self.c = Candidates(robot.m, robot.s, state, robot.p)
        self.c.storage = robot.storage
        self.positions = self.c.positions
        self.blockers = self.c.blockers
        self.floor = self.c.floor
        self.metrics = vars(self.c.metrics)
        self.metrics.update(tip=self.c.tip, span=self.c.span, blockers=self.blockers)
        self.generate = self.c.generate
        self.historical = self.c.historical
        self.sample = self.c.sample
        self.sample_bank = self.c.sample_bank
        self.wall = self.c.wall
        from .ranking import Ranking

        ranking = Ranking(self.c)
        self.order = ranking.order
        self.feedback = ranking.feedback

    @contextmanager
    def geometry(self):
        from .bindings import bind_push_from_path

        paths = bind_push_from_path(
            **self.c.common, contextmanager=contextmanager, SHORTCUT_STEP_M=0.005
        )
        yield Geometry(
            self.c.env, self.c.corridor, self.c.src.ph, self.c.src.solver, paths
        )

    def dependencies(self):
        from .geometry import dependencies

        result = list(dependencies(self.c, self.robot.reuse))
        self.metrics["dependencies"] = [
            {k: v for k, v in p.items() if k != "footprint"} for p in result
        ]
        return result

    def attempt(self, step, measure=False):
        r, c = self.robot, self.c
        a, b = np.asarray(step.start_xy), np.asarray(step.end_xy)
        seed = zlib.crc32(np.array([a, b], dtype="<f8").tobytes(), r.meta["slot"])
        probe = Checks(r.m, r.s, self.state, seed)
        info = {"repairs": probe.log, "flags": [], "steps": 0}
        try:
            info["screen"] = "empty_start"
            start = joints(r.p.pose(a))
            probe.check(start, "start", empty=True)
            info["screen"] = "clutter_start"
            probe.check(start, "start")
            info["screen"] = "stroke_fixture"
            entry, push, leave = r.p.stroke(a, b)
            # Sweep grays move under physics. The fixed fixture never moves.
            probe.fixture_path(push[0][1])
            info["screen"] = "entry"
            entry = probe.entry(entry)
        except Refusal as ex:
            return Edge(
                0, "entry", info=dict(info, reason=str(ex), checks=probe.samples)
            )
        began = perf_counter()
        result, mon = execute(r.m, r.s, push, self.state, destination=r.storage.snapshot())
        info["stroke_s"] = perf_counter() - began
        self.post_stroke = mon.successor
        successor = mon.successor
        after = Checks(r.m, r.s, successor, seed)
        after.log = probe.log
        info.update(
            steps=result["steps"],
            flags=result["flags"],
            stroke_hit=result["stroke_hits"][0],
            stroke_complete="simulation" not in result["flags"],
            entry_hit=False,
            exit_hit=False,
            sweep_arm_red="target_contact" in result["flags"],
            tilt=result["tilt"],
            contacts=result["contacts"],
            quiet=mon.quiet,
            checks=probe.samples,
        )
        if measure:
            from .geometry import clearance

            info["clearance_m"] = clearance(after, successor)
        if not result["ok"]:
            return Edge(1, "sweep", info=info)
        try:
            leave = after.leave(leave, mon.achieved)
        except Refusal as ex:
            return Edge(
                1,
                "withdrawal",
                info=dict(
                    info,
                    reason=str(ex),
                    exit_hit=True,
                    checks=probe.samples + after.samples,
                ),
            )
        prefix = entry + push + leave
        info["grasp_rejects"] = []
        stage = "grasp_blocked"
        try:
            bank = r.reuse.grasps if r.reuse is not None else grasps
            for name, plan in bank(r.s, successor.xy):
                try:
                    cmd = after.grasp(plan)
                except Refusal as ex:
                    info["grasp_rejects"].append([name, str(ex)])
                    if name == "original" and str(ex).split("/")[0] in (
                        "lift",
                        "pull",
                        "finish",
                        "payload_low",
                        "payload_tilt",
                    ):
                        stage = "carry_blocked"
                        break
                else:
                    return Edge(
                        1,
                        "goal",
                        prefix + cmd,
                        goal=True,
                        info=dict(
                            info, grasp=name, checks=probe.samples + after.samples
                        ),
                    )
        except Refusal as ex:
            info["grasp_rejects"].append(["ik", str(ex)])
        rank = sum(max(0, c.corridor.overlap_m(x, r.s.r)) for x in successor.xy[1:])
        return Edge(
            1,
            stage,
            prefix,
            successor,
            rank,
            info=dict(info, rank=rank, checks=probe.samples + after.samples),
        )
