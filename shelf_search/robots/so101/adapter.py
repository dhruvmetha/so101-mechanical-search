"""Adapt the calibrated SO-101 runtime to shelf search. One environment per process."""

import mujoco
import numpy as np
from ..workspace import SearchStorage
from contextlib import contextmanager
from ...envs.shelf import Geometry
import hashlib

from unittest.mock import patch

from shelf_search.robots.so101.runtime import fixture
from shelf_search.robots.so101.runtime import dependency
from shelf_search.robots.so101.runtime import feedback
from shelf_search.robots.so101.runtime import grasp_graph
from shelf_search.robots.so101.runtime import land_samples
from shelf_search.robots.so101.runtime import replay
from shelf_search.robots.so101.runtime import proposals
from shelf_search.robots.so101.runtime import ranking
from shelf_search.robots.so101.runtime import displacement
from shelf_search.robots.so101.runtime import wall
from shelf_search.robots.so101.runtime.common import ngr, retrieval_check
from shelf_search.robots.so101.runtime.grasp_clearance import dependencies
from shelf_search.robots.so101.runtime.land_rank import score
from shelf_search.robots.so101.runtime.phis_first import (
    _cbs_candidates,
    _phis_candidates,
)
from shelf_search.robots.so101.runtime.headings import all_headings
from shelf_search.robots.so101.runtime.retrieval import multi_grasp
from shelf_search.robots.so101.runtime.stroke import StrokeEvaluator
from ...actions import Edge, DrawExhausted
from ...envs.fixtures import layout
from shelf_search.robots.so101.runtime.skills import sweep

from shelf_search.robots.so101.runtime.so101_vamp import kernel_enabled
from shelf_search.robots.so101.runtime.so101sim.primitives import Unreachable


class SO101:
    retrieve = staticmethod(multi_grasp)

    def __init__(self, slot, *, retrieval=None, min_clearance_m=None, lazy=False, parked=False):
        self.lazy = lazy
        if retrieval is not None:
            from .runtime.selection import Policy

            self.retrieve = Policy(retrieval, min_clearance_m)
        self.scene = layout("so101", slot)
        self.env, zone = fixture.setup_sweep(
            cylinders=None if parked else self.scene["positions"]
        )
        fixture.place_checked(self.env, zone, self.scene)
        self.root = retrieval_check.snapshot(self.env)
        model = self.env.model
        self.storage = SearchStorage(lambda: mujoco.MjData(model))
        self.meta = {
            "robot": "so101",
            "cylinder_model": "parked" if parked else "active",
            "slot": slot,
            "blockers": len(self.scene["blocker_names"]),
            "panel": self.scene["group"],
            "xy": self.scene["positions"],
        }

        if retrieval is not None:
            self.meta.update(retrieval=retrieval, min_clearance_m=min_clearance_m)

    def direct(self):
        slot = self.scene["slot"]
        return self.retrieve(self.env, slot, grid_seed=27000 + slot)

    def close(self):
        self.env.close()

    def fingerprint(self, state):
        h = hashlib.sha256()
        d = state.data
        for a in (d.qpos, d.qvel, d.ctrl, d.qacc_warmstart, d.act, [d.time]):
            h.update(np.asarray(a).tobytes())
        return h.hexdigest()

    def restore(self, state):
        retrieval_check.restore(self.env, state)

    def node(self, state):
        retrieval_check.restore(self.env, state)
        return Node(self, state)

    def replay(self, plan, path):
        retrieval_check.restore(self.env, self.root)
        frames = 0
        frame = self.env._frame

        def count(row, *args, **kwargs):
            nonlocal frames
            frames += 1
            return frame(row, *args, **kwargs)

        with patch.object(self.env, "_frame", count):
            ok, flags = replay.replay(self.env, plan, path)
        return {
            "ok": ok,
            "flags": flags,
            "frames": frames,
            "steps": frames * self.env.env._n_substeps,
        }


class Node:
    capture_terminal = False

    def __init__(self, robot, state):
        self.state = state
        self.robot, self.env = robot, robot.env
        inner = self.env.env
        l = inner.layout
        self.floor = (l.front_x, l.back_x, -l.half_width, l.half_width)
        self.positions = {
            n: tuple(inner.cylinder_pose(n)["pos"][:2]) for n in inner.cyls
        }
        self.blockers = ngr.blockers(self.env, ngr.retrieval_corridor(self.env))
        self.metrics = {"blockers": self.blockers, "redraws": 0}
        self.screen = None
        if robot.lazy:
            from .screen import screen

            self.screen = screen(self)
        elif not kernel_enabled("sample"):
            self.sample_bank = None
        self.slot = robot.scene["slot"]

    def generate(self, label):
        retrieval_check.restore(self.env, self.state)
        with all_headings():
            if label.startswith("phis_") and label != "phis_paper":
                return [
                    s
                    for s in _phis_candidates(self.env)
                    if label == "phis_fallback" or not s.fallback
                ]
            if label == "group_cbs":
                return _cbs_candidates(self.env)
            return list(proposals.generate(self.env)[label])

    def sample(self, label, rng, optimizer):
        retrieval_check.restore(self.env, self.state)
        with all_headings():
            return self._sample(label, rng, optimizer)

    def sample_bank(self, cfg, size):
        from .runtime.so101_vamp.sampling import bank

        retrieval_check.restore(self.env, self.state)
        with all_headings():
            if self.screen is not None:
                return self.screen.bank(cfg, self.robot.storage.bank(size))
            return bank(self, cfg, size)

    def _sample(self, label, rng, optimizer):
        if self.screen is not None and optimizer is None:
            return self.screen.sample(label, rng)
        for _ in range(500):
            try:
                if optimizer:
                    optimizer.rng = rng
                    step = land_samples.Step("cem", *optimizer.draw())
                else:
                    step = land_samples.draw(self.env, label, self.blockers, rng)
                if self.screen is not None:
                    if self.screen.accepts(step.start_xy, step.end_xy):
                        return step
                elif not sweep.sweep_between(
                    self.env, step.start_xy, step.end_xy
                ).refused:
                    return step
            except Unreachable:
                pass
            self.metrics["redraws"] += 1
        raise DrawExhausted("SO-101 draw exhausted")

    def wall(self, blockers, previous):
        row = {
            "positions": self.positions,
            "blocker_names": blockers,
            "methods": {"phis_first": {"attempts": previous}},
        }
        return wall.candidates(row, self.env.geo.pan_xy, allow_outward=True)

    @contextmanager
    def geometry(self):
        from .runtime.common import cbs, ph_sweep, push_from_path

        with retrieval_check.simulation_copy(self.env), all_headings():
            retrieval_check.restore(self.env, self.state)
            yield Geometry(
                self.env,
                ngr.retrieval_corridor(self.env),
                ph_sweep,
                cbs,
                push_from_path,
            )

    def dependencies(self):
        retrieval_check.restore(self.env, self.state)
        return dependencies(self.env, self.slot)

    def feedback(self, steps, mode):
        return feedback.order(
            self.positions, self.blockers, [(s.start_xy, s.end_xy) for s in steps], mode
        )

    def order(self, mode, steps, paths):
        retrieval_check.restore(self.env, self.state)
        args = self.positions, self.blockers
        pairs = [(s.start_xy, s.end_xy) for s in steps]
        if mode in ("aware", "geometry", "sinks_geo") and kernel_enabled("rank"):
            from .runtime.so101_vamp.ranking import order

            ids = order(*args, pairs, paths if mode == "aware" else [], buffers=self.robot.storage.ranking)
            if mode != "sinks_geo":
                return ids
        elif mode == "aware":
            row = {"positions": self.positions, "blocker_names": self.blockers}
            return ranking.rank(row, paths, dict(enumerate(pairs)))
        elif mode in ("access", "chain", "predict"):
            return {
                "access": dependency.access_order,
                "chain": dependency.chain_order,
                "predict": displacement.order,
            }[mode](*args, pairs)
        else:
            ids = list(range(len(pairs)))
            if mode in ("geometry", "sinks_geo"):
                ids.sort(key=lambda j: score(*args, *pairs[j]), reverse=True)
        if mode.startswith("sinks"):
            graph = grasp_graph.build(self.positions, self.env)
            return [
                ids[i]
                for i in grasp_graph.sink_order(graph, *args, [pairs[j] for j in ids])
            ]
        return ids

    def attempt(self, step, measure=False):
        retrieval_check.restore(self.env, self.state)
        with all_headings():
            evaluator = StrokeEvaluator(
                self.env,
                slot=self.slot,
                retrieval=self.robot.retrieve,
                disengage=True,
                retain_prefix=True,
                margins=False,
                storage=self.robot.storage,
            )
            evaluator.measure = measure
            evaluator.capture_terminal = self.capture_terminal
            a = evaluator(step)
            if self.capture_terminal and a["isolated"]:
                self.post_stroke = evaluator.post_stroke
        info = {k: v for k, v in a.items() if not k.startswith("_")}
        info.update(
            clearance_m=evaluator.distance,
            steps=a.get("frames", 0) * self.env.env._n_substeps,
        )
        if a["isolated"]:
            cmd = a["_commands"]
            return Edge(
                1, "goal", (a["_prefix"], (cmd.pick, cmd.pull)), goal=True, info=info
            )
        if "_successor" in a:
            state = a["_successor"]
            return Edge(
                1,
                a["stage"],
                (a["_prefix"], None),
                state,
                replay.rank(self.env, state),
                info=info,
            )
        return Edge(a["cost"], a["stage"], info=info)

    def historical(self, label, rng):
        from shelf_search.robots.so101.runtime.common import heuristic_sweep as h
        from ...actions import Action

        retrieval_check.restore(self.env, self.state)
        with all_headings():
            if label == "heuristic":
                steps = h.heuristic_candidates(
                    self.env, ngr.retrieval_corridor(self.env), self.blockers, rng
                )
                return [
                    Action(" ".join(s.cylinders), s.start_xy, s.end_xy) for s in steps
                ]
            if label == "random":
                floor = h.reachable_floor(self.env.env.layout)
                return [
                    Action("", tuple(a), tuple(b))
                    for a, b, _ in (h.random_points(rng, floor) for _ in range(200))
                ]
            raise ValueError(label)
