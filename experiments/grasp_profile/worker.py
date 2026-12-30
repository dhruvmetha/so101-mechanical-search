"""Profile unchanged lazy searches, including nested substage timings."""

import ctypes as ct
import sys
from functools import wraps
from pathlib import Path
from time import perf_counter

from experiments.lazy_profile.worker import Stages, measure
from shelf_search.robots.kuka import routes, vamp
from shelf_search.robots.so101.runtime import (
    carry,
    grasp,
    so101_vamp,
    stroke,
    vamp_plan,
)


class Audit(Stages):
    def install(self):
        super().install()
        if self.robot == "so101":
            self.wrap(grasp, "solve_pitch", "pitch_ik")
            self.wrap(grasp, "held_transform", "transform")
            self.wrap(grasp, "plan", "variant")
            self.wrap(stroke, "_route_from_actual_state", "exit_route")
            self.wrap(stroke, "pose_arm", "pose_arm")
            from shelf_search.robots.so101.runtime import replay
            from shelf_search.robots.so101.runtime.common import ngr

            self.observe(ngr, "retrieval_corridor", "corridor")
            self.wrap(replay, "rank", "successor_score")
            self.observe(stroke.retrieval_check, "restore", "restore")
            self.observe(stroke.retrieval_check, "snapshot", "snapshot")
            self.wrap(stroke.release, "reverse", "reverse")
            self.wrap(carry, "_native_plan", "closed_route")
            self.wrap(carry, "check", "pull_validation")
            self.route(carry, "pull")
            self.route(vamp_plan, "open")
        else:
            self.observe(routes.Posture, "stroke", "construct")
            self.observe(routes.Checks, "_packed", "dense")
            self.observe(routes.Checks, "route", "route")
            self.observe(routes.Checks, "check", "single_check")
            self.route(vamp, "vamp")
        lib = (so101_vamp if self.robot == "so101" else vamp)._library()
        self.stats = getattr(lib, "shelf_simd_stats_v1", None)
        if self.stats:
            self.stats.argtypes = [ct.POINTER(ct.c_size_t)]
            self.stats.restype = None
            self.start_stats = self.read_simd()

    def read_simd(self):
        out = (ct.c_size_t * 2)()
        self.stats(out)
        return tuple(out)

    def finish(self):
        if not self.finished and self.stats:
            for k, x, y in zip(
                ("simd_lanes", "simd_clear"), self.start_stats, self.read_simd()
            ):
                self.counts[k] = y - x
        super().finish()

    def route(self, module, kind):
        original = module.solve

        @wraps(original)
        def timed(*args, **kwargs):
            if self.finished:
                return original(*args, **kwargs)
            t = perf_counter()
            path, log = original(*args, **kwargs)
            dt = perf_counter() - t
            phase = "nominal" if self.checks is None else "live"
            category = (
                "repair"
                if log["iterations"]
                else ("direct" if path is not None else "refusal")
            )
            key = f"{phase}_{kind}_{category}"
            self.counts[key] += 1
            self.seconds[key] += dt
            self.counts[key + "_checks"] += log["checks"]
            return path, log

        module.solve = timed


if __name__ == "__main__":
    measure(
        int(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        sys.argv[4],
        stages=Audit,
        lazy_control=True,
    )
