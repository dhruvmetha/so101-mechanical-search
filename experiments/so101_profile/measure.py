"""One pinned process per scene and mode. Keep hashing outside search."""

import ctypes as ct
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from shelf_search import make_env, run
from shelf_search.benchmark import configuration
from shelf_search.envs.fixtures import panel
from shelf_search.robots.so101 import adapter
from shelf_search.robots.so101.runtime import (
    carry,
    grasp_clearance,
    so101_vamp,
    stroke,
    vamp_plan,
)


def digest(value):
    def encode(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    data = json.dumps(value, sort_keys=True, default=encode, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def deterministic(value):
    if isinstance(value, dict):
        return {
            k: deterministic(v)
            for k, v in value.items()
            if not k.endswith(("_cpu", "_s", "_seconds"))
            and k not in ("cpu", "seconds")
        }
    if isinstance(value, (tuple, list)):
        return [deterministic(v) for v in value]
    return value


class Profile:
    def __init__(self):
        self.seconds = Counter()
        self.counts = Counter()
        self.records = {"actions": [], "grasps": [], "successors": [], "commands": []}

    def wrap(self, owner, name, key, observe=None):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            start = perf_counter()
            value = original(*args, **kwargs)
            self.seconds[key] += perf_counter() - start
            self.counts[key] += 1
            if observe:
                observe(value, *args, **kwargs)
            return value

        setattr(owner, name, timed)

    def install(self):
        def bank(order, node, mode, steps, paths):
            self.records["actions"].append(
                (
                    mode,
                    [(x.cylinder, x.start_xy, x.end_xy, x.fallback) for x in steps],
                    order,
                )
            )

        def edge(result, node, *args, **kwargs):
            if result.successor is not None:
                self.records["successors"].append(
                    node.robot.fingerprint(result.successor)
                )
            self.records["commands"].append(result.command)

        def grasp(result, *args):
            self.records["grasps"].append(result)

        def solver(result, *args, **kwargs):
            self.counts["rrt_checks"] += result[1]["checks"]

        self.wrap(adapter.ngr, "retrieval_corridor", "corridor")
        self.wrap(adapter.Node, "order", "rank", bank)
        if hasattr(adapter.Node, "sample_bank"):
            self.wrap(adapter.Node, "sample_bank", "sample")
        else:
            self.wrap(adapter.Node, "sample", "sample")
        self.wrap(adapter.Node, "attempt", "attempt", edge)
        self.wrap(adapter.Node, "dependencies", "grasps", grasp)
        self.wrap(grasp_clearance, "_contacts", "footprint")
        self.wrap(grasp_clearance, "_plans", "plans")
        self.wrap(stroke.StrokeEvaluator, "_stroke", "stroke")
        self.wrap(stroke.StrokeEvaluator, "_withdraw_and_plan", "withdraw_retrieve")
        self.wrap(vamp_plan, "solve", "rrt", solver)
        self.wrap(carry, "solve", "rrt", solver)
        self.wrap(mujoco, "mj_step", "python_step")
        original = adapter.SO101.replay

        def replay(robot, *args):
            self.search_steps = self.counts["python_step"]
            self.search_physics = self.seconds["python_step"]
            os.environ["SO101_KERNELS"] = ""
            return original(robot, *args)

        adapter.SO101.replay = replay

    def finish(self, optimized):
        if optimized:
            read = so101_vamp._library().shelf_read_timers
            read.argtypes = [ct.POINTER(ct.c_uint64)]
            read.restype = None
            data = (ct.c_uint64 * 6)()
            read(data)
            for i, name in enumerate(("native_step", "native_fk", "native_collision")):
                self.counts[name] = data[2 * i]
                self.seconds[name] = data[2 * i + 1] * 1e-9
        self.counts["physics"] = self.counts["native_step"] + getattr(
            self, "search_steps", self.counts["python_step"]
        )
        self.seconds["physics"] = self.seconds["native_step"] + getattr(
            self, "search_physics", self.seconds["python_step"]
        )


def main(index, root, mode):
    pool = sorted(os.sched_getaffinity(0))
    if len(pool) > 1:
        assert len(pool) == int(os.environ["SLURM_NTASKS"]), pool
        os.sched_setaffinity(0, {pool[int(os.environ["SLURM_LOCALID"])]})
    slot = panel("so101", "pilot" if root.name == "pilot" else "main")[index]
    problem = make_env(robot="so101", slot=slot, seed=2311)
    profile = Profile()
    profile.install()
    print("start", index, slot, mode, adapter.__file__, flush=True)
    result = run(problem, **configuration(394), archive=Path("plan.npz"))
    profile.finish(mode == "optimized")
    evidence = {k: digest(v) for k, v in profile.records.items()}
    for name in ("attempts", "nodes", "choices", "replay"):
        evidence[name] = digest(deterministic(result.get(name)))
    outcome = {
        k: result.get(k)
        for k in (
            "slot",
            "blockers",
            "steps",
            "calls",
            "ok",
            "replays",
            "archive_sha",
            "depth",
        )
    }
    assert profile.counts["physics"] == result["steps"], (
        profile.counts,
        result["steps"],
    )
    profile.seconds.update(
        search=result["search_seconds"],
        proposals=result["proposal_s"],
        replay=result["replay_seconds"],
    )
    row = {
        "cpu": sorted(os.sched_getaffinity(0)),
        "node": os.uname().nodename,
        "evidence": evidence,
        "outcome": outcome,
        "seconds": profile.seconds,
        "counts": profile.counts,
    }
    (root / mode / f"{index}.json").write_text(json.dumps(row, sort_keys=True))
    print("done", index, slot, mode, profile.seconds, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
