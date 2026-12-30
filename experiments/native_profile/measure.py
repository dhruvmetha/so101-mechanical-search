"""One fresh process per scene, with independent replay and native allocation counters."""

import ctypes as ct
import hashlib
import json
import os
import resource
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from shelf_search import make_env, run
from shelf_search.benchmark import configuration
from shelf_search.envs.fixtures import panel
from shelf_search.robots.kuka import (
    adapter as kuka,
)
from shelf_search.robots.kuka import (
    candidates,
    geometry,
    ranking,
    routes,
    vamp,
)
from shelf_search.robots.so101 import adapter as so
from shelf_search.robots.so101.runtime import (
    carry,
    grasp_clearance,
    so101_vamp,
    stroke,
    vamp_plan,
)


def encode(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def digest(value):
    data = json.dumps(value, default=encode, sort_keys=True, separators=(",", ":"))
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
    def __init__(self, robot):
        self.robot = robot
        self.seconds = Counter()
        self.counts = Counter()
        self.records = {k: [] for k in ("actions", "grasps", "successors", "commands")}
        lib = (so101_vamp if robot == "so101" else vamp)._library()
        self.read = lib.read_allocations
        self.read.argtypes = [ct.POINTER(ct.c_size_t)]
        self.read.restype = None
        self.clock = lib.shelf_read_timers
        self.clock.argtypes = [ct.POINTER(ct.c_uint64)]
        self.clock.restype = None
        lib.exercise_allocation_probe.argtypes = []
        lib.exercise_allocation_probe.restype = None
        self.allocations()
        lib.exercise_allocation_probe()
        assert self.allocations() == (1, 8)
        self.clock((ct.c_uint64 * 6)())
        self.finished = False

    def allocations(self):
        out = (ct.c_size_t * 2)()
        self.read(out)
        return tuple(out)

    def wrap(self, owner, name, key, observe=None):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            if self.finished:
                return original(*args, **kwargs)
            t = perf_counter()
            try:
                result = original(*args, **kwargs)
            finally:
                self.seconds[key] += perf_counter() - t
                self.counts[key] += 1
            if observe:
                observe(result, *args, **kwargs)
            return result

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
            self.counts["rrt_iterations"] += result[1]["iterations"]

        if self.robot == "so101":
            node, backend = so.Node, so.SO101
            self.wrap(node, "order", "rank", bank)
            self.wrap(node, "sample_bank", "sample")
            self.wrap(grasp_clearance, "_contacts", "footprint")
            self.wrap(grasp_clearance, "_plans", "plans")
            self.wrap(stroke.StrokeEvaluator, "_stroke", "stroke")
            self.wrap(stroke.StrokeEvaluator, "_withdraw_and_plan", "withdraw_retrieve")
            self.wrap(vamp_plan, "solve", "rrt", solver)
            self.wrap(carry, "solve", "rrt", solver)
        else:
            node, backend = kuka.KukaNode, kuka.Kuka
            self.wrap(ranking.Ranking, "order", "rank", bank)
            self.wrap(candidates.Candidates, "sample_bank", "sample")
            self.wrap(geometry, "_scan", "footprint")
            self.wrap(kuka, "execute", "stroke")
            self.wrap(routes.Checks, "leave", "withdraw")
            self.wrap(routes.Checks, "grasp", "grasp_path")
            self.wrap(vamp, "solve", "rrt", solver)
        self.wrap(node, "dependencies", "grasps", grasp)
        self.wrap(node, "attempt", "attempt", edge)
        self.wrap(mujoco, "mj_step", "python_step")
        original = backend.replay

        def replay(robot, *args):
            self.finish()
            os.environ["SO101_KERNELS"] = ""
            os.environ["KUKA_KERNELS"] = ""
            return original(robot, *args)

        backend.replay = replay

    def finish(self):
        if self.finished:
            return
        self.finished = True
        self.counts["cpp_new"], self.counts["cpp_bytes"] = self.allocations()
        self.counts["maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        data = (ct.c_uint64 * 6)()
        self.clock(data)
        for i, name in enumerate(("physics", "native_fk", "native_collision")):
            self.counts[name] = data[2 * i]
            self.seconds[name] = data[2 * i + 1] * 1e-9


def main(index, root, mode, robot):
    pool = sorted(os.sched_getaffinity(0))
    if len(pool) > 1:
        assert len(pool) == int(os.environ["SLURM_NTASKS"]), pool
        os.sched_setaffinity(0, {pool[int(os.environ["SLURM_LOCALID"])]})
    name, fixture = (
        ("so101", "fresh33")
        if robot == "so101"
        else ("kuka_iiwa14_robotiq3f", "kuka_wide")
    )
    slots = panel(name, fixture=fixture)
    assert len(slots) == 320 and len(set(slots)) == 320
    if root.name == "pilot":
        slot = {"so101": [542, 2059], "kuka": [13, 3]}[robot][index]
        assert slot in panel(name, "pilot", fixture=fixture) and slot not in slots
    else:
        slot = slots[index]
    problem = make_env(robot=name, fixture=fixture, slot=slot, seed=2311)
    assert hasattr(problem.backend, "storage") == (mode == "optimized")
    profile = Profile(robot)
    profile.install()
    print("start", robot, index, slot, mode, flush=True)
    result = run(problem, **configuration(394), archive=Path("plan.npz"))
    profile.finish()
    evidence = {k: digest(v) for k, v in profile.records.items()}
    for key in ("attempts", "nodes", "choices", "replay"):
        evidence[key] = digest(deterministic(result.get(key)))
    evidence["layout"] = digest(result["xy"])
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
    assert (
        profile.counts["physics"] == result["steps"]
        and profile.counts["python_step"] == 0
    )
    assert profile.counts["rank"] == profile.counts["sample"] > 0
    if mode == "optimized":
        storage = problem.backend.storage
        assert storage.active and storage.states.capacity == 32
        profile.counts.update(
            states_used=storage.states.used,
            banks_used=storage.banks[192].used,
            ranking_bytes=storage.ranking.nbytes,
        )
        assert storage.banks[192].used == profile.counts["sample"]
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
    (root / mode / f"{index}.json").write_text(
        json.dumps(row, sort_keys=True, default=encode)
    )
    print(
        "done",
        robot,
        index,
        slot,
        mode,
        profile.seconds["search"],
        profile.counts["cpp_new"],
        flush=True,
    )
    problem.close()


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
