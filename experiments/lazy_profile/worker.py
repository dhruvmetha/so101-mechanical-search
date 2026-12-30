"""Instrument one real planner in a fresh worker including the final physical replay."""

import json
import os
import sys
from collections import Counter
from functools import wraps
from pathlib import Path
from time import perf_counter

from experiments.native_profile.measure import Profile, deterministic, digest, encode
from shelf_search import make_env, run
from shelf_search.benchmark import configuration
from shelf_search.envs.fixtures import panel
from shelf_search.robots.kuka import adapter as kuka
from shelf_search.robots.kuka import routes
from shelf_search.robots.so101 import adapter as so
from shelf_search.robots.so101.runtime import entry, land_samples, stroke
from shelf_search.robots.so101.runtime.skills import sweep


class Stages(Profile):
    """Check sequencing on every attempt. Timing starts after environment setup."""

    def install(self):
        super().install()
        self.checks = None
        if self.robot == "so101":
            node = so.Node
            self.observe(sweep, "sweep_between", "path", lambda plan: not plan.refused)
            self.observe(entry, "route", "entry", lambda result: not result[0].refused)
            self.guard(stroke.StrokeEvaluator, "_stroke")
            self.wrap(land_samples, "push_start_back_distance", "offset")
        else:
            node = kuka.KukaNode
            self.observe(routes.Checks, "fixture_path", "path")
            self.observe(routes.Checks, "entry", "entry")
            self.observe(routes.Checks, "grasp", "grasp")
            self.guard(kuka, "execute")
        original = node.attempt

        @wraps(original)
        def attempt(*args, **kwargs):
            self.checks = set()
            try:
                result = original(*args, **kwargs)
                assert result.cost == int("stepped" in self.checks)
                return result
            finally:
                self.checks = None

        node.attempt = attempt

    def observe(self, owner, name, phase, passed=lambda _: True):
        original = getattr(owner, name)

        @wraps(original)
        def timed(*args, **kwargs):
            if self.finished:
                return original(*args, **kwargs)
            key = ("attempt_" if self.checks is not None else "proposal_") + phase
            start = perf_counter()
            try:
                result = original(*args, **kwargs)
            finally:
                self.counts[key] += 1
                self.seconds[key] += perf_counter() - start
            if self.checks is not None and passed(result):
                self.checks.add(phase)
            return result

        setattr(owner, name, timed)

    def guard(self, owner, name):
        original = getattr(owner, name)

        @wraps(original)
        def step(*args, **kwargs):
            if not self.finished:
                assert self.checks is not None and {"entry", "path"} <= self.checks
                assert "stepped" not in self.checks
                self.checks.add("stepped")
                self.counts["checked_strokes"] += 1
            return original(*args, **kwargs)

        setattr(owner, name, step)


def measure(
    index, root, mode, robot, *, stages=Stages, lazy_control=False, details=None
):
    pool = sorted(os.sched_getaffinity(0))
    if len(pool) > 1:
        assert len(pool) == int(os.environ["SLURM_NTASKS"])
        os.sched_setaffinity(0, {pool[int(os.environ["SLURM_LOCALID"])]})
    name, fixture = (
        ("so101", "fresh33")
        if robot == "so101"
        else ("kuka_iiwa14_robotiq3f", "kuka_wide")
    )
    slots = panel(name, fixture=fixture)
    assert len(slots) == len(set(slots)) == 320
    slot = slots[index]
    if root.name == "pilot":
        slot = {"so101": [542, 2059], "kuka": [13, 3]}[robot][index]
        assert slot in panel(name, "pilot", fixture=fixture) and slot not in slots
    lazy = lazy_control or mode == "lazy"
    options = {"sweep_planning": "lazy"} if lazy else {}
    problem = make_env(robot=name, fixture=fixture, slot=slot, seed=2311, **options)
    try:
        assert (problem.meta.get("sweep_planning") == "lazy") == lazy
        profile = stages(robot)
        profile.install()
        if lazy and robot == "so101":
            from shelf_search.robots.so101 import lazy as geometry

            profile.wrap(geometry, "distance", "offset")
            profile.wrap(geometry, "accepts", "endpoint")
        print("start", robot, index, slot, mode, flush=True)
        result = run(problem, **configuration(394), archive=Path("plan.npz"))
        profile.finish()
        evidence = {k: digest(v) for k, v in profile.records.items()}
        for k in ("attempts", "nodes", "choices", "replay"):
            evidence[k] = digest(deterministic(result.get(k)))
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
        c = profile.counts
        assert c["physics"] == result["steps"] and not c["python_step"]
        assert c["checked_strokes"] == c["stroke"] == result["calls"] <= 32
        assert c["rank"] == c["sample"] == problem.backend.storage.banks[192].used > 0
        assert not lazy or not c["proposal_path"]
        assert len(profile.records["actions"]) == c["rank"]
        assert all(
            len(bank) == 192 and sorted(order) == list(range(192))
            for _, bank, order in profile.records["actions"]
        )
        assert (
            result["replays"]
            == int(bool(result["depth"]))
            == int(bool(result.get("archive_sha")))
        )
        assert not result["ok"] or result["replays"]
        assert result["depth"] <= 3
        assert c["attempt"] == len(result["attempts"])
        assert not any(
            (n.get("metrics") or {}).get("exhausted_bank") for n in result["nodes"]
        )
        for k, key in [
            ("search", "search_seconds"),
            ("replay", "replay_seconds"),
            ("proposals", "proposal_s"),
        ]:
            profile.seconds[k] = result[key]
        row = {
            "cpu": sorted(os.sched_getaffinity(0)),
            "node": os.uname().nodename,
            "mode": mode,
            "robot": robot,
            "evidence": evidence,
            "outcome": outcome,
            "seconds": profile.seconds,
            "counts": c,
            "stages": Counter(a[3] for a in result["attempts"]),
            "flags": (result.get("replay") or {}).get("flags", []),
        }
        if details is not None:
            row["details"] = details(problem, profile, result)
        (root / mode / f"{index}.json").write_text(
            json.dumps(row, sort_keys=True, default=encode, allow_nan=False)
        )
        print(
            "done",
            robot,
            index,
            slot,
            mode,
            result["search_seconds"],
            result["ok"],
            flush=True,
        )
    finally:
        problem.close()


if __name__ == "__main__":
    measure(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
