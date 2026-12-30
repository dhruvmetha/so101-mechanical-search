"""One isolated, instrumented repeat of the frozen Study 52 near run."""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import mujoco
import trial

from shelf_search.robots.kuka import (
    adapter,
    dynamics,
    geometry,
    ranking,
    reuse,
    routes,
    vamp,
)


class Profile:
    """Inclusive timers, grouped by caller. No instrumentation in the control runs."""

    def __init__(self):
        self.elapsed = Counter()
        self.count = Counter()
        self.phase = "other"

    def wrap(self, owner, name, label, phase=None):
        original = getattr(owner, name)

        def measured(*args, **kwargs):
            parent = self.phase
            if phase:
                self.phase = phase
            start = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                end = perf_counter()
                key = self.phase + "_" + label
                self.elapsed[key] += end - start
                self.count[key] += 1
                if phase:
                    self.phase = parent

        setattr(owner, name, measured)

    def install(self):
        # Each attempt starts with entry checks. Once execution returns, even
        # failed attempts have successor bookkeeping and possibly goal checks.
        attempt = adapter.KukaNode.attempt
        execute = adapter.execute

        def timed_attempt(*args, **kwargs):
            self.phase = "entry"
            self.start = perf_counter()
            try:
                return attempt(*args, **kwargs)
            finally:
                self.elapsed[self.phase] += perf_counter() - self.start
                self.phase = "other"

        def timed_execute(*args, **kwargs):
            if self.phase == "replay":
                return execute(*args, **kwargs)
            assert self.phase == "entry"
            self.elapsed["entry"] += perf_counter() - self.start
            self.phase = "stroke"
            try:
                return execute(*args, **kwargs)
            finally:
                self.phase = "after"
                self.start = perf_counter()

        adapter.KukaNode.attempt = timed_attempt
        adapter.execute = timed_execute
        self.wrap(adapter.Kuka, "replay", "total", "replay")
        self.wrap(adapter.KukaNode, "dependencies", "total", "bank")
        self.wrap(ranking.Ranking, "order", "total", "rank")
        self.wrap(reuse, "_pick", "trajectory")
        self.wrap(reuse._ParkedChecks, "plan", "plan")
        self.wrap(geometry, "_scan", "scan", "scan")
        self.wrap(routes.Checks, "grasp", "grasp")
        self.wrap(routes.Checks, "leave", "leave")
        self.wrap(routes.Posture, "stroke", "trajectory")
        self.wrap(routes.Checks, "_packed", "packed")
        self.wrap(vamp, "solve", "rrt")
        self.wrap(dynamics.Monitor, "step", "monitor")
        self.wrap(mujoco, "mj_step", "physics")
        self.wrap(mujoco, "mj_fwdPosition", "position")


def measure(slot, out):
    assert os.environ["KUKA_RANK_REUSE"] == "1"
    profile = Profile()
    profile.install()
    trial.evaluate(slot, 394, "near", Path("result"))
    filename = f"{slot}-394-near.json"
    row = json.loads((Path("result") / filename).read_text())
    old = json.loads((out.parent / "rank52" / "progress" / filename).read_text())
    timing = {"search_s", "replay_s", "stroke_s", "proposal_s"}
    for key in old.keys() - timing - {"job"}:
        assert old[key] == row[key], (slot, key)
    n, t = profile.count, profile.elapsed
    assert n["stroke_physics"] == row["steps"]
    assert n["replay_physics"] == row["replay_steps"]
    assert (
        sum(v for k, v in n.items() if k.endswith("_physics"))
        == row["steps"] + row["replay_steps"]
    )
    assert n["bank_total"] == n["rank_total"] > 0
    assert (
        n["scan_scan"]
        == row["native"]["near_footprint_hits"]
        + row["native"]["projected_hits"]
        + row["native"]["footprint_hits"]
    )
    assert t["stroke_physics"] + t["stroke_monitor"] <= row["stroke_s"]
    assert t["replay_physics"] <= row["replay_s"]
    assert t["bank_total"] + t["rank_total"] <= row["proposal_s"]
    assert t["bank_trajectory"] + t["bank_plan"] + t["scan_scan"] <= t["bank_total"]
    assert (
        t["entry"] + t["after"] + row["stroke_s"] + row["proposal_s"]
        <= row["search_s"] + 0.001
    )
    data = {
        "record": row,
        "seconds": t,
        "counts": n,
        "control": {k: old[k] for k in timing},
    }
    path = out / "records" / f"{slot}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False))
    temp.replace(path)
    print(json.dumps(data), flush=True)


if __name__ == "__main__":
    measure(int(sys.argv[1]), Path(sys.argv[2]))
