"""Run one cold process, including a fresh physical replay, on an immutable study-50 cell."""

import gzip
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

from shelf_search import make_env, run
from shelf_search.benchmark import configuration
from shelf_search.evaluation.records import record


def digest(obj):
    raw = json.dumps(
        obj,
        default=lambda x: x.tolist(),
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def evaluate(slot, idx, mode, dest):
    if mode == "ref":
        assert os.environ.get("KUKA_SIMD") != "1"
        counter = nullcontext({})
    else:
        from shelf_search.robots.kuka.vamp.dense import statistics

        counter = statistics()
        assert os.environ["KUKA_SIMD"] == "1"
        assert (mode == "audit") == (os.environ.get("KUKA_SIMD_AUDIT") == "1")
    cfg = configuration(idx)
    assert cfg["depth"] == 3 and cfg["controlled"] and cfg["budget"] == 32
    assert cfg["method"] == {394: "aware192", 414: "chain192"}[idx]
    env = make_env(
        robot="kuka_iiwa14_robotiq3f", fixture="kuka_wide", slot=slot, seed=2311
    )
    key = f"{slot}-{idx}-{mode}"
    archive = dest / (key + ".npz")
    try:
        with counter as counts:
            r = run(env, **cfg, archive=archive)
            if mode != "ref":
                reuse = env.backend.reuse
                for k in (
                    "ready",
                    "footprint",
                    "parked",
                    "near_footprint",
                    "projected",
                ):
                    counts[k + "_hits"] = reuse.hits[k]
                counts["trajectory_hits"] = reuse._pick.cache_info().hits
    finally:
        env.close()
    assert r["fixture"] == "kuka_wide" and r["panel"] == "wide-balanced-50"
    assert r["blockers"] == slot % 4 + 1 and r["seed"] == 2311
    r.update(
        index=idx, stroke_seconds=sum(x[4].get("stroke_s", 0) for x in r["attempts"])
    )
    row = record(r)
    if row["plans"]:
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == row["archive"]
    if row["verified"]:
        assert (
            r["replay"]["gap_m"] > 0
            and r["replay"]["stroke_hits"] == [True] * r["depth"]
        )
    # Compare all attempted coordinates, stages, early refusals, selected grasps,
    # simulated contacts and successor ranks, without timing and work counters.
    trace = [
        [
            *a[:4],
            {
                k: v
                for k, v in a[4].items()
                if k not in ("stroke_s", "checks", "repairs")
            },
        ]
        for a in r["attempts"]
    ]
    row.update(
        mode=mode,
        decision_sha=digest(trace),
        replay_sha=digest(r.get("replay", {})),
        layout_sha=digest(r["xy"]),
        native=counts,
        job=os.environ.get("SLURM_JOB_ID"),
    )
    with gzip.open(dest / (key + ".json.gz"), "wt") as f:
        json.dump(r, f, allow_nan=False, default=lambda x: x.tolist())
    (dest / (key + ".json")).write_text(json.dumps(row, allow_nan=False) + "\n")
    print(
        key,
        row["verified"],
        row["calls"],
        round(row["search_s"], 3),
        counts,
        flush=True,
    )


if __name__ == "__main__":
    evaluate(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
