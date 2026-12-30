"""Verify paired records again after transfer and tabulate whole-search means."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean


def report(root):
    pilot = root.name == "pilot"
    total = 4 if pilot else 320
    rows = []
    for i in range(total):
        a, b = [
            json.loads((root / mode / f"{i}.json").read_text())
            for mode in ("control", "optimized")
        ]
        assert len(a["cpu"]) == 1
        for key in ("cpu", "node", "evidence", "outcome"):
            assert a[key] == b[key], (i, key)
        assert a["counts"]["physics"] == b["counts"]["physics"] == a["outcome"]["steps"]
        assert b["counts"].get("native_step", 0) == b["counts"]["physics"]
        assert b["seconds"]["physics"] <= b["seconds"]["search"]
        assert b["counts"]["rank"] == a["counts"]["rank"]
        assert (root / "ok" / str(i)).is_file()
        rows.append((a, b))
    assert len({a["outcome"]["slot"] for a, b in rows}) == total
    if pilot:
        assert len({a["cpu"][0] for a, b in rows}) == total
    label = "Calibration pilot" if pilot else "Full benchmark"
    lines = [
        f"# SO-101 {label.lower()} on Amarel",
        "",
        f"All {total} pairs agreed on proposals, rankings, grasp blockers, footprints, commands, logged contact outcomes, successor fingerprints and replay outcomes.",
        "",
        "Aware192, width 3, at most three straight sweeps, budget 32. Each pair ran in separate processes on the same pinned CPU. The order alternated. Means include failures. Replay ran with the Python monitor and is excluded from search time.",
        "",
        "| Blockers | Scenes | Plans | Replayed successes | Calls | Reference s | Optimized s | Speedup | Physics s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in [None, 1, 2, 3, 4]:
        group = [(a, b) for a, b in rows if n is None or a["outcome"]["blockers"] == n]
        if not group:
            continue
        if not pilot and n:
            assert len(group) == 80
        outcomes = [a["outcome"] for a, b in group]
        plans = sum(r["replays"] for r in outcomes)
        verified = sum(r["ok"] for r in outcomes)
        calls = mean(r["calls"] for r in outcomes)
        old = mean(a["seconds"]["search"] for a, b in group)
        new = mean(b["seconds"]["search"] for a, b in group)
        physics = mean(b["seconds"]["physics"] for a, b in group)
        lines.append(
            f"| {n or 'all'} | {len(group)} | {plans} | {verified} | {calls:.2f} | {old:.3f} | {new:.3f} | {old / new:.2f}× | {physics:.3f} |"
        )
    lines += [
        "",
        "Operation timings overlap. Proposal generation includes sampling, grasp planning and ranking. VAMP is timed across all stages. Physics measures MuJoCo step calls within search. Instrumentation is included.",
        "",
        "| Per scene | Reference s | Optimized s | Share of optimized search |",
        "|---|---:|---:|---:|",
    ]
    total_time = mean(b["seconds"]["search"] for a, b in rows)
    for key in (
        "search",
        "corridor",
        "proposals",
        "sample",
        "grasps",
        "plans",
        "footprint",
        "rank",
        "attempt",
        "stroke",
        "physics",
        "withdraw_retrieve",
        "rrt",
        "replay",
    ):
        old, new = [
            mean(pair[i]["seconds"].get(key, 0) for pair in rows) for i in (0, 1)
        ]
        share = f"{new / total_time:.1%}" if key != "replay" else "separate"
        lines.append(f"| {key} | {old:.3f} | {new:.3f} | {share} |")
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")
    samples = [
        dict(
            **b["outcome"],
            **{
                f"{mode}_{k}": v
                for mode, item in (("control", a), ("optimized", b))
                for k, v in item["seconds"].items()
            },
        )
        for a, b in rows
    ]
    with (root / "summary.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=sorted(set().union(*(s.keys() for s in samples)))
        )
        writer.writeheader()
        writer.writerows(samples)
    print("\n".join(lines))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
