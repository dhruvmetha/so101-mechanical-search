"""Recheck each matched run before reporting the cost of unchanged searches."""

import csv
import json
import sys
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, stdev

from experiments.grasp_profile.verify import pair

MODES = ("control", "optimized")


def stages(row):
    t = Counter(row["seconds"])
    assert all(isfinite(x) and x >= 0 for x in t.values())
    parts = {
        "Generate and screen proposals": t["sample"],
        "Nominal grasp planning": t["grasps"] - t["footprint"],
        "Blocker and footprint scan": t["footprint"],
        "Rank sweeps": t["rank"],
        "Construct and check selected sweep": t["attempt_construct"]
        + t["attempt_path"],
        "Entry route": t["attempt_entry"],
        "Physics integration": t["physics"],
        "Sweep monitoring and control": t["stroke"] - t["physics"],
        "Withdrawal and retrieval": t["withdraw_retrieve"]
        + t["withdraw"]
        + t["attempt_grasp"],
    }
    if row["robot"] == "so101":
        parts["Score successor corridor"] = t["successor_score"]
    parts["Other attempt work"] = t["attempt"] - sum(list(parts.values())[4:])
    if row["robot"] == "so101":
        parts["Initial corridor per expanded state"] = t["proposal_corridor"]
    parts["Other search work"] = (
        t["search"]
        - t["attempt"]
        - t["sample"]
        - t["rank"]
        - t["grasps"]
        - t["proposal_corridor"]
    )
    assert min(parts.values()) >= 0 and isclose(sum(parts.values()), t["search"]), parts
    return parts


def write_csv(path, rows):
    with path.open("w") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    robot = root.parent.name
    pilot = root.name == "pilot"
    refs = json.loads((root.parents[1] / "history.json").read_text())[robot][root.name]
    n = len(refs)
    assert n == (2 if pilot else 320)
    assert {p.name for p in (root / "ok").iterdir()} == set(map(str, range(n)))
    pairs = [pair(root, i, ref) for i, ref in enumerate(refs)]
    assert len({a["outcome"]["slot"] for a, b in pairs}) == n
    if not pilot:
        assert Counter(a["outcome"]["blockers"] for a, b in pairs) == {
            k: 80 for k in range(1, 5)
        }
    names = [
        "SO-101" if robot == "so101" else "KUKA",
        "held-out pilot" if pilot else "full panel",
    ]
    lines = [
        f"# {' '.join(names)}",
        "",
        "Both builds use the same lazy planner, Aware192, beam width 3, at most 3 straight sweeps and 32 simulated strokes. Every paired decision, command, successor, retrieval outcome and replay hash matches Study 59. Pairs ran on the same pinned core in alternating order. Means include failures. Replay includes archive handling and is separate from search.",
        "",
    ]
    if pilot:
        lines += [
            "Each optimized pilot also passed a third run with SIMD certificates checked against MuJoCo. The audit runs are excluded from timing.",
            "",
        ]
    lines += [
        "|Blockers|Scenes|Plans|Verified|Calls|Search before (s)|Search after (s)|Physics after (s)|Replay after (s)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in (None, 1, 2, 3, 4):
        group = [p for p in pairs if not k or p[0]["outcome"]["blockers"] == k]
        if not group:
            continue
        results = [a["outcome"] for a, b in group]
        values = [
            mean(p[i]["seconds"].get(s, 0) for p in group)
            for i, s in ((0, "search"), (1, "search"), (1, "physics"), (1, "replay"))
        ]
        lines.append(
            f"|{k or 'All'}|{len(group)}|{sum(x['replays'] for x in results)}|{sum(x['ok'] for x in results)} ({mean(x['ok'] for x in results):.1%})|{mean(x['calls'] for x in results):.3f}|"
            + "|".join(f"{v:.3f}" for v in values)
            + "|"
        )
    rows = []
    for a, b in pairs:
        entry = {
            "slot": a["outcome"]["slot"],
            "blockers": a["outcome"]["blockers"],
            "host": a["node"],
            "cpu": a["cpu"][0],
        }
        for r in a, b:
            for group, items in (
                ("stage", stages(r)),
                *((k, r[k]) for k in ("outcome", "seconds", "counts", "stages")),
            ):
                entry.update(
                    {
                        f"{r['mode']}_{group}_{key}": value
                        for key, value in items.items()
                    }
                )
        entry["saved"] = a["seconds"]["search"] - b["seconds"]["search"]
        rows.append(entry)
    write_csv(root / "summary.csv", rows)
    old, new = [mean(p[i]["seconds"]["search"] for p in pairs) for i in range(2)]
    lines += [
        "",
        f"Mean search speedup {old / new:.3f}×. Median time saved {median(r['saved'] for r in rows):.3f} s. The following rows partition search time. The SO-101 withdrawal timer includes its live grasp generation. KUKA live grasp generation outside route checks falls in other attempt work.",
        "",
        "|Stage|Before (s)|After (s)|Share after|",
        "|---|---:|---:|---:|",
    ]
    for key in stages(pairs[0][0]):
        x, y = [mean(r[f"{m}_stage_{key}"] for r in rows) for m in MODES]
        lines.append(f"|{key}|{x:.4f}|{y:.4f}|{y / new:.1%}|")
    lines += [
        "",
        "## All probes",
        "",
        "These operations overlap. Timing covers direct calls from the native kernels to MuJoCo. The physics timer measures mj_step. SIMD counts include padded lanes. Allocation counters measure linked C++ new calls, excluding Python and library internals. The CSV includes every layout.",
        "",
        "|Probe|Before (s)|After (s)|Count before|Count after|",
        "|---|---:|---:|---:|---:|",
    ]
    flags = []
    for k in sorted(
        {
            k
            for p in pairs
            for r in p
            for group in ("seconds", "counts")
            for k in r[group]
        }
    ):

        def values(section, k=k):
            return [[p[i][section].get(k, 0) for p in pairs] for i in range(2)]

        x, y = values("seconds")
        a, b = values("counts")
        lines.append(f"|{k}|{mean(x):.5f}|{mean(y):.5f}|{mean(a):.3f}|{mean(b):.3f}|")
        delta = [v - u for u, v in zip(x, y)]
        # Screening for follow-up, not a hypothesis test.
        if not pilot and mean(delta) > max(
            0.01, 0.05 * mean(x), 3 * stdev(delta) / n**0.5
        ):
            flags.append(f"{k} increased by {mean(delta):.4f} seconds per scene.")
    lines += [
        "",
        "## Timing review",
        "",
        "A flag requires a mean increase above 10 ms, 5% of the original time and three paired standard errors. This screen cannot rule out smaller regressions.",
    ] + (
        ["Pilot only."]
        if pilot
        else flags or ["No stage crossed the review threshold."]
    )
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
