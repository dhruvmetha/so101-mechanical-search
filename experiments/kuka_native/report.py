"""Read one validated pair per slot and compare identical work on one allocation."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

TIMES = ("search_s", "proposal_s", "stroke_s", "replay_s")
OPERATIONS = ("scan", "pick", "bank", "stroke_path")


def load(root, slot):
    result = json.loads((root / "pairs" / f"{slot}.json").read_text())
    if result["different"]:
        raise ValueError((slot, result["different"]))
    base, fast = result["base"], result["native"]
    record = base["record"]
    assert record["slot"] == slot and record["blockers"] == slot % 4 + 1
    assert record["job"] == fast["record"]["job"]
    assert base["evidence"] == fast["evidence"]
    for k in record.keys() - {"mode", *TIMES}:
        assert record[k] == fast["record"][k], (slot, k)
    row = {
        k: record[k]
        for k in (
            "slot",
            "blockers",
            "calls",
            "steps",
            "plans",
            "verified",
            "depth",
            "attempts",
        )
    }
    row.update({k: v for k, v in base["evidence"].items() if k.startswith("n_")})
    for variant in ("base", "native"):
        r = result[variant]["record"]
        times = {k: r[k] for k in TIMES}
        times.update(
            {k + "_s": result[variant]["seconds"].get(k, 0) for k in OPERATIONS}
        )
        times["total_s"] = times["search_s"] + times["replay_s"]
        assert all(math.isfinite(v) and v >= 0 for v in times.values())
        row.update({variant + "_" + k: v for k, v in times.items()})
    return row


def stats(group, rows):
    r = {"group": group, "scenes": len(rows)}
    for k in rows[0]:
        if k in ("slot", "blockers", "depth"):
            continue
        values = [x[k] for x in rows]
        r[k] = mean(values) if k.endswith("_s") else sum(values)
    r["speedup"] = r["base_search_s"] / r["native_search_s"]
    r["faster"] = sum(x["native_search_s"] < x["base_search_s"] for x in rows)
    return r


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    rows = [load(root, i) for i in range(1000, 1320)]
    groups = [stats("all", rows)]
    for b in range(1, 5):
        g = [r for r in rows if r["blockers"] == b]
        assert len(g) == 80
        groups.append(stats(str(b), g))
    a = groups[0]
    assert (a["calls"], a["steps"], a["plans"], a["verified"]) == (
        2817,
        5028690,
        235,
        223,
    )
    write(root / "paired.csv", rows)
    write(root / "summary.csv", groups)
    lines = [
        "# KUKA native operations on 320 wide shelf scenes",
        "",
        "Aware192 uses beam width 3, up to three straight sweeps and at most 32 simulated sweeps per scene. Each pair ran on one Amarel CPU in separate processes. Order alternated in groups of four scenes. Every scene counts, including failures. Times are mean wall seconds per scene.",
        "",
        "| Blockers | Scenes | Verified in both | Calls per scene | Previous search | Native search | Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        lines.append(
            f"| {g['group']} | {g['scenes']} | {g['verified']} | {g['calls'] / g['scenes']:.2f} | {g['base_search_s']:.3f} | {g['native_search_s']:.3f} | {g['speedup']:.2f}× |"
        )
    lines.extend(
        [
            "",
            "## Timed operations",
            "",
            "Operation times overlap. For example, proposal time includes scanning and generating nominal grasp paths. Sweep execution includes controls, physics stepping, settling and checks. Final replay keeps the independent Python path. Its mean includes zero for scenes without plans.",
            "",
            "| Operation | Previous | Native | Speedup |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, label in [
        ("scan", "Grasp path obstruction scans"),
        ("pick", "Grasp trajectory generation across both stages"),
        ("stroke_path", "Generating the sweep paths"),
        ("stroke", "Sweep execution and monitoring"),
        ("proposal", "All proposal generation and ranking"),
        ("search", "Whole search"),
        ("replay", "Final replay"),
        ("total", "Search and replay"),
    ]:
        x, y = a[f"base_{k}_s"], a[f"native_{k}_s"]
        lines.append(f"| {label} | {x:.3f} | {y:.3f} | {x / y:.2f}× |")
    lines.extend(
        [
            "",
            "## Correctness",
            "",
            f"All 320 paired runs matched the frozen Study 52 outcomes. They agreed on {a['n_scans']:,} grasp scans, {a['n_paths']:,} generated paths and {a['n_strokes']:,} isolated sweep outcomes. The comparison includes blocker identities, projected discs, joint commands, contact events, state including warm starts, decisions, archives and replay records.",
            "",
            f"Both runs found {a['plans']} plans and verified {a['verified']} retrievals. Search was faster on {a['faster']} scenes. The per-scene table includes the paired times. These results apply to this fixture, controller and benchmark.",
            "",
            "[Paired measurements](paired.csv) · [Aggregates](summary.csv)",
        ]
    )
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
