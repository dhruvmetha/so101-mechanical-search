"""Check the full Amarel paired panel against frozen commands and summarize times."""

import json
import sys
from pathlib import Path

from native_report import PARTS, load
from report import save, summary

TIMING = {"search_s", "proposal_s", "stroke_s", "replay_s"}
MODES = ("control", "optimized")


def read(root, history, slot):
    def record(path):
        return json.loads((path / f"{slot}.json").read_text())

    previous = record(history)
    assert not previous["different"]
    expected = previous["native"]
    pair = [record(root / mode / "records") for mode in MODES]
    for rep in pair:
        assert rep["evidence"] == expected["evidence"], slot
        assert rep["record"].keys() == expected["record"].keys()
        for key in expected["record"].keys() - TIMING - {"job"}:
            assert rep["record"][key] == expected["record"][key], (slot, key)
    for key in ("banks", "node", "cpu"):
        assert pair[0][key] == pair[1][key], (slot, key)
    assert len(pair[0]["cpu"]) == 1, (slot, pair[0]["cpu"])
    return pair[0]["node"], pair[0]["cpu"][0]


def report(root, history):
    slots = range(1000, 1320)
    workers = [read(root, history, slot) for slot in slots]
    assert len(set(workers)) == len(slots)
    rows = []
    for mode in MODES:
        data = [load(root / mode, slot) for slot in slots]
        save(root / mode / "profile.csv", data)
        for group in ("all", 1, 2, 3, 4):
            sample = [r for r in data if group == "all" or r["blockers"] == group]
            assert len(sample) == (320 if group == "all" else 80)
            rows.append({"build": mode, **summary(group, sample)})
    save(root / "summary.csv", rows)
    old, new = rows[0], rows[5]
    assert (
        new["calls"],
        new["plans"],
        new["verified"],
        new["steps"],
        new["banks"],
    ) == (2817, 235, 223, 5028690, 693)
    lines = [
        "# KUKA paired profile on Amarel",
        "",
        "Wide shelf, 320 scenes, 80 per blocker count. Aware192 uses beam width 3, up to three straight sweeps and a 32-call limit. The two builds ran in separate processes on the same pinned core within each pair. The order alternated every four scenes. Means include failures. The calibration pilot is excluded.",
        "",
        f"All {new['banks']:,} banks of 192 proposals and their complete permutations agreed. Both runs matched the saved layouts, blockers, footprints, commands, decisions, contact outcomes, successor states and replay results. Both selected {new['plans']} plans and verified {new['verified']} retrievals.",
        "",
        "| Blockers | Verified | Calls per scene | Previous search (s) | New search (s) | Speedup | New physics (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b in zip(rows[:5], rows[5:], strict=True):
        lines.append(
            f"| {b['group']} | {b['verified']}/{b['scenes']} | {b['calls'] / b['scenes']:.2f} | "
            f"{a['search_s']:.3f} | {b['search_s']:.3f} | {a['search_s'] / b['search_s']:.2f}× | {b['physics_s']:.3f} |"
        )
    lines.extend(
        [
            "",
            "| Search operation | Previous (s) | New (s) | New share |",
            "|---|---:|---:|---:|",
        ]
    )
    for k, label in {**PARTS, "search": "**Whole search**"}.items():
        x, y = old[k + "_s"], new[k + "_s"]
        lines.append(
            f"| {label} | {x:.4f} | {y:.4f} | {100 * y / new['search_s']:.1f}% |"
        )
    lines.extend(
        [
            "",
            f"Search time fell by {100 * (1 - new['search_s'] / old['search_s']):.1f}%. Final replay averaged {old['replay_s']:.3f} s before and {new['replay_s']:.3f} s after, measured separately and counting zero for unplanned scenes. Search plus replay averaged {old['search_s'] + old['replay_s']:.3f} s before and {new['search_s'] + new['replay_s']:.3f} s after.",
            "",
            f"Across {new['scan_poses']:,} grasp poses, full collision calls fell from {old['scan_collisions']:,} to {new['scan_collisions']:,}. Dense checks averaged {old['packed_s']:.3f} s before and {new['packed_s']:.3f} s after across {new['packed_calls']:,} paths. These nested timings are included above. The profile measures the combined change. It does not isolate each change independently.",
            "",
            f"During search, {new['steps']:,} MuJoCo steps took {100 * new['physics_s'] / new['stroke_s']:.2f}% of sweep execution. Replay's separate {new['replay_steps']:,} steps averaged {new['replay_physics_s']:.3f} s per scene through the Python binding. Physics means time advancing the simulation with mj_step. Static geometric queries are counted in their planning phases.",
            "",
            "[Summary](summary.csv) · [Control](control/profile.csv) · [Optimized](optimized/profile.csv)",
        ]
    )
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report(*(Path(a) for a in sys.argv[1:]))
