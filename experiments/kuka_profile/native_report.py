"""Paired accounting for the KUKA native rerun. Times here are wall seconds."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

from report import save, summary

PARTS = {
    "scan": "Identify obstructions along grasp paths and build footprints",
    "pre": "Prepare and check nominal grasps, including cache management",
    "sample": "Sample sweeps and check starting offsets",
    "rank": "Predict displacement and rank the candidates",
    "entry": "Check sweep starts, generate paths and validate entry",
    "physics": "MuJoCo stepping during the sweep and release",
    "controls": "Other sweep work including controls, monitoring and setup",
    "leave": "Check withdrawal",
    "retrieval": "Generate and check grasps and extraction after the sweep",
    "other": "Node setup, traversal and successor bookkeeping",
}


def load(root, slot):
    d = json.loads((root / "records" / f"{slot}.json").read_text())
    r, c = d["record"], d["control"]
    t, n = Counter(d["seconds"]), Counter(d["counts"])
    assert r["slot"] == slot and r["blockers"] == slot % 4 + 1
    assert (
        r["steps"] == n["stroke_physics"] and r["replay_steps"] == n["replay_physics"]
    )
    times = {
        "scan": t["scan_scan"],
        "pre": t["bank_total"] - t["scan_scan"],
        "sample": r["proposal_s"] - t["bank_total"] - t["rank_total"],
        "rank": t["rank_total"],
        "entry": t["entry"],
        "physics": t["stroke_physics"],
        "controls": r["stroke_s"] - t["stroke_physics"],
        "leave": t["after_leave"],
        "retrieval": t["after_trajectory"] + t["after_grasp"],
        "other": r["search_s"]
        - r["proposal_s"]
        - t["entry"]
        - r["stroke_s"]
        - t["after_leave"]
        - t["after_trajectory"]
        - t["after_grasp"],
    }
    assert times.keys() == PARTS.keys() and min(times.values()) >= 0
    assert math.isclose(sum(times.values()), r["search_s"])
    assert n["scan_phase"] == 7 * n["scan_scan"]
    phases = ("entry", "bank", "after")
    return {
        **{
            k: r[k]
            for k in (
                "slot",
                "blockers",
                "calls",
                "steps",
                "attempts",
                "plans",
                "verified",
                "replay_steps",
                "search_s",
                "replay_s",
                "stroke_s",
                "proposal_s",
            )
        },
        **{"control_" + k: v for k, v in c.items()},
        **{k + "_s": v for k, v in times.items()},
        "estimated_control_physics_s": c["stroke_s"] * times["physics"] / r["stroke_s"]
        if r["stroke_s"]
        else 0,
        "replay_physics_s": t["replay_physics"],
        "bank_s": t["bank_total"],
        "bank_plan_s": t["bank_plan"],
        "bank_pick_s": t["bank_trajectory"],
        "after_pick_s": t["after_trajectory"],
        "after_grasp_s": t["after_grasp"],
        "offset_s": t["other_distance"],
        "scan_phase_s": t["scan_phase"],
        "scan_fk_s": t["scan_poses"],
        "scan_collision_s": t["scan_collisions"],
        "scan_outside_phase_s": t["scan_scan"] - t["scan_phase"],
        "scan_poses": n["scan_poses"],
        "scan_collisions": n["scan_collisions"],
        "scans": n["scan_scan"],
        "banks": n["bank_total"],
        "rrt_calls": sum(n[p + "_rrt"] for p in phases),
        "rrt_s": sum(t[p + "_rrt"] for p in phases),
        "packed_s": sum(t[p + "_packed"] for p in phases),
        "packed_calls": sum(n[p + "_packed"] for p in phases),
    }


def main(root):
    data = [load(root, i) for i in range(1000, 1320)]
    rows = [summary("all", data)]
    for b in range(1, 5):
        group = [r for r in data if r["blockers"] == b]
        assert len(group) == 80
        rows.append(summary(str(b), group))
    a = rows[0]
    assert (a["calls"], a["plans"], a["verified"], a["steps"], a["scans"]) == (
        2817,
        235,
        223,
        5028690,
        21483,
    )
    save(root / "profile.csv", data)
    save(root / "summary.csv", rows)
    search = a["search_s"]
    lines = [
        "# KUKA native search profile",
        "",
        "Aware192 on Amarel, 320 paired scenes, one CPU per search, beam width 3, up to three sweeps and 32 simulated sweeps per scene. Means include failures. All decisions, path and footprint hashes, sweep results, state hashes, commands and replays matched the frozen Study 54 records.",
        "",
        f"Search took {search:.3f} s in this repeat and {a['control_search_s']:.3f} s in the original benchmark. The measured repeat includes timers. The original measured total sweep execution only. Applying the fraction in mj_step within each scene's sweep time to its original sweep time estimates {a['estimated_control_physics_s']:.3f} s of physics per original search.",
        "",
        "| Search operation | Mean seconds | Share |",
        "|---|---:|---:|",
    ]
    for k, title in PARTS.items():
        x = a[k + "_s"]
        lines.append(f"| {title} | {x:.3f} | {100 * x / search:.2f}% |")
    lines.extend(
        [
            f"| **Whole search** | **{search:.3f}** | **100%** |",
            "",
            "## Sweep cost by initial blocker count",
            "",
            "The physics column is included in sweep execution. Final replay is outside search and counts as zero when no plan was selected.",
            "",
            "| Blockers | Calls per scene | Search (s) | Sweep execution (s) | Physics (s) | Physics share of search | Replay (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(
            f"| {r['group']} | {r['calls'] / r['scenes']:.2f} | {r['search_s']:.3f} | {r['stroke_s']:.3f} | {r['physics_s']:.3f} | {100 * r['physics_s'] / r['search_s']:.1f}% | {r['replay_s']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Across {a['calls']:,} sweeps, {a['steps']:,} native mj_step calls took {100 * a['physics_s'] / a['stroke_s']:.2f}% of sweep execution. Mean cost per sweep was {320000 * a['stroke_s'] / a['calls']:.1f} ms including {320000 * a['physics_s'] / a['calls']:.1f} ms inside mj_step.",
            "",
            f"Independent replay used {a['replay_steps']:,} steps on {a['plans']} plans. Mean replay time over all 320 scenes was {a['replay_s']:.3f} s including {a['replay_physics_s']:.3f} s in the Python binding for mj_step. Among planned scenes the mean replay time was {320 * a['replay_s'] / a['plans']:.3f} s.",
            "",
            "## Nested operations",
            "",
            f"Across {a['banks']:,} grasp sets and {a['scans']:,} path scans, the native scan processed {a['scan_poses']:,} poses and requested {a['scan_collisions']:,} full collision checks. Mean scan time included {a['scan_fk_s']:.3f} s in mj_fwdKinematics and {a['scan_collision_s']:.3f} s in mj_collision. The native phase calls and their binding took {a['scan_phase_s']:.3f} s. The remaining {a['scan_outside_phase_s']:.3f} s includes preparing inputs, projecting and sorting discs and converting results. These timers do not isolate individual costs within that remainder.",
            "",
            f"Sampling included {a['offset_s']:.3f} s for start offsets. Across all planning stages, {a['packed_calls']:,} packed dense checks averaged {a['packed_s']:.3f} s total per scene. There were {a['rrt_calls']} motion repair calls in total. These nested times are already included above.",
            "",
            "[Scene data](profile.csv) · [Summary](summary.csv)",
        ]
    )
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
