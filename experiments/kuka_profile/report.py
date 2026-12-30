"""Summarize wall time from Study 53 without counting nested timers twice."""

import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

LABELS = {
    "scan_position": "MuJoCo position and collision queries along candidate grasp paths",
    "scan_other": "Other path scanning, contact processing and footprint projection",
    "bank_trajectory": "Generate nominal grasp trajectories",
    "bank_plan": "Check nominal grasps with gray cylinders parked",
    "bank_other": "Other grasp preparation and cache management",
    "rank": "Score and order sweep candidates",
    "sample": "Generate proposals and other proposal work",
    "entry": "Check sweep starts, generate paths and validate entry",
    "physics": "MuJoCo physics stepping during sweep and release",
    "monitor": "Monitor contacts and settling in Monitor.step",
    "stroke_other": "Other sweep execution including controls and checks",
    "leave": "Validate withdrawal",
    "trajectory": "Generate post-sweep grasp trajectories",
    "grasp": "Validate post-sweep grasps and extraction",
    "after_other": "Other successor processing",
    "other": "Node setup, traversal and remaining work",
}


def load(slot):
    data = json.loads(Path(f"records/{slot}.json").read_text())
    row, control = data["record"], data["control"]
    t, n = Counter(data["seconds"]), Counter(data["counts"])
    assert slot == row["slot"] and row["blockers"] == slot % 4 + 1
    assert row["steps"] == n["stroke_physics"] == n["stroke_monitor"]
    assert row["replay_steps"] == n["replay_physics"] == n["replay_monitor"]
    proposal, stroke = row["proposal_s"], row["stroke_s"]
    parts = {
        "scan_position": t["scan_position"],
        "scan_other": t["scan_scan"] - t["scan_position"],
        "bank_trajectory": t["bank_trajectory"],
        "bank_plan": t["bank_plan"],
        "bank_other": t["bank_total"]
        - t["scan_scan"]
        - t["bank_trajectory"]
        - t["bank_plan"],
        "rank": t["rank_total"],
        "sample": proposal - t["bank_total"] - t["rank_total"],
        "entry": t["entry"],
        "physics": t["stroke_physics"],
        "monitor": t["stroke_monitor"],
        "stroke_other": stroke - t["stroke_physics"] - t["stroke_monitor"],
        "leave": t["after_leave"],
        "trajectory": t["after_trajectory"],
        "grasp": t["after_grasp"],
        "after_other": t["after"]
        - t["after_leave"]
        - t["after_trajectory"]
        - t["after_grasp"],
        "other": row["search_s"] - proposal - stroke - t["entry"] - t["after"],
    }
    assert parts.keys() == LABELS.keys() and min(parts.values()) >= -1e-5
    assert isclose(sum(parts.values()), row["search_s"])
    phases = ["entry", "after", "bank"]
    return {
        **{
            k: row[k]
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
                "proposal_s",
                "stroke_s",
                "replay_s",
            )
        },
        **{"control_" + k: v for k, v in control.items()},
        **{k + "_s": v for k, v in parts.items()},
        "scan_s": t["scan_scan"],
        "bank_s": t["bank_total"],
        "after_s": t["after"],
        "replay_physics_s": t["replay_physics"],
        "estimated_control_physics_s": control["stroke_s"]
        * t["stroke_physics"]
        / stroke
        if stroke
        else 0,
        "est_control_replay_physics_s": control["replay_s"]
        * t["replay_physics"]
        / row["replay_s"]
        if row["plans"]
        else 0,
        "banks": n["bank_total"],
        "scans": n["scan_scan"],
        "scan_positions": n["scan_position"],
        "grasp_tries": n["after_grasp"],
        "withdrawals": n["after_leave"],
        "rrt_calls": sum(n[p + "_rrt"] for p in phases),
        "rrt_s": sum(t[p + "_rrt"] for p in phases),
        "packed_s": sum(t[p + "_packed"] for p in phases),
    }


def save(name, rows):
    with Path(name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(label, rows):
    return {
        "group": label,
        "scenes": len(rows),
        **{
            k: mean(r[k] for r in rows) if k.endswith("_s") else sum(r[k] for r in rows)
            for k in rows[0]
            if k not in ("slot", "blockers")
        },
    }


def main():
    data = [load(i) for i in range(1000, 1320)]
    rows = [summary("all", data)]
    for b in range(1, 5):
        group = [r for r in data if r["blockers"] == b]
        assert len(group) == 80
        rows.append(summary(str(b), group))
    a = rows[0]
    assert (a["calls"], a["plans"], a["verified"]) == (2817, 235, 223)
    save("profile.csv", data)
    save("summary.csv", rows)
    search = a["search_s"]
    lines = [
        "# KUKA Aware192 wall time on 320 scenes",
        "",
        "Amarel, one CPU per scene. Beam width 3, up to three straight sweeps and 32 simulations. Means include failures. Search excludes environment construction and final replay. All attempts, plans, replay results, native counters and step counts passed the comparison with Study 52.",
        "",
        f"The original mean search took {a['control_search_s']:.3f} s. The timed repeat took {search:.3f} s. The rows below partition the repeat into non-overlapping stages. Residuals include timer overhead.",
        "",
        "| Search operation | Mean seconds | Share |",
        "|---|---:|---:|",
    ]
    for key, label in LABELS.items():
        x = a[key + "_s"]
        lines.append(f"| {label} | {x:.3f} | {100 * x / search:.2f}% |")
    lines.extend(
        [
            f"| **Whole search** | **{search:.3f}** | **100%** |",
            "",
            "## Physical simulation",
            "",
            "The full sweep includes the physics steps, commands, contact handling, release and safety checks. The MuJoCo column measures wall time inside mj_step, including its Python binding. Dividing total seconds by total calls weights every sweep equally.",
            "",
            "| Initial blockers | Calls per scene | Search (s) | Whole sweep execution (s) | MuJoCo (s) | MuJoCo share | Final replay (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for g in rows:
        lines.append(
            f"| {g['group']} | {g['calls'] / g['scenes']:.2f} | {g['search_s']:.2f} | {g['stroke_s']:.2f} | {g['physics_s']:.2f} | {100 * g['physics_s'] / g['search_s']:.1f}% | {g['replay_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"Search used {a['calls']:,} sweeps and {a['steps']:,} physical steps. Each sweep averaged {320 * a['stroke_s'] / a['calls']:.3f} s including {320 * a['physics_s'] / a['calls']:.3f} s inside mj_step.",
            "",
            f"Final replay took {a['replay_s']:.3f} s averaged over all scenes and {a['replay_s'] * 320 / a['plans']:.3f} s per replayed plan. Of the per-scene replay time, {a['replay_physics_s']:.3f} s was spent in mj_step.",
            "",
            f"Applying each scene’s measured fraction of sweep execution in mj_step to its original sweep time gives an estimate of {a['estimated_control_physics_s']:.3f} s of the original {a['control_search_s']:.3f} s. The original run timed whole sweeps only.",
            "",
            "## Geometric work",
            "",
            f"The ranker scanned {a['scans']:,} paths in {a['banks']:,} sets of candidate grasps and made {a['scan_positions']:,} mj_fwdPosition calls during those scans. They compute geometry without advancing time. The planner tried {a['grasp_tries']:,} grasps after sweeps.",
            "",
            f"Across the stages above, dense packed path checks averaged {a['packed_s']:.3f} s per scene and VAMP repair calls averaged {a['rrt_s']:.3f} s ({a['rrt_calls']:,} calls total). These are nested times already included above.",
            "",
            "[Scene timings](profile.csv) · [Blocker summaries](summary.csv)",
        ]
    )
    Path("RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
