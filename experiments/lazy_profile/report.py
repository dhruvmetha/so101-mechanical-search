"""Paired search comparison on all layouts, including misses and replay failures."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

from verify import pair


def partition(row):
    t = Counter(row["seconds"])
    post = t["withdraw_retrieve"] + t["withdraw"] + t["attempt_grasp"]
    parts = {
        "Generate and screen endpoints": t["sample"],
        "Nominal grasps and blockers": t["grasps"],
        "Rank": t["rank"],
        "Selected path and entry checks": t["attempt_path"] + t["attempt_entry"],
        "MuJoCo integration": t["physics"],
        "Sweep controls and monitoring": t["stroke"] - t["physics"],
        "Withdrawal and retrieval checks": post,
        "Other attempt work": t["attempt"]
        - t["attempt_path"]
        - t["attempt_entry"]
        - t["stroke"]
        - post,
        "Remaining search time": t["search"]
        - t["sample"]
        - t["rank"]
        - t["grasps"]
        - t["attempt"],
    }
    assert min(parts.values()) >= 0, parts
    return parts


def outcome(row):
    result = row["outcome"]
    if result["ok"]:
        return "verified"
    return "replay failed" if result["replays"] else "no plan"


def transitions(data):
    """Show both directions of change so a small net change cannot mask turnover."""
    counts = Counter((outcome(a), outcome(b)) for a, b in data)
    states = ("verified", "replay failed", "no plan")
    lines = [
        "",
        "|Control outcome|Lazy verified|Lazy replay failed|Lazy no plan|",
        "|---|---:|---:|---:|",
    ]
    for previous in states:
        cells = "|".join(str(counts[previous, current]) for current in states)
        lines.append(f"|{previous}|{cells}|")
    return lines


def report(root):
    robot = root.parent.name
    pilot = root.name == "pilot"
    previous = json.loads((root.parents[1] / "history.json").read_text())[robot][
        root.name
    ]
    assert len(previous) == (2 if pilot else 320)
    data = [pair(root, i, ref) for i, ref in enumerate(previous)]
    assert len({a["outcome"]["slot"] for a, b in data}) == len(data)
    assert {p.name for p in (root / "ok").iterdir()} == set(map(str, range(len(data))))
    if not pilot:
        assert Counter(a["outcome"]["blockers"] for a, b in data) == {
            i: 80 for i in range(1, 5)
        }
    labels = ("control", "lazy")
    lines = [
        f"# {robot} paired lazy planning",
        "",
        "Pilot only, held out from the full panel."
        if pilot
        else "Full panel, 320 paired scenes. Each blocker group has 80 scenes.",
        "",
        "Aware192, beam width three, up to three straight sweeps, 32 simulation calls. Same CPU for each pair. Means include failures. Success requires independent physical replay. Time in seconds.",
        "",
        "|Blockers|Mode|Plans|Verified|Success|Calls|Attempts|Search|Physics|Replay per scene|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in (None, 1, 2, 3, 4):
        group = [p for p in data if n is None or p[0]["outcome"]["blockers"] == n]
        if not group:
            continue
        for j, label in enumerate(labels):
            outcomes = [p[j]["outcome"] for p in group]
            success = sum(o["ok"] for o in outcomes)
            lines.append(
                f"|{n or 'All'}|{label}|{sum(o['replays'] for o in outcomes)}|{success}/{len(group)}|{success / len(group):.1%}|{mean(o['calls'] for o in outcomes):.3f}|{mean(p[j]['counts']['attempt'] for p in group):.2f}|{mean(p[j]['seconds']['search'] for p in group):.3f}|{mean(p[j]['seconds']['physics'] for p in group):.3f}|{mean(p[j]['seconds']['replay'] for p in group):.3f}|"
            )
    changes = Counter(
        (bool(a["outcome"]["ok"]), bool(b["outcome"]["ok"])) for a, b in data
    )
    old, new = [mean(p[i]["seconds"]["search"] for p in data) for i in range(2)]
    same = sum(
        a["outcome"]["archive_sha"] == b["outcome"]["archive_sha"]
        and bool(a["outcome"]["replays"])
        for a, b in data
    )
    lines += transitions(data)
    lines += [
        "",
        f"Both verified {changes[True, True]}, gained {changes[False, True]}, lost {changes[True, False]}, neither {changes[False, False]}. Identical returned plans on {same} pairs.",
        "",
        f"Speedup by mean search time {old / new:.3f}×. Median paired speedup {median(a['seconds']['search'] / b['seconds']['search'] for a, b in data):.3f}×.",
        "",
        "|Search time per scene|Control|Lazy|Lazy share|",
        "|---|---:|---:|---:|",
    ]
    parts = [[partition(r) for r in p] for p in data]
    for key in parts[0][0]:
        x, y = [mean(p[j][key] for p in parts) for j in range(2)]
        lines.append(f"|{key}|{x:.4f}|{y:.4f}|{y / new:.2%}|")
    lines += [
        "",
        "Path timing covers SO-101 trajectory construction and shelf checking, or KUKA fixture validation. KUKA path construction, post-sweep grasp generation and uninstrumented attempt work remain in other attempt work. Replay includes archive processing and is excluded from search.",
        "",
        "|Nested operations per scene|Control|Lazy|",
        "|---|---:|---:|",
    ]
    for key in (
        "offset",
        "endpoint",
        "proposal_path",
        "attempt_path",
        "attempt_entry",
        "footprint",
        "rrt",
        "native_collision",
        "withdraw",
        "attempt_grasp",
        "withdraw_retrieve",
        "physics",
        "sample",
        "checked_strokes",
        "cpp_new",
        "maxrss_kib",
    ):
        for section in ("seconds", "counts"):
            vals = [mean(p[i][section].get(key, 0) for p in data) for i in range(2)]
            if any(vals):
                lines.append(f"|{key} ({section})|{vals[0]:.4f}|{vals[1]:.4f}|")
    lines += [
        "",
        "All control layouts, decisions, commands, successor hashes and replay results match Study 58. Each simulated stroke passed the full path and entry gates. KUKA must match the reference exactly. SO-101 can choose different sweeps. Nested timings overlap.",
        "",
    ]
    rows = []
    for p in data:
        row = {"slot": p[0]["outcome"]["slot"], "blockers": p[0]["outcome"]["blockers"]}
        for mode, r in zip(labels, p):
            row[f"{mode}_result"] = outcome(r)
            for section in ("outcome", "counts", "seconds", "stages"):
                row.update({f"{mode}_{section}_{k}": v for k, v in r[section].items()})
            row[f"{mode}_flags"] = json.dumps(r["flags"])
        row["verified_delta"] = int(p[1]["outcome"]["ok"]) - int(p[0]["outcome"]["ok"])
        row["sim_call_delta"] = p[1]["outcome"]["calls"] - p[0]["outcome"]["calls"]
        row["search_seconds_saved"] = (
            p[0]["seconds"]["search"] - p[1]["seconds"]["search"]
        )
        rows.append(row)
    with (root / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)
    (root / "RESULT.md").write_text("\n".join(lines))
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    report(directory)
    run = directory.parents[1]
    if directory.name == "full" and all(
        (run / robot / "full" / "RESULT.md").exists() for robot in ("kuka", "so101")
    ):
        from compare import compare

        compare(run)
