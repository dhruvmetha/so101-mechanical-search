"""Compare cost and success separately across a change of physical environment."""

import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

from experiments.active_profile.verify import pair
from experiments.grasp_profile.report import stages, write_csv


def outcome(row):
    o = row["outcome"]
    return "verified" if o["ok"] else ("replay failure" if o["replays"] else "no plan")


def describe(i, old, new, root):
    a, b = old["details"], new["details"]
    poses = a["poses"]
    shift = max(math.dist(poses[g][:3], b["poses"][g][:3]) for g in poses)
    cross = json.loads((root / "ok" / str(i)).read_text())["legacy_replay_on_active"]
    lost = old["outcome"]["ok"] and not new["outcome"]["ok"]
    assert bool(cross) == lost
    row = {
        "slot": old["outcome"]["slot"],
        "blockers": old["outcome"]["blockers"],
        "cylinders": a["active"],
        "reset_delta_m": shift,
        "reset_identical": poses == b["poses"],
        "root_grasps_match": a["first_grasps"] == b["first_grasps"],
        "root_order_match": a["first_bank"] == b["first_bank"],
        "old_plan_replay": cross["ok"] if cross else None,
        "old_plan_flags": str(cross["flags"]) if cross else None,
    }
    for label, item in (("old", old), ("new", new)):
        row[label] = outcome(item)
        row[label + "_flags"] = " ".join(item["flags"])
        row[label + "_floor"] = item["details"]["floor_contacts"]
        for k in ("steps", "calls", "depth", "archive_sha"):
            row[label + "_" + k] = item["outcome"][k]
        for k in ("physics", "search", "replay"):
            row[label + "_" + k] = item["seconds"].get(k, 0.0)
        row[label + "_outside_physics"] = (
            row[label + "_search"] - row[label + "_physics"]
        )
        for k, v in stages(item).items():
            row[label + "_" + k] = v
    return row


def report(root):
    pilot = root.name == "pilot"
    n = 2 if pilot else 320
    refs = json.loads((root.parents[1] / "history.json").read_text())["so101"][
        root.name
    ]
    assert len(refs) == n
    assert {x.name for x in (root / "ok").iterdir()} == set(map(str, range(n)))
    pairs = [pair(root, i, ref) for i, ref in enumerate(refs)]
    rows = [describe(i, a, b, root) for i, (a, b) in enumerate(pairs)]
    assert len({r["slot"] for r in rows}) == n
    if not pilot:
        assert Counter(r["blockers"] for r in rows) == {k: 80 for k in range(1, 5)}
    write_csv(root / "summary.csv", rows)
    changed = [r for r in rows if r["old"] != r["new"]]
    write_csv(root / "changed.csv", changed)
    lines = [
        "# SO-101 corrected cylinder model",
        "",
        "Two held-out pilot layouts. The separate SIMD audit matched the new run."
        if pilot
        else "Full panel of 320 frozen layouts. Each group has 80 layouts. Both runs use the same CPU core per pair, native binary, Aware192 beam search, width 3, at most three sweeps and 32 physical sweep calls. Each returned plan receives one independent replay. The legacy run reproduces Study 60 on every layout.",
        "",
        "## Retrieval",
        "",
        "|Blockers|Model|Scenes|No plan|Replay failed|Verified|Success|Calls|Search (s)|Physics (s)|Replay (s)|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in (None, 1, 2, 3, 4):
        group = [r for r in rows if k is None or r["blockers"] == k]
        if not group:
            continue
        for label, name in (("old", "14 bodies"), ("new", "Active only")):
            counts = Counter(r[label] for r in group)
            values = [
                mean(r[f"{label}_{key}"] for r in group)
                for key in ("calls", "search", "physics", "replay")
            ]
            lines.append(
                f"|{k or 'All'}|{name}|{len(group)}|{counts['no plan']}|{counts['replay failure']}|{counts['verified']}|{counts['verified'] / len(group):.1%}|"
                + "|".join(f"{v:.3f}" for v in values)
                + "|"
            )
    losses = [r for r in rows if r["old"] == "verified" and r["new"] != "verified"]
    wins = [r for r in rows if r["new"] == "verified" and r["old"] != "verified"]
    common = [r for r in rows if r["old_archive_sha"] and r["new_archive_sha"]]
    lines += [
        "",
        f"Gained {len(wins)} verified retrievals and lost {len(losses)}. Of the losses, {sum(r['old_plan_replay'] for r in losses)} still worked when the old commands were replayed on the new model. These extra diagnostics are outside all measured times and success counts. {sum(r['old_archive_sha'] == r['new_archive_sha'] for r in common)} of {len(common)} pairs returning a plan on both sides had identical archives.",
        "",
        "|Old outcome|New verified|New replay failed|New no plan|",
        "|---|---:|---:|---:|",
    ]
    states = ("verified", "replay failure", "no plan")
    for state in states:
        hist = Counter(r["new"] for r in rows if r["old"] == state)
        lines.append("|" + state + "|" + "|".join(str(hist[s]) for s in states) + "|")
    lines += [
        "",
        "## Cost",
        "",
        "Search includes unsuccessful attempts. Replay and setup are outside search. Times below are means per layout except where indicated. Step time is the total time in mj_step divided by total search steps. Physics can change subsequent decisions, so the two searches can perform different work.",
        "",
        "|Metric|14 bodies|Active only|",
        "|---|---:|---:|",
    ]
    for field in ("calls", "steps", "search", "physics", "outside_physics", "replay"):
        x, y = [mean(r[f"{m}_{field}"] for r in rows) for m in ("old", "new")]
        lines.append(f"|{field}|{x:.4f}|{y:.4f}|")
    times = [
        1e6 * sum(r[m + "_physics"] for r in rows) / sum(r[m + "_steps"] for r in rows)
        for m in ("old", "new")
    ]
    saved = [r["old_search"] - r["new_search"] for r in rows]
    speed = sum(r["old_search"] for r in rows) / sum(r["new_search"] for r in rows)
    matched = [
        r for r in rows
        if r["old_steps"] == r["new_steps"] and r["old_calls"] == r["new_calls"]
    ]
    lines += [
        f"|Microseconds per step|{times[0]:.2f}|{times[1]:.2f}|",
        "",
        f"Mean search speedup {speed:.3f}×. Median paired savings {median(saved):.3f} s. "
        f"Time per physical step fell by {1 - times[1] / times[0]:.1%}.",
    ]
    if matched:
        times_matched = [
            mean(r[f"{label}_search"] for r in matched) for label in ("old", "new")
        ]
        lines += [
            "",
            f"On the {len(matched)} pairs with equal simulation calls and step counts, "
            f"mean search time went from {times_matched[0]:.3f} to {times_matched[1]:.3f} s. "
            "Matching counts do not establish identical trajectories.",
        ]
    lines += [
        "",
        "|Search stage|Before (s)|After (s)|",
        "|---|---:|---:|",
    ]
    for k in stages(pairs[0][0]):
        x, y = [mean(r[f"{label}_{k}"] for r in rows) for label in ("old", "new")]
        lines.append(f"|{k}|{x:.4f}|{y:.4f}|")
    lines += [
        "",
        "## Reset and search checks",
        "",
        f"All corrected scenes contain exactly their listed cylinders with zero floor contacts at reset. Initial active poses were numerically identical on {sum(r['reset_identical'] for r in rows)}/{n} layouts. Maximum center shift was {max(r['reset_delta_m'] for r in rows):.5g} m. Initial grasp records agreed on {sum(r['root_grasps_match'] for r in rows)}/{n}, and the first ordered proposal banks on {sum(r['root_order_match'] for r in rows)}/{n}.",
        "",
        "Grasp and proposal comparisons use exact digests. A minute coordinate change can change a digest without changing the ordering.",
        "",
        "## Unsuccessful searches on the corrected model",
        "",
        f"Of {sum(r['new'] == 'no plan' for r in rows)} searches that returned no plan, "
        f"{sum(r['new'] == 'no plan' and r['new_calls'] == 32 for r in rows)} reached the 32-call cap.",
        "",
        "|Replay failure flags|Scenes|",
        "|---|---:|",
        *[
            f"|{flag}|{count}|"
            for flag, count in Counter(
                r["new_flags"] for r in rows if r["new"] == "replay failure"
            ).most_common()
        ],
        "",
        "[Paired scene results](summary.csv) · [Outcome changes](changed.csv)",
        "",
    ]
    (root / "RESULT.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
