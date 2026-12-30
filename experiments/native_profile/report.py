"""Verify the exact same paired decisions before computing performance summaries."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median


def pairs(root):
    total = 2 if root.name == "pilot" else 320
    for i in range(total):
        a, b = [
            json.loads((root / mode / f"{i}.json").read_text())
            for mode in ("control", "optimized")
        ]
        assert (root / "ok" / str(i)).is_file()
        for key in ("cpu", "node", "outcome", "evidence"):
            assert a[key] == b[key], (i, key)
        assert len(a["cpu"]) == 1
        for x in a, b:
            n = x["counts"]
            assert n["physics"] == x["outcome"]["steps"]
            assert n["rank"] == n["sample"] > 0
            assert x["seconds"]["physics"] <= x["seconds"]["search"]
        assert b["counts"]["states_used"] <= b["outcome"]["calls"]
        yield a, b


def report(root):
    data = list(pairs(root))
    pilot = root.name == "pilot"
    robot = root.parent.name
    slots = [a["outcome"]["slot"] for a, b in data]
    assert len(set(slots)) == len(data)
    if pilot:
        assert len({a["cpu"][0] for a, b in data}) == 2
    else:
        assert Counter(a["outcome"]["blockers"] for a, b in data) == {
            1: 80,
            2: 80,
            3: 80,
            4: 80,
        }
        if robot == "kuka":
            history = json.loads((root.parents[2] / "history.json").read_text())
            assert set(map(str, slots)) == set(history)
            for a, b in data:
                o = a["outcome"]
                old = history[str(o["slot"])]
                assert old["layout_sha"] == a["evidence"]["layout"]
                assert all(
                    old[k] == o[k] for k in ("calls", "steps", "blockers", "depth")
                )
                assert old["plans"] == o["replays"] and old["verified"] == o["ok"]
                if o["replays"]:
                    assert old["archive"] == o["archive_sha"]
        else:
            assert slots == json.loads(
                (root.parents[2] / "so101_slots.json").read_text()
            )
    label = "Calibration only" if pilot else "Full panel"
    lines = [
        f"# {robot} paired memory and timing profile",
        "",
        f"{label}. {len(data)} pairs matched in both processes, including all action banks, orderings, grasp footprints, deterministic attempt logs, commands, successor fingerprints, archive hashes and independent replay results.",
        "",
        "Each pair ran on one pinned core. Aware192, width three, up to three straight sweeps, budget 32. Means include failures. Search includes workspace setup. Replay is separate.",
        "",
        "| Blockers | Scenes | Plans | Verified | Calls | Old s | New s | Speedup | Physics s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in (None, 1, 2, 3, 4):
        group = [
            pair for pair in data if n is None or pair[0]["outcome"]["blockers"] == n
        ]
        if not group:
            continue
        outcomes = [a["outcome"] for a, b in group]
        old, new = [
            mean(pair[j]["seconds"]["search"] for pair in group) for j in (0, 1)
        ]
        stepping = mean(b["seconds"]["physics"] for a, b in group)
        lines.append(
            f"| {n or 'all'} | {len(group)} | {sum(x['replays'] for x in outcomes)} | {sum(x['ok'] for x in outcomes)} | {mean(x['calls'] for x in outcomes):.2f} | {old:.3f} | {new:.3f} | {old / new:.2f}× | {stepping:.3f} |"
        )
    lines += ["", "| Measurement per scene | Old | New |", "|---|---:|---:|"]
    adapter_times = {
        "kuka": ("withdraw", "grasp_path"),
        "so101": ("plans", "withdraw_retrieve"),
    }
    for section, keys in (
        (
            "seconds",
            (
                "search",
                "proposals",
                "sample",
                "rank",
                "grasps",
                "footprint",
                "rrt",
                "native_fk",
                "native_collision",
                "attempt",
                "stroke",
                *adapter_times[robot],
                "physics",
                "replay",
            ),
        ),
        (
            "counts",
            (
                "cpp_new",
                "cpp_bytes",
                "maxrss_kib",
                "rrt",
                "rrt_iterations",
                "native_collision",
                "native_fk",
                "physics",
            ),
        ),
    ):
        for key in keys:
            a, b = [mean(pair[i][section].get(key, 0) for pair in data) for i in (0, 1)]
            lines.append(f"| {key} ({section}) | {a:.4f} | {b:.4f} |")
    ratios = [a["seconds"]["search"] / b["seconds"]["search"] for a, b in data]
    no_new = sum(b["counts"]["cpp_new"] == 0 for a, b in data)
    search = sum(b["seconds"]["search"] for a, b in data)
    physics = sum(b["seconds"]["physics"] for a, b in data)
    routes = sum(b["counts"].get("rrt", 0) for a, b in data)
    steps = sum(b["counts"]["physics"] for a, b in data)
    lines += [
        "",
        f"Median per-scene speedup {median(ratios):.3f}×. {no_new} of {len(data)} optimized searches issued zero measured C++ new requests.",
        "",
        f"Across the optimized panel, {steps:,} MuJoCo steps accounted for {physics / search:.1%} of search time. The route solver was called {routes:,} times.",
        "",
        "Timings overlap. Physics counts only MuJoCo steps during search. Memory counters include cold initialization through the end of search. GNU linker wrappers cover C++ new in the linked translation units, including aligned and array forms. They exclude Python, external libraries and direct C allocation. Peak RSS is process-wide through search. Both searches include the same profiling hooks.",
    ]
    rows = []
    for a, b in data:
        row = dict(**a["outcome"])
        for name, x in (("old", a), ("new", b)):
            for section in ("counts", "seconds"):
                row.update({f"{name}_{section}_{k}": v for k, v in x[section].items()})
        rows.append(row)
    with (root / "summary.csv").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=sorted(set().union(*(row.keys() for row in rows)))
        )
        w.writeheader()
        w.writerows(rows)
    (root / "RESULT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for k in ("cpp_new", "cpp_bytes"):
        before, after = [sum(p[i]["counts"][k] for p in data) for i in (0, 1)]
        if after > before:
            raise RuntimeError(
                f"{robot} whole-search {k} increased from {before} to {after}"
            )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
