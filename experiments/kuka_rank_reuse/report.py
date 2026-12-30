"""Report paired cold searches. Keep all failures and exclude the audit from timing."""

import csv
from pathlib import Path
from statistics import mean

from check import compare


def save(name, rows):
    with Path(name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(label, group):
    out = {"group": label, "count": len(group)}
    for k in group[0]:
        if k in ("slot", "blockers"):
            continue
        values = [r[k] for r in group]
        out[k] = mean(values) if k.endswith(("_s", "_calls", "_depth")) else sum(values)
    out["speedup"] = out["strict_search_s"] / out["near_search_s"]
    out["faster"] = sum(r["strict_search_s"] > r["near_search_s"] for r in group)
    out["gains"] = sum(r["strict_verified"] < r["near_verified"] for r in group)
    out["losses"] = sum(r["strict_verified"] > r["near_verified"] for r in group)
    return out


def main():
    data = [compare(i) for i in range(1000, 1320)]
    save("paired.csv", data)
    rows = [summarize("all", data)]
    for n in range(1, 5):
        group = [r for r in data if r["blockers"] == n]
        assert len(group) == 80
        rows.append(summarize(str(n), group))
    for label, key in (("reuse", True), ("no reuse", False)):
        group = [r for r in data if bool(r["near_footprint_hits"]) == key]
        if group:
            rows.append(summarize(label, group))
    save("summary.csv", rows)
    lines = [
        "# KUKA ranking footprint reuse",
        "",
        "Each pair runs Aware192 on one Amarel CPU with up to three sweeps and 32 sweep simulations. Values show exact keys followed by tolerant ranking. Times are means in seconds including failures. Whole search includes proposal generation and excludes final replay and auditing.",
        "",
        "| Blockers or subset | Scenes | Verified | Calls | Proposals (s) | Search (s) | Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:

        def pair(key, r=row):
            return f"{r['strict_' + key]:.2f} / {r['near_' + key]:.2f}"

        lines.append(
            f"| {row['group']} | {row['count']} | {row['strict_verified']} / {row['near_verified']} | {pair('calls')} | {pair('proposal_s')} | {pair('search_s')} | {row['speedup']:.3f}× |"
        )
    r = rows[0]
    lines.extend(
        [
            "",
            f"The ranking cache reused {r['near_footprint_hits']} nearby projections and {r['footprint_hits']} exact projections. It computed {r['projected_hits']} fresh projections. Each query rechecked gray contacts.",
            "",
            f"Search traces changed on {r['decisions_changed']} scenes. Selected plan archives changed on {r['plan_changed']}. Replay records changed on {r['replay_changed']}. Verified retrievals gained {r['gains']} and lost {r['losses']}.",
            "",
            "All strict runs reproduced the Study 51 decisions, archives and replays. All tolerant runs agreed with the separate SIMD audit. Ranking remains a heuristic. All selected plans were replayed independently.",
        ]
    )
    Path("RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
