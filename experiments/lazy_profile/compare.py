"""Build side-by-side results for the two independently validated panels."""

import csv
import sys
from pathlib import Path
from statistics import mean, median


def compare(root):
    lines = [
        "# What changed when we delayed sweep planning?",
        "",
        "Each row compares the same layouts and controller within one robot. The two robots have different shelves and scene sets. Each group has 80 scenes. A success requires a complete independent physical replay. Search time excludes that replay and includes unsuccessful searches.",
        "",
        "|Robot|Blockers|Verified before → lazy|Gained / lost|Mean simulation calls|Mean search seconds|Speedup|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    detail = []
    changes = []
    for robot, name in [("so101", "SO-101"), ("kuka", "KUKA")]:
        path = root / robot / "full"
        with (path / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len({r["slot"] for r in rows}) == 320
        for n in ("1", "2", "3", "4", "All"):
            group = [r for r in rows if n == "All" or r["blockers"] == n]
            assert len(group) == (320 if n == "All" else 80)
            wins, losses = [
                sum(int(r["verified_delta"]) == k for r in group) for k in (1, -1)
            ]
            old, new = [
                sum(r[m + "_result"] == "verified" for r in group)
                for m in ("control", "lazy")
            ]
            assert new - old == wins - losses
            calls, lazy_calls, seconds, lazy_seconds = [
                mean(float(r[key]) for r in group)
                for key in (
                    "control_outcome_calls",
                    "lazy_outcome_calls",
                    "control_seconds_search",
                    "lazy_seconds_search",
                )
            ]
            lines.append(
                f"|{name}|{n}|{old}/{len(group)} → {new}/{len(group)}|{wins} / {losses}|{calls:.2f} → {lazy_calls:.2f}|{seconds:.2f} → {lazy_seconds:.2f}|{seconds / lazy_seconds:.2f}×|"
            )
        detail += [
            "",
            f"## {name}",
            "",
            "|Mean per input scene|Before|Lazy|",
            "|---|---:|---:|",
        ]
        for label, key in [
            ("Sweep candidates", "counts_sample"),
            ("Attempted sweeps", "counts_attempt"),
            ("Motion refusals before simulation", None),
            ("Simulation calls", "outcome_calls"),
            ("Proposal sampling and screening (s)", "seconds_sample"),
            ("Nominal grasps and blockers (s)", "seconds_grasps"),
            ("Physics during search (s)", "seconds_physics"),
            ("Search (s)", "seconds_search"),
            ("Replay and archive processing (s)", "seconds_replay"),
        ]:
            values = []
            for mode in ("control", "lazy"):
                prefix = mode + "_"
                if key is None:
                    value = mean(
                        int(r[prefix + "counts_attempt"])
                        - int(r[prefix + "outcome_calls"])
                        for r in rows
                    )
                else:
                    value = mean(float(r[prefix + key]) for r in rows)
                    if key == "counts_sample":
                        value *= 192
                values.append(value)
            detail.append(f"|{label}|{values[0]:.3f}|{values[1]:.3f}|")
        delta = median(float(r["search_seconds_saved"]) for r in rows)
        detail += [
            "",
            f"Median seconds saved per pair {delta:.4f}. [Timing breakdown and replay outcomes]({robot}/full/RESULT.md) · [All 320 pairs]({robot}/full/summary.csv)",
        ]
        for r in rows:
            if r["control_result"] != r["lazy_result"]:
                changes.append(
                    [name]
                    + [
                        r[k]
                        for k in (
                            "slot",
                            "blockers",
                            "control_result",
                            "lazy_result",
                            "control_outcome_calls",
                            "lazy_outcome_calls",
                            "control_flags",
                            "lazy_flags",
                        )
                    ]
                )
    lines += detail + [
        "",
        "[Scenes that changed outcome](changed.csv) includes transitions between a missing plan and a failed replay even when neither plan succeeded.",
        "",
        "The SO-101 comparison measures the combined effect of estimating the start offset and delaying full trajectory checks. KUKA already delayed trajectory checks, so it serves as a behavior-preserving control. The timing components above are selected measurements. See the per-robot profiles for the complete partition.",
        "",
    ]
    (root / "COMPARISON.md").write_text("\n".join(lines))
    with (root / "changed.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "robot",
                "slot",
                "blockers",
                "previous_result",
                "lazy_result",
                "previous_calls",
                "lazy_calls",
                "previous_replay_flags",
                "lazy_replay_flags",
            ]
        )
        w.writerows(changes)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
