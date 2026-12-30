"""Summarize only complete within-robot comparisons and distinguish work from cost."""

import json
import sys
from pathlib import Path
from statistics import mean, median

from report import report, stages, write_csv


def compare(root):
    lines = [
        "# Paired results on the frozen 320-scene panels",
        "",
        "The two robots use different shelves and scene sets. All before and after comparisons pair the same layout within each robot. Every replay, decision, command, successor and simulation call count matched the frozen lazy run.",
        "",
        "|Robot|Plans|Verified|Calls per scene|Before (s)|After (s)|Speedup|Physics (s)|Replay (s)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    costs = [
        "",
        "## Where the time goes",
        "",
        "The first four rows separate the number of simulated sweeps, their duration in steps and the time per step. Physics time per scene is their product. The grasp total includes the blocker scan. The per-bank cost divides this total by the number of banks evaluated. Neither replay nor setup is included in search.",
        "",
        "|Metric|SO-101 before|SO-101 after|KUKA before|KUKA after|",
        "|---|---:|---:|---:|---:|",
    ]
    measurements = {}
    review = []
    detail = []
    for robot, name in (("so101", "SO-101"), ("kuka", "KUKA")):
        base = root / robot / "full"
        report(base)
        rows = [
            [json.loads((base / m / f"{i}.json").read_text()) for i in range(320)]
            for m in ("control", "optimized")
        ]
        b = rows[1]
        for side in rows:

            def total(k, section="seconds", side=side):
                return sum(x[section].get(k, 0) for x in side)

            calls = total("calls", "outcome")
            steps = total("physics", "counts")
            assert steps == total("steps", "outcome") and calls == total(
                "checked_strokes", "counts"
            )
            values = {
                "Sweep calls per scene": calls / 320,
                "Physics steps per sweep": steps / calls,
                "Microseconds per physics step": 1e6 * total("physics") / steps,
                "Seconds of physics per scene": total("physics") / 320,
                "Physics share (%)": 100 * total("physics") / total("search"),
                "Grasp banks per scene": total("grasps", "counts") / 320,
                "Seconds per grasp bank": total("grasps") / total("grasps", "counts"),
                "Seconds for grasps and blockers per scene": total("grasps") / 320,
                "Seconds of search outside physics": (
                    total("search") - total("physics")
                )
                / 320,
                "Seconds per returned replay": total("replay")
                / total("replays", "outcome"),
            }
            for k, v in values.items():
                measurements.setdefault(k, []).append(v)
        physics, replay = [
            mean(row["seconds"].get(k, 0) for row in b) for k in ("physics", "replay")
        ]
        t0, t1 = [mean(x["seconds"]["search"] for x in side) for side in rows]
        outputs = [x["outcome"] for x in b]
        lines.append(
            f"|{name}|{sum(o['replays'] for o in outputs)}|{sum(o['ok'] for o in outputs)}/320|{mean(o['calls'] for o in outputs):.3f}|{t0:.3f}|{t1:.3f}|{t0 / t1:.3f}×|{physics:.3f}|{replay:.3f}|"
        )
        parts = [[stages(x) for x in side] for side in rows]
        for key in parts[0][0]:
            delta = [v[key] - u[key] for u, v in zip(*parts)]
            detail.append(
                {
                    "robot": name,
                    "stage": key,
                    "before_s": mean(x[key] for x in parts[0]),
                    "after_s": mean(x[key] for x in parts[1]),
                    "mean_change_s": mean(delta),
                    "median_change_s": median(delta),
                    "largest_increase_slot": outputs[delta.index(max(delta))]["slot"],
                    "largest_increase_s": max(delta),
                }
            )
        notes = (
            (base / "RESULT.md")
            .read_text()
            .split("## Timing review")[-1]
            .strip()
            .splitlines()
        )
        review.extend([f"- {name} {msg}" for msg in notes[1:] if msg])
    costs.extend(
        "|" + k + "|" + "|".join(f"{v:.3f}" for v in vals) + "|"
        for k, vals in measurements.items()
    )
    write_csv(root / "stages.csv", detail)
    lines += costs + [
        "",
        "## Review of stage timings",
        "",
        *review,
        "",
        "[SO-101 profile](so101/full/RESULT.md) · [KUKA profile](kuka/full/RESULT.md) · [Per-stage changes](stages.csv)",
        "",
    ]
    (root / "COMPARISON.md").write_text("\n".join(lines))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
