"""Produce full-panel scores. Partial, duplicate and off-design evaluations are errors."""

import argparse
import csv
import gzip
from pathlib import Path
from shelf_search.benchmark import design, panel
from shelf_search.envs.fixtures import layout
from shelf_search.evaluation.records import grouped


def main(folder, robot):
    slots = panel(robot)
    expected = {}
    for slot in slots:
        scene = layout(robot, slot)
        expected[slot] = (
            len(scene["blocker_names"]) if robot == "so101" else scene["blockers"]
        )
    rows = []
    for f in sorted((folder / "compact").glob("*.csv.gz")):
        with gzip.open(f, "rt") as stream:
            for row in csv.DictReader(stream):
                if (
                    row["robot"] != robot
                    or int(row["blockers"]) != expected[int(row["slot"])]
                    or int(row["budget"]) != 32
                    or int(row["seed"]) != 2311
                ):
                    raise ValueError(f"unexpected environment in {f}")
                rows.append(row)
    scores = grouped(rows, slots, range(len(design())))
    with (folder / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)
    lines = [
        f"# {robot} shelf retrieval",
        "",
        f"Verified {len(rows):,} distinct searches on {len(slots)} layouts. Each row below is the best observed configuration in its block by independent replay success. Ties use fewer calls, then shorter search time. These are descriptive results on the evaluation panel.",
        "",
        "|Block|Max sweeps|Method|Traversal|Plans|Verified|Mean calls|Mean search (s)|Mean stroke physics (s)|Mean replay (s)|",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for block, h in [
        ("baseline", 1),
        ("baseline", 2),
        ("baseline", 3),
        ("controlled", 2),
        ("controlled", 3),
    ]:
        group = [
            x
            for x in scores
            if x["group"] == "all"
            and int(x["max_depth"]) == h
            and x["controlled"] == str(block == "controlled")
        ]
        x = min(
            group, key=lambda r: (-r["verified"], r["mean_calls"], r["mean_search_s"])
        )
        lines.append(
            f"|{block}|{h}|{x['method']}|{x['traversal']}|{x['plans']}|{x['verified']}/{len(slots)} ({x['success_pct']:.2f}%)|{x['mean_calls']:.2f}|{x['mean_search_s']:.2f}|{x['mean_stroke_s']:.2f}|{x['mean_replay_s']:.2f}|"
        )
    lines.extend(
        [
            "",
            "See [all configurations and blocker groups](scores.csv). Search includes proposals, geometric checks and sweep physics. Replay is separate. Means include all scenes, including searches with zero calls. Stage counts are attempts. Each verified result requires clean MuJoCo replay.",
        ]
    )
    (folder / "RESULT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("robot")
    args = parser.parse_args()
    main(args.folder, args.robot)
