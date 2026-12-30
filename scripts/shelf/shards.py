"""Create balanced, reproducible benchmark manifests. A row is one Slurm task."""

import argparse
import random
from shelf_search.benchmark import design, full_panel, panel
from shelf_search.envs.shelf import FIXTURES


def keys(phase, selected):
    if phase == "full":
        yield from full_panel(selected)
        return
    configs = design()
    for robot in ("kuka_iiwa14_robotiq3f", "so101"):
        pilot = panel(robot, "pilot")
        slots = panel(robot)
        if phase == "pilot":
            for index, row in enumerate(configs[:56]):
                yield robot, pilot[index % len(pilot)], index, 8
            for index in [112, 113, 114, 115, 138, 139, 199, 383, 431, 511, 599]:
                yield robot, pilot[3], index, 32
        elif phase == "regression":
            if robot.startswith("kuka"):
                for index in range(56):
                    yield robot, pilot[index % len(pilot)], index, 8
                for index in [112, 113, 114, 115, 138, 139, 199, 383, 431, 511, 599]:
                    yield robot, pilot[3], index, 32
            if robot == "so101":
                for index in list(range(56)) + [
                    112,
                    113,
                    114,
                    115,
                    138,
                    139,
                    199,
                    382,
                    383,
                    431,
                    511,
                    599,
                ]:
                    yield robot, slots[index % 8], index, 32


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("full", "regression", "pilot"))
    p.add_argument("shards", type=int)
    p.add_argument("--robot", choices=FIXTURES, help="required for a full run")
    args = p.parse_args()
    if (args.phase == "full") != (args.robot is not None):
        p.error(
            "select --robot for a full panel only. Pilot and regression use both robots."
        )
    rows = list(keys(args.phase, args.robot))
    if len(rows) != len(set(rows)) or not 0 < args.shards <= len(rows):
        p.error("nonunique cells or invalid shard count")
    random.Random(2311).shuffle(rows)
    for i in range(args.shards):
        print(" ".join("-".join(map(str, row)) for row in rows[i :: args.shards]))
