"""Cold and warmed complete Aware192 planning and independent physical replay."""

import sys

from probe import Allocations

from shelf_search import make_env, run
from shelf_search.benchmark import configuration
from shelf_search.robots.kuka import vamp
from shelf_search.robots.so101.runtime import so101_vamp


def exercise(robot):
    if robot == "so101":
        env = make_env(robot=robot, slot=542, seed=2311)
        library = so101_vamp
    elif robot == "kuka":
        env = make_env(
            robot="kuka_iiwa14_robotiq3f", fixture="kuka_wide", slot=13, seed=2311
        )
        library = vamp
    else:
        raise ValueError(robot)
    try:
        counter = Allocations(library._library())
        initial = env.fingerprint(env.root)
        for trial in range(2):
            counter.consume()
            row = run(env, **configuration(394))
            allocations = counter.consume()
            print(
                robot,
                trial,
                "search and replay",
                allocations,
                "search seconds",
                row["search_seconds"],
                flush=True,
            )
            assert row["ok"] and row["replays"] == 1 and row["calls"] > 0
            assert env.fingerprint(env.root) == initial
            solution = row["calls"], row["steps"], row["archive_sha"], row["replay"]
            if trial == 0:
                reference = solution
            else:
                assert solution == reference
                assert allocations == (0, 0), allocations
    finally:
        env.close()


if __name__ == "__main__":
    exercise(sys.argv[1])
