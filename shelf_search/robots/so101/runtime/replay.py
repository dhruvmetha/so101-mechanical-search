"""Depth-limited shelf search. Evaluate every stroke once and replay from reset."""

import math
from ....actions import DirectPlan
from unittest.mock import patch
from shelf_search.robots.so101.runtime import scoring
from shelf_search.robots.so101.runtime.common import measures
from shelf_search.robots.so101.runtime.so101sim import rest
from shelf_search.robots.so101.runtime.so101sim.shelf import (
    TOPPLE_DEG,
    SETTLE_MAX_FRAMES,
)


import numpy as np
from shelf_search.robots.so101.runtime.common import ngr, retrieval_check
from shelf_search.robots.so101.runtime.commands import frozen_retrieval


def play_prefix(env, prefix):
    """Track a complete intermediate sweep under physics without a pick or reset."""
    rows, first, cut, extra, wait = prefix
    log = scoring.Monitor(env, stroke_control="linear")
    log.phase = "sweep"
    log.first = first
    log.last = cut + extra + wait
    log.release_start = cut
    quiet = 0
    with (
        patch.object(env.env, "_apply", log.apply),
        patch.object(env, "on_frame", None),
    ):
        for i, row in enumerate(rows):
            term, info = env._frame(row)
            if term:
                return info.get("failure") or "terminated"
            if i == cut - 1 and not log.bits["stroke"] & scoring.GRAY:
                return "miss"
            if cut + extra <= i < log.last:
                quiet = quiet + 1 if env.env.at_rest() else 0
        for _ in range(SETTLE_MAX_FRAMES):
            term, info = env._frame(rows[-1])
            if term:
                return info.get("failure") or "terminated"
            if env.env.settled():
                break
    env.env._steps = 0
    if log.bits["entry"] & (scoring.RED | scoring.GRAY):
        return "entry"
    if log.bits["stroke"] & scoring.RED:
        return "target"
    if log.backoff_violation:
        return "separation_contact"
    if quiet < rest.REST_FRAMES:
        return "unsettled"
    if log.bits["exit"] & (scoring.RED | scoring.GRAY):
        return "exit"
    if log.tilt > TOPPLE_DEG:
        return "topple"
    if measures.is_blowup(log.peak, math.sqrt(log.velocity2)):
        return "glitch"
    if measures.is_wall_jam(log.jam, None):
        return "jam"
    return None


def rank(env, snapshot):
    with retrieval_check.simulation_copy(env):
        retrieval_check.restore(env, snapshot)
        corridor = ngr.retrieval_corridor(env)
        if corridor is None:
            return 1.0
        return sum(
            max(
                0,
                corridor.overlap_m(
                    env.env.cylinder_pose(g)["pos"][:2],
                    env.model.geom_size[env.env._geom[g], 0],
                ),
            )
            for g in env.env.grays
        )


def replay(env, sequence, path):
    if isinstance(sequence, DirectPlan):
        pick, pull = sequence.pick, sequence.pull
        sequence = ()
    else:
        pick, pull = sequence[-1][1]
    arrays = dict(pick=pick, pull=pull)
    for i, ((rows, first, cut, extra, wait), _) in enumerate(sequence):
        arrays[f"push{i}"] = rows
        arrays[f"phase{i}"] = [first, cut, extra, wait]
    with open(path, "xb") as stream:
        np.savez_compressed(stream, **arrays)
    with (
        np.load(path, allow_pickle=False) as frozen,
        retrieval_check.simulation_copy(env),
    ):
        for i in range(len(sequence)):
            failure = play_prefix(
                env, (frozen[f"push{i}"], *map(int, frozen[f"phase{i}"]))
            )
            if failure:
                return False, [f"push{i + 1}/{failure}"]
        with frozen_retrieval(frozen["pick"], frozen["pull"]):
            result = scoring.Evaluator(env)(None)
        return result["clean"], [] if result["clean"] else [
            result["reason"] or result["stage"]
        ]
