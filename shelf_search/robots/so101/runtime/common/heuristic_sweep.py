"""Single sweeps given as (start, end) on the shelf floor: a simplified I-M4M-style heuristic and a random baseline.

Heuristic: for each blocker of the red's retrieval corridor (`common.ngr`), sweep it sideways out of the corridor,
to the robot's left or right (perpendicular to the corridor). The stroke starts just behind the blocker on the side
opposite the push (the skill's own start distance, `push_start_back_distance`, which keeps the arm clear of that
cylinder on the way in) and ends so the blocker would end EDGE_PAST_M past the corridor's edge. Two blockers roughly
side by side across the corridor (their positions along it within ALIGN_TOLERANCE_RADII radii) also get one sweep
that pushes the nearer into the farther and both out. Each such aimed sweep gives NOISY_COPIES candidates, their
start and end each with Gaussian noise of NOISE_SIGMA_M per axis; a candidate with a noisy point off the reachable
floor is dropped. The rest are ranked by a geometric prediction (no
simulation): every cylinder whose centre passes within CARRY_EXTRA_M + r of the stroke line, ahead of the start and
reached by the jaws, is carried to the stroke's end (the first with its centre the aimed cylinder's contact offset
in front of the jaw midpoint, the next touching it, and so on); then the corridor
overlap left, summed over the grays, ranks them (least first), with a stroke that would push the red, or push a
gray off the reachable floor, put last.

Random baseline: start and end uniform over the reachable floor, kept if the stroke is LENGTH_RANGE_M long and not
toward the robot (the sweep skill refuses those anyway).

The reachable floor: the board inset by FLOOR_INSET_M from the side and back walls (the closed jaws' half width,
about 1.5 cm, plus 5 mm). The sweep skill's IK and path check still refuse some strokes there; callers take the next
candidate or draw again, and count it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from shelf_search.robots.so101.runtime.common.ngr import Corridor
from shelf_search.robots.so101.runtime.common.shelf_env import (
    PUSH_START_GAP_M,
    push_start_back_distance,
)
from shelf_search.robots.so101.runtime.skills import sweep as sweep_skill
from shelf_search.robots.so101.runtime.so101sim import shelf_layout
from shelf_search.robots.so101.runtime.so101sim.primitives import Unreachable
from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET

NOISE_SIGMA_M = 0.025  # Gaussian noise on each axis of the start and the end (I-M4M-style sampling around a guess)
NOISY_COPIES = (
    10  # noisy candidates per aimed sweep; the geometric prediction picks among them
)
EDGE_PAST_M = 0.03  # the pushed blocker is aimed this far past the corridor's edge (sideways sweeps fall 15-18%
#                     short, study 05; 2 cm in study 13's first quick test)
ALIGN_TOLERANCE_RADII = 1.0  # two blockers within this many radii along the corridor get a sweep through both
CARRY_EXTRA_M = 0.01  # a cylinder whose centre passes within r + this of the stroke line is carried by the jaws
FLOOR_INSET_M = (
    0.02  # reachable floor: the board inset this far from the side and back walls
)
LENGTH_RANGE_M = (0.02, 0.12)  # random baseline: stroke length, as in studies 10 to 12
SIDES = {
    "left": 1.0,
    "right": -1.0,
}  # push direction along the corridor's `across` axis


@dataclass(frozen=True)
class Floor:
    """The reachable floor: a rectangle in world x, y (metres)."""

    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float

    def contains(self, xy: np.ndarray) -> bool:
        return bool(
            self.x_min_m <= xy[0] <= self.x_max_m
            and self.y_min_m <= xy[1] <= self.y_max_m
        )


@dataclass(frozen=True)
class Candidate:
    """One sweep: which blockers it aims at, which way, the noiseless and the noisy start and end (world xy, m), and
    its geometric prediction (corridor overlap left summed over the grays, m; red pushed; a gray pushed off the
    floor). `rank_key` orders candidates, best first."""

    cylinders: tuple[str, ...]
    side: str
    aimed_start_xy: tuple[float, float]
    aimed_end_xy: tuple[float, float]
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    contact_offset_m: (
        float  # jaw midpoint to the centre of a cylinder it pushes, along the stroke
    )
    overlap_left_m: float = math.inf
    pushes_red: bool = False
    pushes_off_floor: bool = False

    @property
    def rank_key(self) -> tuple[bool, bool, float]:
        return self.pushes_red, self.pushes_off_floor, self.overlap_left_m


def reachable_floor(layout) -> Floor:
    return Floor(
        layout.front_x,
        layout.back_x - FLOOR_INSET_M,
        -layout.half_width + FLOOR_INSET_M,
        layout.half_width - FLOOR_INSET_M,
    )


def heuristic_candidates(
    env, corridor: Corridor, blocker_names: list[str], rng: np.random.Generator
) -> list[Candidate]:
    """Every candidate sweep for these blockers, noisy, on the reachable floor, best first. Draws noise for every
    aimed candidate in a fixed order, so the random stream does not depend on what is dropped."""
    floor = reachable_floor(env.env.layout)
    aimed = [
        c
        for name in blocker_names
        for side in SIDES
        if (c := _aim(env, corridor, (name,), side))
    ]
    aimed += [
        c
        for pair in _aligned_pairs(env, corridor, blocker_names)
        for side in SIDES
        if (c := _aim(env, corridor, pair, side))
    ]
    kept = []
    for candidate in aimed:
        for _ in range(NOISY_COPIES):
            start = np.asarray(candidate.aimed_start_xy) + rng.normal(
                0.0, NOISE_SIGMA_M, 2
            )
            end = np.asarray(candidate.aimed_end_xy) + rng.normal(0.0, NOISE_SIGMA_M, 2)
            if floor.contains(start) and floor.contains(end):
                kept.append(
                    _predicted(
                        env,
                        corridor,
                        replace(candidate, start_xy=tuple(start), end_xy=tuple(end)),
                    )
                )
    return sorted(kept, key=lambda c: c.rank_key)


def random_points(
    rng: np.random.Generator, floor: Floor
) -> tuple[np.ndarray, np.ndarray, int]:
    """Start and end uniform over the floor, redrawn until the stroke is LENGTH_RANGE_M long and not toward the
    robot. Returns (start, end, draws rejected)."""
    rejected = 0
    while True:
        start, end = (
            np.array(
                [
                    rng.uniform(floor.x_min_m, floor.x_max_m),
                    rng.uniform(floor.y_min_m, floor.y_max_m),
                ]
            )
            for _ in range(2)
        )
        delta = end - start
        length = float(np.linalg.norm(delta))
        if LENGTH_RANGE_M[0] <= length <= LENGTH_RANGE_M[
            1
        ] and not sweep_skill.toward_robot(math.atan2(delta[1], delta[0])):
            return start, end, rejected
        rejected += 1


def _aligned_pairs(env, corridor: Corridor, names: list[str]) -> list[tuple[str, str]]:
    radius = shelf_layout.CYL_RADIUS
    along = {
        n: corridor.coordinates(env.env.cylinder_pose(n)["pos"][:2])[0] for n in names
    }
    return [
        (a, b)
        for a, b in combinations(names, 2)
        if abs(along[a] - along[b]) <= ALIGN_TOLERANCE_RADII * radius
    ]


def _aim(
    env, corridor: Corridor, cylinders: tuple[str, ...], side: str
) -> Candidate | None:
    """The noiseless sweep pushing `cylinders` (one, or two side by side) to `side` out of the corridor; None if the
    start behind the first is unreachable."""
    radius = shelf_layout.CYL_RADIUS
    sign = SIDES[side]
    push = sign * corridor.across
    heading = math.atan2(push[1], push[0])
    xy = {n: env.env.cylinder_pose(n)["pos"][:2].copy() for n in cylinders}
    across = {
        n: corridor.coordinates(xy[n])[1] * sign for n in cylinders
    }  # position along the push
    first, last = min(cylinders, key=across.get), max(cylinders, key=across.get)
    try:
        back = push_start_back_distance(
            env, xy[first], heading, sweep_skill.SWEEP_HEIGHTS_M[0], cylinder=first
        )
    except Unreachable:
        return None
    edge = (
        corridor.left_l_m if sign > 0 else -corridor.right_l_m
    )  # the corridor's edge, along the push
    gap_between = across[last] - across[first] - 2 * radius if last != first else 0.0
    travel = max(0.0, edge + radius + EDGE_PAST_M - across[last]) + max(
        0.0, gap_between
    )
    start = xy[first] - back * push
    end = start + (travel + PUSH_START_GAP_M) * push
    return Candidate(
        cylinders,
        side,
        tuple(start),
        tuple(end),
        tuple(start),
        tuple(end),
        back - PUSH_START_GAP_M,
    )


def _predicted(env, corridor: Corridor, candidate: Candidate) -> Candidate:
    """Fill in the geometric prediction: carry every cylinder the jaws reach along the stroke, stacked in front."""
    inner = env.env
    radius = shelf_layout.CYL_RADIUS
    floor = reachable_floor(inner.layout)
    start, end = np.asarray(candidate.start_xy), np.asarray(candidate.end_xy)
    length = float(np.linalg.norm(end - start))
    direction = (end - start) / length
    positions = {n: inner.cylinder_pose(n)["pos"][:2].copy() for n in inner.cyls}
    ahead = sorted(
        (float((xy - start) @ direction), n)
        for n, xy in positions.items()
        if (xy - start) @ direction > 0
        and abs(float((xy - start) @ np.array([-direction[1], direction[0]])))
        <= radius + CARRY_EXTRA_M
    )
    stacked = (
        0.0  # how far the carried cylinders so far push the next one's centre ahead
    )
    pushes_red = pushes_off = False
    for along, name in ahead:
        reach = (
            length + candidate.contact_offset_m + stacked
        )  # where this one's centre ends if the jaws reach it
        if along >= reach:
            break
        positions[name] = start + reach * direction
        stacked += 2 * radius
        pushes_red |= name == TARGET
        pushes_off |= not floor.contains(positions[name])
    overlap = sum(
        max(0.0, corridor.overlap_m(positions[n], radius)) for n in inner.grays
    )
    return replace(
        candidate,
        overlap_left_m=overlap,
        pushes_red=pushes_red,
        pushes_off_floor=pushes_off,
    )
