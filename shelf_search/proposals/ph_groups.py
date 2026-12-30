"""0-dimensional persistent homology of points in the plane (the corridor's blocker centres), by single linkage.

After Vieira et al., "Persistent Homology for Effective Non-Prehensile Manipulation" (ICRA 2022): grow a radius r
and join two points once their distance is at most r (the Vietoris-Rips filtration; Ripser reports the same 0-dim
deaths). Groups are the connected components. Single linkage with union-find over the edges sorted by length gives
the radii where two groups merge (the minimum spanning tree's edge lengths, the 0-dim death times). Between two
consecutive merges the number of groups stays the same; a radius is persistent when that count holds for at least
`persistence_m` (the paper's nu). Radii below `min_radius_m` (the paper's h, the centre distance at which the gripper
no longer fits between two objects) are left out: an interval that starts below h counts from h, and must still last
nu from there. "Radius" throughout is this centre-to-centre distance, not a ball's radius.

No MuJoCo: unit tests in tests/test_ph_groups.py.

    radii = persistent_radii(points, min_radius_m=h)     # ascending; radii[0] is the finest grouping allowed
    groups = groups_at(points, radii[0].radius_m)          # lists of point indices
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

PERSISTENCE_M = 0.015  # the paper's nu: the number of groups must stay the same over at least this much radius
GRIPPER_WIDTH_FACTOR = 1.1  # the paper's h = 1.1 x gripper width + 2 x object radius


@dataclass(frozen=True)
class PersistentRadius:
    """A radius at which the grouping is persistent: from `radius_m` (inclusive) to `until_m` (the next merge,
    exclusive; inf after the last) there are `n_groups` groups."""

    radius_m: float
    until_m: float
    n_groups: int

    @property
    def persistence_m(self) -> float:
        return self.until_m - self.radius_m


def min_radius_m(gripper_width_m: float, cylinder_radius_m: float) -> float:
    """The paper's h: two centres closer than this leave no room for the gripper (with 10% to spare) between them."""
    return GRIPPER_WIDTH_FACTOR * gripper_width_m + 2 * cylinder_radius_m


def merge_radii(points: np.ndarray) -> list[float]:
    """The radii at which two groups merge, ascending (n - 1 values for n points; Ripser's finite 0-dim deaths)."""
    points = _as_points(points)
    parent = list(range(len(points)))
    merges = []
    for length, i, j in _edges(points):
        if _union(parent, i, j):
            merges.append(length)
    return merges


def persistent_radii(
    points: np.ndarray, min_radius_m: float = 0.0, persistence_m: float = PERSISTENCE_M
) -> list[PersistentRadius]:
    """Every interval of constant group count, clipped to start at `min_radius_m`, lasting at least
    `persistence_m`; ascending. Empty for no points; one point (or the last, single group) lasts forever."""
    n = len(_as_points(points))
    if n == 0:
        return []
    merges = merge_radii(points)
    starts, ends = [0.0, *merges], [*merges, math.inf]
    found = []
    for k, (start, end) in enumerate(zip(starts, ends)):
        start = max(start, min_radius_m)
        if end - start >= persistence_m:
            found.append(PersistentRadius(start, end, n - k))
    return found


def singletons(points: np.ndarray) -> PersistentRadius:
    """Radius 0, every point its own group (grouping switched off), until the first merge. No persistence test: it
    stands in for the persistent radii, not one of them."""
    merges = merge_radii(points)
    return PersistentRadius(
        0.0, merges[0] if merges else math.inf, len(_as_points(points))
    )


def groups_at(points: np.ndarray, radius_m: float) -> list[list[int]]:
    """The groups (lists of point indices, each ascending) when points at most `radius_m` apart are joined;
    ordered by their first index."""
    points = _as_points(points)
    parent = list(range(len(points)))
    for length, i, j in _edges(points):
        if length > radius_m:
            break
        _union(parent, i, j)
    groups: dict[int, list[int]] = {}
    for i in range(len(points)):
        groups.setdefault(_find(parent, i), []).append(i)
    return sorted(groups.values())


def _as_points(points) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)


def _edges(points: np.ndarray) -> list[tuple[float, int, int]]:
    """Every pair (distance, i, j), shortest first; ties by index, so results don't depend on float order."""
    return sorted(
        (float(np.linalg.norm(points[i] - points[j])), i, j)
        for i, j in combinations(range(len(points)), 2)
    )


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _union(parent: list[int], i: int, j: int) -> bool:
    """Join the groups of i and j; False if they were already one."""
    root_i, root_j = _find(parent, i), _find(parent, j)
    if root_i == root_j:
        return False
    parent[max(root_i, root_j)] = min(root_i, root_j)
    return True
