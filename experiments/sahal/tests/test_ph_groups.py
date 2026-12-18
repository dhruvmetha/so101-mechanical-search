"""Unit tests for common/ph_groups.py on hand-made layouts (no MuJoCo). Distances in metres.

    experiments/sahal/.venv/bin/python experiments/sahal/tests/test_ph_groups.py     # or pytest, if installed
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/sahal

from common import ph_groups  # noqa: E402

TOLERANCE_M = 1e-12
NU_M = ph_groups.PERSISTENCE_M


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE_M


def test_merge_radii_line() -> None:
    """Three points on a line, 0.03 and 0.05 apart: merges at 0.03 then 0.05 (the 0.08 pair adds nothing)."""
    points = [(0.0, 0.0), (0.03, 0.0), (0.08, 0.0)]
    merges = ph_groups.merge_radii(points)
    assert len(merges) == 2 and close(merges[0], 0.03) and close(merges[1], 0.05), merges


def test_groups_at_two_clusters() -> None:
    """Two pairs 0.02 apart, 0.20 between the pairs: two groups at 0.05, one at 0.20 (inclusive)."""
    points = [(0.0, 0.0), (0.02, 0.0), (0.22, 0.0), (0.24, 0.0)]
    assert ph_groups.groups_at(points, 0.05) == [[0, 1], [2, 3]]
    assert ph_groups.groups_at(points, 0.20) == [[0, 1, 2, 3]]
    assert ph_groups.groups_at(points, 0.0) == [[0], [1], [2], [3]]


def test_persistent_radii_and_nu() -> None:
    """Merges at 0.02, 0.025 and 0.20: [0, 0.02) 4 groups, [0.02, 0.025) 3 (shorter than nu, dropped), [0.025, 0.20)
    2, [0.20, inf) 1."""
    points = [(0.0, 0.0), (0.02, 0.0), (0.22, 0.0), (0.245, 0.0)]
    radii = ph_groups.persistent_radii(points)
    assert [r.n_groups for r in radii] == [4, 2, 1], radii
    assert close(radii[1].radius_m, 0.025) and close(radii[1].until_m, 0.20)
    assert math.isinf(radii[2].until_m)


def test_min_radius_clips() -> None:
    """With h = 0.18: the 2-group interval [0.025, 0.20) is clipped to [0.18, 0.20), 2 cm >= nu, so kept from 0.18;
    with h = 0.19 only 1 cm is left, so it is dropped and the single group (from its merge at 0.20) is all."""
    points = [(0.0, 0.0), (0.02, 0.0), (0.22, 0.0), (0.245, 0.0)]
    kept = ph_groups.persistent_radii(points, min_radius_m=0.18)
    assert [r.n_groups for r in kept] == [2, 1] and close(kept[0].radius_m, 0.18), kept
    dropped = ph_groups.persistent_radii(points, min_radius_m=0.19)
    assert [r.n_groups for r in dropped] == [1] and close(dropped[0].radius_m, 0.20), dropped


def test_single_and_empty() -> None:
    """One point: one group from h on, forever. No points: nothing."""
    radii = ph_groups.persistent_radii([(0.1, 0.2)], min_radius_m=0.11)
    assert len(radii) == 1 and radii[0].n_groups == 1 and close(radii[0].radius_m, 0.11)
    assert ph_groups.persistent_radii([]) == [] and ph_groups.merge_radii([]) == []
    assert ph_groups.groups_at([], 0.1) == []


def test_triangle_and_min_radius_rule() -> None:
    """An equilateral triangle merges twice at its side; the shelf's h (1.1 w + 2 r) for w 6 cm, r 2.25 cm."""
    side = 0.05
    points = [(0.0, 0.0), (side, 0.0), (side / 2, side * math.sqrt(3) / 2)]
    merges = ph_groups.merge_radii(points)
    assert all(close(m, side) for m in merges) and len(merges) == 2
    assert [r.n_groups for r in ph_groups.persistent_radii(points)] == [3, 1]
    assert close(ph_groups.min_radius_m(0.06, 0.0225), 0.111)
    assert NU_M == 0.015


def test_singletons() -> None:
    points = [(0.0, 0.0), (0.05, 0.0), (0.2, 0.0)]
    single = ph_groups.singletons(points)
    assert single.radius_m == 0.0 and close(single.until_m, 0.05) and single.n_groups == 3
    assert ph_groups.groups_at(points, single.radius_m) == [[0], [1], [2]]
    assert ph_groups.singletons([(0.0, 0.0)]).until_m == math.inf


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
