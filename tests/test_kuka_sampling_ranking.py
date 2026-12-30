"""Bit parity for the independent KUKA sample and rank kernels."""

from dataclasses import replace

import numpy as np
import pytest

from shelf_search.actions import Action
from shelf_search.proposals.registry import Config, bank
from shelf_search.robots.kuka import vamp
from shelf_search.robots.kuka.adapter import Kuka
from shelf_search.robots.kuka.ranking import Ranking
from shelf_search.robots.kuka.vamp.ranking import evaluate


@pytest.fixture(autouse=True)
def kernels(monkeypatch):
    monkeypatch.delenv("KUKA_KERNELS", raising=False)
    try:
        lib = vamp._library()
    except OSError:
        pytest.skip("build KUKA native kernels")
    if not all(
        hasattr(lib, f"iiwa_{k}_v1") for k in ("sample", "rank", "obstructions")
    ):
        pytest.skip("rebuild KUKA native kernels")


@pytest.mark.parametrize(
    "fixture,slot,size", [("kuka_wide", 3, 192), ("kuka02", 1604, 64)]
)
def test_bank_rng_order_redraws_and_state(monkeypatch, fixture, slot, size):
    robot = Kuka(slot, fixture=fixture)
    cfg = Config("aware192", slot, seed=641)
    state = replace(robot.root, pose=robot.root.pose.copy())
    # A non-upright gray tests the fixed transform used by the offset kernel.
    angle = 0.035
    state.pose[-4:] = [np.cos(angle), np.sin(angle), 0, 0]
    reference = robot.node(state)
    monkeypatch.setenv("KUKA_KERNELS", "sample")
    native = robot.node(state)
    if size == 64:
        native.c.blockers = reference.c.blockers = []
    expected = bank(reference, cfg, size)
    data = native.c.d
    saved = data.qpos.tobytes(), data.geom_xpos.tobytes()
    actual = bank(native, cfg, size)
    assert saved == (data.qpos.tobytes(), data.geom_xpos.tobytes())
    assert actual == expected
    assert (
        np.array([a.pair for a in actual]).tobytes()
        == np.array([a.pair for a in expected]).tobytes()
    )
    assert native.metrics["redraws"] == reference.metrics["redraws"] > 0
    assert any(a.fallback for a in actual) == (size == 64)


def test_rank_score_displacements_and_order(monkeypatch):
    robot = Kuka(3, fixture="kuka_wide")
    c = robot.node(robot.root).c
    r = Ranking(c)
    rng = np.random.default_rng(48)
    draws = rng.uniform([0.91, -0.3], [1.16, 0.3], size=(192, 2, 2))
    steps = [Action("", tuple(a), tuple(b)) for a, b in draws]
    steps.extend([steps[0], Action("", (0.95, 0.1), (0.95, 0.1))])
    pairs = [s.pair for s in steps]
    paths = [
        {"blockers": list(c.blockers), "footprint": [(*c.positions["o0"], 0.06)]},
        {
            "blockers": [],
            "footprint": rng.uniform([0.91, -0.3, 0.01], [1.16, 0.3, 0.05], (100, 3)),
        },
    ]
    scores, risks, moves, counts = evaluate(r, pairs, paths)
    expected = np.array([r.score(c.positions, c.blockers, *p) for p in pairs])
    assert scores.tobytes() == expected.tobytes()
    for i, pair in enumerate(pairs):
        moved, risk = r.predict(c.positions, *pair)
        assert risks[i] == risk
        actual = {
            n: tuple(moves[i, j, 1:])
            for j, n in enumerate(c.positions)
            if j and moves[i, j, 0] > 0
        }
        assert actual == moved
        for k, path in enumerate(paths):
            x, y, radius = np.asarray(path["footprint"]).T
            blocked = set(path["blockers"]) - moved.keys()
            for name, (px, py) in moved.items():
                if np.any((px - x) ** 2 + (py - y) ** 2 <= radius ** 2):
                    blocked.add(name)
            assert counts[k, i] == len(blocked)
    for mode, deps in (("aware", paths), ("aware", []), ("geometry", [])):
        monkeypatch.delenv("KUKA_KERNELS", raising=False)
        expected_order = r.order(mode, steps, deps)
        monkeypatch.setenv("KUKA_KERNELS", "rank")
        assert r.order(mode, steps, deps) == expected_order
        assert r.order(mode, [], deps) == []


def test_rank_rejects_nonfinite_inputs(monkeypatch):
    robot = Kuka(0, fixture="kuka_wide")
    node = robot.node(robot.root)
    monkeypatch.setenv("KUKA_KERNELS", "rank")
    step = Action("", (0.96, 0.04), (1.12, 0.04))
    with pytest.raises(ValueError, match="footprint"):
        node.order("aware", [step], [{"footprint": [[1, 2, np.nan]], "blockers": []}])
    with pytest.raises(ValueError, match="finite"):
        node.order("geometry", [replace(step, end_xy=(np.nan, 0.0))], [])
    node.positions["o0"] = (np.nan, 0.0)
    with pytest.raises(ValueError, match="positions"):
        node.order("geometry", [step], [])
