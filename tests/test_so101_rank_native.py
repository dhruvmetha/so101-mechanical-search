"""Check native SO-101 probes, indexed draws and priorities against Python."""

from types import SimpleNamespace

import numpy as np
import pytest

from shelf_search.actions import Action, DrawExhausted
from shelf_search.proposals.registry import Config, bank
from shelf_search.robots.so101.adapter import SO101
from shelf_search.robots.so101.runtime import land_samples, ranking, so101_vamp
from shelf_search.robots.so101.runtime.common import ngr
from shelf_search.robots.so101.runtime.common.shelf_env import push_start_back_distance
from shelf_search.robots.so101.runtime.land_rank import score
from shelf_search.robots.so101.runtime.skills import sweep
from shelf_search.robots.so101.runtime.so101_vamp.ranking import evaluate


@pytest.fixture
def robot(monkeypatch):
    monkeypatch.delenv("SO101_KERNELS", raising=False)
    try:
        lib = so101_vamp._library()
    except OSError:
        pytest.skip("build SO-101 native kernels")
    if not all(
        hasattr(lib, f"so101_{k}") for k in ("sample_v2", "rank_v1", "obstructions_v1")
    ):
        pytest.skip("rebuild SO-101 native kernels")
    robot = SO101(2970)
    # The fixture already records its blockers. Avoid rebuilding the pick
    # corridor while comparing independent sample and rank kernels.
    monkeypatch.setattr(ngr, "retrieval_corridor", lambda env: None)
    monkeypatch.setattr(
        ngr, "blockers", lambda env, corridor: robot.scene["blocker_names"]
    )
    try:
        yield robot
    finally:
        robot.close()


def test_scores_contact_propagation_and_order(robot, monkeypatch):
    node = robot.node(robot.root)
    rng = np.random.default_rng(72)
    draws = rng.uniform([0.30, -0.16], [0.48, 0.16], (192, 2, 2))
    steps = [Action("", tuple(a), tuple(b)) for a, b in draws]
    steps += [steps[0], Action("", (0.35, 0), (0.35, 0))]
    pairs = [step.pair for step in steps]
    paths = [
        {"blockers": node.blockers, "footprint": [(*node.positions["cyl_red"], 0.045)]},
        {
            "blockers": [],
            "footprint": rng.uniform([0.30, -0.16, 0.01], [0.48, 0.16, 0.05], (20, 3)),
        },
    ]
    pos = node.positions
    scores, risks, moves, counts = evaluate(pos, node.blockers, pairs, paths)
    expected = np.array([score(pos, node.blockers, *p) for p in pairs])
    assert scores.tobytes() == expected.tobytes()
    for i, pair in enumerate(pairs):
        moved, risk = ranking.predict(pos, *pair)
        assert risks[i] == risk
        actual = {
            name: tuple(moves[i, j, 1:])
            for j, name in enumerate(pos)
            if j and moves[i, j, 0] > 0
        }
        assert actual == moved
        for k, path in enumerate(paths):
            x, y, radius = np.asarray(path["footprint"]).T
            blocked = set(path["blockers"]) - moved.keys()
            for name, (px, py) in moved.items():
                if np.any((px - x) ** 2 + (py - y) ** 2 <= radius**2):
                    blocked.add(name)
            assert counts[k, i] == len(blocked)
    for mode, deps in (("aware", paths), ("aware", []), ("geometry", [])):
        monkeypatch.delenv("SO101_KERNELS", raising=False)
        expected_order = node.order(mode, steps, deps)
        monkeypatch.setenv("SO101_KERNELS", "rank")
        assert node.order(mode, steps, deps) == expected_order
        assert node.order(mode, [], deps) == []
    with pytest.raises(ValueError, match="footprint"):
        node.order("aware", steps, [{"blockers": [], "footprint": [[0, 0, np.nan]]}])


def test_back_distance_and_sample_state(robot, monkeypatch):
    node = robot.node(robot.root)
    model = robot.env.model
    saved = [
        a.copy()
        for a in (model.geom_margin, model.body_contype, model.body_conaffinity)
    ]
    initial = robot.env.data.qpos.copy()
    results = []
    for kernels in ("", "sample"):
        monkeypatch.setenv("SO101_KERNELS", kernels)
        rng = np.random.default_rng(19)
        back = push_start_back_distance(
            node.env,
            node.positions["cyl_gray_3"],
            -0.6,
            sweep.SWEEP_HEIGHTS_M[0],
            "cyl_gray_3",
        )
        node.metrics["redraws"] = 0
        step = node.sample("blocker", rng, None)
        results.append((back, step, node.metrics["redraws"], rng.bit_generator.state))
        for a, b in zip(
            saved, (model.geom_margin, model.body_contype, model.body_conaffinity)
        ):
            assert a.tobytes() == b.tobytes()
        assert initial.tobytes() == robot.env.data.qpos.tobytes()
    assert results[0] == results[1]


@pytest.mark.parametrize("size", [64, 192])
def test_indexed_bank_order_fallback_retries(robot, monkeypatch, size):
    # Isolate indexing and retry accounting from the expensive IK tests above.
    monkeypatch.setattr(land_samples, "push_start_back_distance", lambda *a, **kw: 0.05)
    monkeypatch.setattr(
        sweep, "sweep_between", lambda env, a, b: SimpleNamespace(refused=b[1] > a[1])
    )
    cfg = Config("aware192", robot.scene["slot"], seed=641)
    results = []
    for kernels in ("", "sample"):
        monkeypatch.setenv("SO101_KERNELS", kernels)
        node = robot.node(robot.root)
        if size == 64:
            node.blockers = []
        steps = bank(node, cfg, size)
        assert any(step.fallback for step in steps) == (size == 64)
        assert node.metrics["redraws"] > 0
        results.append((steps, node.metrics["redraws"]))
    assert results[0] == results[1]
    monkeypatch.setattr(
        sweep, "sweep_between", lambda *args: SimpleNamespace(refused=True)
    )
    node.metrics["redraws"] = 0
    with pytest.raises(DrawExhausted):
        bank(node, cfg, size)
    assert node.metrics["redraws"] == 500
