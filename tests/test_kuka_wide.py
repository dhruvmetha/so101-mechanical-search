"""Changing the KUKA fixture must change both planning and execution geometry."""

import numpy as np
import pytest

from shelf_search import make_env
from shelf_search.envs.fixtures import layout, panel

KUKA = "kuka_iiwa14_robotiq3f"


def test_wide_shelf_reaches_planner_and_simulator():
    env = make_env(robot=KUKA, slot=0, fixture="kuka_wide")
    try:
        assert env.meta["fixture"] == "kuka_wide"
        model = env.backend.m
        assert env.node(env.root).proposals().floor == pytest.approx(
            (0.91, 1.16, -0.30, 0.30)
        )
        np.testing.assert_allclose(model.geom("floor").size[:2], [0.125, 0.30])
        roof = model.geom("roof")
        assert roof.pos[2] - roof.size[2] == pytest.approx(0.55)
        np.testing.assert_allclose(model.geom("o0").size[:2], [0.035, 0.060])
        assert set(env.node(env.root).proposals().positions) == {
            f"o{i}" for i in range(len(env.meta["xy"]))
        }
    finally:
        env.close()


def test_wide_panel_has_no_overlapping_or_unvalidated_layouts():
    slots = panel(KUKA, "pilot", fixture="kuka_wide")
    assert len(slots) == 32
    main = panel(KUKA, fixture="kuka_wide")
    assert len(main) == 320 and set(slots).isdisjoint(main)
    counts = [layout(KUKA, i, fixture="kuka_wide")["blockers"] for i in main]
    assert [counts.count(i) for i in range(1, 5)] == [80] * 4
    for slot in slots + main:
        scene = layout(KUKA, slot, fixture="kuka_wide")
        assert (
            scene["red_only"] and scene["direct_flags"] and scene["blocked_grasps"] >= 5
        )
        xy = np.array(scene["xy"])
        assert np.all((xy[:, 0] >= 0.945) & (xy[:, 0] <= 1.125))
        assert np.all(abs(xy[:, 1]) <= 0.265)
        a, b = np.triu_indices(len(xy), 1)
        assert min(np.linalg.norm(xy[a] - xy[b], axis=1)) > 0.07


def test_fixture_selection_is_robot_specific_and_preserves_kuka02():
    with pytest.raises(ValueError):
        make_env(robot="so101", slot=0, fixture="kuka_wide")
    with pytest.raises(ValueError):
        make_env(robot=KUKA, slot=1604, fixture="kuka_wide")
    original = make_env(robot=KUKA, slot=1604)
    try:
        assert original.meta["fixture"] == "kuka02"
        np.testing.assert_allclose(
            original.backend.m.geom("floor").size[:2], [0.10, 0.20]
        )
        np.testing.assert_allclose(
            original.backend.m.geom("o0").size[:2], [0.0225, 0.05]
        )
    finally:
        original.close()


def test_cli_identifies_wide_fixture(monkeypatch, capsys):
    import json

    from shelf_search.__main__ import main

    monkeypatch.setattr(
        "sys.argv",
        ["shelf_search", KUKA, "0", "4", "--fixture", "kuka_wide", "--budget", "1"],
    )
    main()
    assert json.loads(capsys.readouterr().out)["fixture"] == "kuka_wide"
