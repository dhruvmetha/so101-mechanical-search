"""The SO-101 fixture owns exactly the cylinders in the chosen layout."""

import mujoco
import numpy as np
import pytest

from shelf_search import make_env
from shelf_search.envs.fixtures import layout, panel
from shelf_search.robots.so101.runtime.common import cylinder_size
from shelf_search.robots.so101.runtime.skills import sweep


@pytest.fixture(autouse=True)
def restore_calibration():
    size, heights = cylinder_size.current(), sweep.SWEEP_HEIGHTS_M
    try:
        yield
    finally:
        cylinder_size.use(size)
        sweep.SWEEP_HEIGHTS_M = heights


def test_panel_names_and_legacy_slots():
    for split in ("main", "pilot"):
        assert panel("so101", split) == panel("so101", split, fixture="fresh33_parked")


@pytest.mark.parametrize("slot", [1604, 13, 542, 2059])
def test_scene_model_matches_layout(slot):
    problem = make_env(robot="so101", slot=slot)
    try:
        env = problem.backend.env
        expected = set(layout("so101", slot)["positions"])
        assert problem.meta["cylinder_model"] == "active"
        assert set(env.env.cyls) == expected
        for m in (env.model, env._probe_model):
            compiled = {
                m.body(i).name
                for i in range(m.nbody)
                if m.body(i).name.startswith("cyl_")
            }
            assert compiled == expected
            assert np.count_nonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE) == len(
                expected
            )
            assert m.numeric("shelf_layout").data[5] == len(expected)
            assert m.nv == 6 + 6 * len(expected)
        assert all(
            env.model.geom(g).name != "floor" for c in env.data.contact for g in c.geom
        )
        assert env.env.layout.n_cyls == len(expected)
        q = env.data.qpos.copy()
        mujoco.mj_step(env.model, env.data)
        problem.reset()
        problem.restore(problem.root)
        np.testing.assert_array_equal(env.data.qpos, q)
    finally:
        problem.close()


def test_body_selection_preserves_nonconsecutive_names():
    model = cylinder_size.shelf_model(["cyl_gray_7", "cyl_red"])
    assert model.nv == 18
    assert model.body("cyl_gray_7").id != model.body("cyl_red").id
    with pytest.raises(KeyError):
        model.body("cyl_gray_0")


@pytest.mark.parametrize(
    "names",
    [["cyl_gray_0"], ["cyl_red", "cyl_red"], ["cyl_red", "cyl_unknown"]],
)
def test_invalid_cylinder_selection(names):
    with pytest.raises(ValueError):
        cylinder_size.shelf_model(names)


def test_historical_fixture_is_explicit():
    problem = make_env(robot="so101", slot=1604, fixture="fresh33_parked")
    try:
        assert problem.meta["cylinder_model"] == "parked"
        assert problem.backend.env.model.nv == 90
        assert len(problem.backend.env.env.cyls) == 2
    finally:
        problem.close()
