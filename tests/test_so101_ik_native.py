"""Bitwise comparisons of side-IK traces and seeded restarts."""

import mujoco
import numpy as np
import pytest

from shelf_search.robots.so101.runtime import so101_vamp
from shelf_search.robots.so101.runtime.so101sim import SHELF_SCENE_PATH, ik


@pytest.fixture(scope="module")
def model():
    try:
        _ = so101_vamp._library().so101_side_v1
    except (OSError, AttributeError):
        if so101_vamp.kernel_enabled("ik"):
            raise
        pytest.skip("build the native SO-101 side-IK kernel")
    return mujoco.MjModel.from_xml_path(str(SHELF_SCENE_PATH))


@pytest.mark.parametrize(
    "target,kwargs",
    [
        ((0.38, 0.04, 0.1), {"max_iters": 0, "restarts": 0}),
        ((0.34, -0.1, 0.13), {"max_iters": 1, "restarts": 0}),
        ((0.15, 0.0, 0.1), {"restarts": 2}),
        ((0.42, 0.12, 0.1), {"q_init": [8, 5, -6, 7, 9], "max_step": 0.12}),
        ((0.36, -0.07, 0.12), {"gripper": 0.5, "damping": 0.05}),
    ],
)
def test_solves_match_python(model, target, kwargs, monkeypatch):
    monkeypatch.setenv("SO101_KERNELS", "")
    reference, info = ik.solve_side(model, target, **kwargs)
    monkeypatch.setenv("SO101_KERNELS", "ik")
    result, actual = ik.solve_side(model, target, **kwargs)
    assert reference.tobytes() == result.tobytes()
    assert actual == info


def test_warm_trace_matches_python(model, monkeypatch):
    targets = [(0.38, y, 0.13) for y in np.linspace(-0.08, 0.08, 51)]

    def trace(setting):
        monkeypatch.setenv("SO101_KERNELS", setting)
        work = ik._SideWorkspace(model)
        seed = None
        rows = []
        for i, target in enumerate(targets):
            seed, info = ik.solve_side(
                model,
                target,
                gripper=0.2 + i * 0.003,
                q_init=seed,
                restarts=0,
                _workspace=work,
            )
            rows.append((seed, info, work.data.qpos.tobytes()))
        return [(q.tobytes(), info, positions) for q, info, positions in rows]

    assert trace("") == trace("ik")
