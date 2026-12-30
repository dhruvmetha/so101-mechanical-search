"""Calibration of the SO-101 straight-sweep proposal checks."""

import math

import numpy as np
import pytest

from shelf_search.robots.so101 import lazy
from shelf_search.robots.so101.runtime import fixture
from shelf_search.robots.so101.runtime.common import cylinder_size, shelf_env
from shelf_search.robots.so101.runtime.skills import sweep


@pytest.fixture(scope="module")
def scene():
    size, heights = cylinder_size.current(), sweep.SWEEP_HEIGHTS_M
    env, _ = fixture.setup_sweep()
    try:
        yield env
    finally:
        env.close()
        cylinder_size.use(size)
        sweep.SWEEP_HEIGHTS_M = heights


@pytest.mark.parametrize("xy", [(0.37, 0.0), (0.40, 0.07)])
def test_offset_matches_traced_clearance(scene, xy):
    cylinder = "cyl_gray_0"
    scene.reset_scene(red_xy=(0.45, -0.08), gray_xys={cylinder: xy})
    pos = scene.env.cylinder_pose(cylinder)["pos"][:2]
    height = sweep.SWEEP_HEIGHTS_M[0]
    headings = tuple(map(math.radians, (0, 45, 90, -90, 112.5, -135)))
    root = fixture.root_state(scene)
    values = [lazy.distance(scene, pos, h, height, cylinder) for h in headings]
    fixture.check_root(scene, root)
    assert values[0] < values[2] < values[-1]
    reference = [
        shelf_env.push_start_back_distance(scene, pos, h, height, cylinder)
        for h in headings
    ]
    np.testing.assert_allclose(values, reference, rtol=0, atol=0.002)


def test_endpoint_checks_allow_reverse_and_reject_unreachable(scene):
    assert lazy.accepts(scene, (0.38, 0.0), (0.31, 0.0))
    assert not lazy.accepts(scene, (0.30, 0.0), (0.30, 0.0))
    assert not lazy.accepts(scene, (0.38, 0.0), (0.50, 0.0))
    corner = (scene.env.layout.back_x, scene.env.layout.half_width)
    assert scene.env.layout.on_board(corner)
    assert not lazy.accepts(scene, (0.38, 0.0), corner)
