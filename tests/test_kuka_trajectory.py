"""The native KUKA generator must reproduce the complete 100 Hz command stream."""

import numpy as np
import pytest

from shelf_search.robots.kuka import motion, routes, vamp
from shelf_search.robots.kuka.model import Refusal, Scene
from shelf_search.robots.kuka.vamp import trajectory


@pytest.fixture(autouse=True)
def trajectory_library(monkeypatch):
    monkeypatch.delenv("KUKA_SIMD", raising=False)
    monkeypatch.delenv("KUKA_KERNELS", raising=False)
    try:
        lib = vamp._library()
    except OSError:
        pytest.skip("KUKA library not built")
    if not hasattr(lib, "iiwa_trajectory_v1"):
        pytest.skip("rebuild native KUKA library")


def assert_same_plan(actual, reference):
    for (phase, rows), (name, expected) in zip(actual, reference, strict=True):
        assert phase == name
        assert rows.shape == expected.shape
        assert rows.dtype == expected.dtype
        # Signed zero and one-ulp differences matter for replay and cache keys.
        np.testing.assert_array_equal(rows.view(np.uint64), expected.view(np.uint64))


def test_pick_bank_matches_scalar_commands(monkeypatch):
    scene = Scene()
    xy = np.array([[1.032718, -0.0832]])
    reference = list(routes.grasps(scene, xy))
    monkeypatch.setenv("KUKA_KERNELS", "trajectory")
    # Comparing the scalar path to itself would otherwise also pass.
    monkeypatch.setattr(motion, "ik", lambda *args: pytest.fail("scalar IK invoked"))
    for (name, plan), (key, expected) in zip(
        routes.grasps(scene, xy), reference, strict=True
    ):
        assert name == key
        assert_same_plan(plan, expected)


def test_linear_sweep_and_reversed_exit_match_scalar_commands(monkeypatch):
    posture = routes.Posture(roll=0.041)
    a, b = np.array([0.967, 0.063]), np.array([1.012, -0.027])
    reference = posture.stroke(a, b)
    monkeypatch.setenv("KUKA_KERNELS", "trajectory")
    for plan, expected in zip(posture.stroke(a, b), reference, strict=True):
        assert_same_plan(plan, expected)


def test_single_sample_and_signed_zero():
    start = (0.68, -0.0, 0.38, -0.03, 0.58)
    end = (0.82, -0.0, 0.39, 0.06, 0.61)
    specs = [("single", start, end, 0), ("cross", start, end, 0.58001)]
    expected = [motion.segment(*spec) for spec in specs]
    assert_same_plan(trajectory.segments(specs), expected)


@pytest.mark.parametrize(
    "first, second, reason",
    [(0.42, 1.05, "joint_limit"), (1.05, 0.42, "reach")],
)
def test_first_invalid_waypoint_determines_refusal(first, second, reason):
    a = (first, 0.0, 0.38, 0.0, 0.58)
    b = (second, 0.0, 0.38, 0.0, 0.58)
    spec = ("invalid", a, b, 0.01)
    with pytest.raises(Refusal, match=reason):
        motion.segment(*spec)
    with pytest.raises(Refusal, match=reason):
        trajectory.segments([spec])
