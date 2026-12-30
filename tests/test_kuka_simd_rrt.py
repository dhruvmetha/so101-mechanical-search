"""Differential tests for the optional native iiwa/3F checker."""

import mujoco as mj
import numpy as np
import pytest

from shelf_search.robots.kuka import vamp
from shelf_search.robots.kuka.dynamics import Objects
from shelf_search.robots.kuka.model import Refusal, Scene, build, ik
from shelf_search.robots.kuka.motion import pick
from shelf_search.robots.kuka.routes import Checks, _rules, joints
from shelf_search.robots.kuka.vamp import dense


@pytest.fixture(scope="module")
def clutter():
    try:
        lib = vamp._library()
    except OSError as exc:
        pytest.skip(f"Build the KUKA VAMP library first ({exc})")
    if not hasattr(lib, "iiwa_dense_v1"):
        pytest.skip("Rebuild the KUKA VAMP library with SIMD support")
    xy = [[0.96, 0], [0.95, -0.12], [1.04, 0.13]]
    scene = Scene()
    model = build(scene, xy)
    return model, scene, pick(scene, xy, 0.069)


@pytest.mark.parametrize("phase", ["approach", "pull", "detour"])
def test_rrt_matches_reference(clutter, monkeypatch, phase):
    model, scene, plan = clutter
    checks = Checks(model, scene, Objects.read(mj.MjData(model)), seed=0)
    payload = checks.attachment(plan[3][1][-1])
    held = (
        model.geom("o0").id,
        model.body("palm").id,
        *payload,
        model.geom("floor").id,
    )
    attached = phase == "pull"
    rows = plan[5 if attached else 1][1]
    start, goal = rows[[0, -1], :7]
    if phase == "detour":
        # The straight joint-space edge crosses a cylinder in the bay.
        start, goal = (ik(0.76, y, 0.389) for y in (-0.065, 0.065))
    opening = checks.q if attached else rows[0, 7]
    checks.forward(joints(np.r_[start, opening]), payload if attached else None)
    for mode, audit in [("0", "0"), ("1", "1"), ("1", "0")]:
        monkeypatch.setenv("KUKA_SIMD", mode)
        monkeypatch.setenv("KUKA_SIMD_AUDIT", audit)
        path, log = vamp.solve(
            model,
            checks.d.qpos,
            start,
            goal,
            attachment=held if attached else None,
            iterations=30,
        )
        assert log["status"] == "path" and log["checks"] > 8
        if phase == "detour":
            assert log["iterations"] > 0
        if mode == "0":
            reference = path, log
        else:
            np.testing.assert_array_equal(path, reference[0])
            assert log == reference[1]


@pytest.mark.parametrize("attached", [False, True])
def test_randomized_clutter_first_invalid_lane(clutter, monkeypatch, attached):
    model, scene, plan = clutter
    checks = Checks(model, scene, Objects.read(mj.MjData(model)), seed=0)
    payload = checks.attachment(plan[3][1][-1]) if attached else None
    phase = "pull" if attached else "approach"
    rules = _rules(tuple(checks.tags), attached, attached)
    min_z = checks.base[2] + 0.004 if attached else -np.inf
    safe = joints(plan[5 if attached else 1][1][0])
    if attached:
        safe[7:] = [checks.q, -checks.q] * 3
    checks.check(safe, phase, payload)
    rng = np.random.default_rng(837)
    candidates = rng.uniform(*model.jnt_range[:13].T, (64, 13))
    candidates[:32] = np.clip(
        safe + rng.normal(0, 0.012, size=(32, 13)), *model.jnt_range[:13].T
    )
    monkeypatch.setenv("KUKA_SIMD_AUDIT", "1")
    invalid_lanes = set()
    valid = 0
    with dense.statistics() as stats:
        for i, q in enumerate(candidates):
            # The endpoints are always exact. Exercise all four interior lanes.
            rows = np.tile(safe, (6, 1))
            index = i % 4 + 1
            rows[index] = q
            expected = len(rows)
            try:
                checks.check(q, phase, payload)
                if checks.d.qpos[15] < min_z:
                    raise Refusal("payload_low")
                valid += 1
            except Refusal:
                expected = index
                invalid_lanes.add(index % 4)
            checks.d.qpos[13:20] = checks.base
            actual = dense.validate(
                model, checks.d, rows, rules, payload, attached, min_z
            )
            assert actual == expected
    assert invalid_lanes == set(range(4))
    assert valid > 0
    assert stats["certified"] > 0
