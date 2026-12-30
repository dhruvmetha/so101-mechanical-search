"""Compare native SO-101 search to the independent Python substep monitor."""

from unittest.mock import patch

import numpy as np
import pytest

from shelf_search.robots.so101.runtime import fixture, release, scoring, so101_vamp
from shelf_search.robots.so101.runtime.commands import StrokeControl
from shelf_search.robots.so101.runtime.common import cylinder_size, retrieval_check
from shelf_search.robots.so101.runtime.skills import sweep
from shelf_search.robots.so101.runtime.so101sim import side_primitives
from shelf_search.robots.so101.runtime.stroke import StrokeEvaluator, pose_arm


@pytest.fixture(scope="module")
def scene():
    try:
        _ = so101_vamp._library().so101_stroke_v2
    except (OSError, AttributeError):
        if so101_vamp.kernel_enabled("stroke"):
            raise
        pytest.skip("build the native SO-101 stroke kernel")
    size, heights = cylinder_size.current(), sweep.SWEEP_HEIGHTS_M
    env, _ = fixture.setup_sweep()
    try:
        yield env
    finally:
        env.close()
        cylinder_size.use(size)
        sweep.SWEEP_HEIGHTS_M = heights


def run(env, rows, control, monkeypatch, setting):
    monkeypatch.setenv("SO101_KERNELS", setting)
    evaluator = StrokeEvaluator(
        env, disengage=control == StrokeControl.LINEAR, stroke_control=control
    )
    log = evaluator.log
    if evaluator.disengage:
        log.release_start = len(rows)
        rows = np.vstack((rows, release.reverse(rows)))
    out = {"frames": 0}
    with (
        retrieval_check.simulation_copy(env),
        patch.object(env.env, "_apply", log.apply),
        patch.object(env, "on_frame", None),
    ):
        reason = evaluator._stroke(rows, out)
        state = retrieval_check.snapshot(env)
    return reason, out, log, state


@pytest.mark.parametrize(
    "case", ["gray", "red", "miss", "recontact", "topple", "hold", "off_board", "shelf"]
)
def test_isolated_matches_replay_monitor(scene, case, monkeypatch):
    env = scene
    monkeypatch.setenv("SO101_KERNELS", "")
    red, gray = (0.45, 0.08), (0.38, 0)
    if case == "red":
        red, gray = gray, red
    if case == "miss":
        gray = (0.38, 0.1)
    env.reset_scene(red_xy=red, gray_xys={"cyl_gray_0": gray})
    plan = sweep.sweep_between(env, (0.38, -0.06), (0.38, 0))
    assert not plan.refused
    full = side_primitives.bridge(
        env.model, env.geo, env.env.joint_state, plan.trajectory
    )
    first, last = scoring.stroke_frames(env, plan, bridged=full)
    pose_arm(env, full[first - 1])
    rows = full[first:last].copy()
    if case == "off_board":
        env.data.qpos[env.env._qadr["cyl_gray_0"]] = 0.27
    if case == "shelf":
        rows[:] = [0, 500, 0, 0, 0, -10]
    if case == "topple":
        env.data.qpos[
            env.env._qadr["cyl_gray_0"] + 3 : env.env._qadr["cyl_gray_0"] + 7
        ] = [0.8, 0.6, 0, 0]
    if case == "recontact":
        rows[-9:-3] = rows[-1]
        rows[-3:] = rows[0]
    control = StrokeControl.HOLD if case == "hold" else StrokeControl.LINEAR
    result, out, log, state = run(env, rows, control, monkeypatch, "")
    actual, stats, trace, final = run(env, rows, control, monkeypatch, "stroke")
    if case == "gray":
        assert result is None and out["settled"]
    elif case == "red":
        assert result == ("stroke_red", None)
    elif case == "miss":
        assert result == ("stroke_miss", None)
    elif case == "recontact":
        assert result == ("stroke_abort", "separation_contact")
    elif case == "off_board":
        assert result == ("stroke_abort", "left the shelf: cyl_gray_0")
    elif case == "topple":
        assert result == ("stroke_abort", "toppled: cyl_gray_0")
    elif case == "shelf":
        assert result[1].startswith("hit the shelf")
    assert (actual, stats) == (result, out)
    for field in (
        "bits",
        "events",
        "peak",
        "velocity2",
        "sin2",
        "jam",
        "last",
        "speeds",
        "first_object",
        "first_phase",
        "release_pairs",
        "backoff_violation",
    ):
        assert getattr(log, field) == getattr(trace, field), field
    np.testing.assert_array_equal(log.last_tip, trace.last_tip)
    np.testing.assert_array_equal(log.force, trace.force)
    assert state.inner == final.inner
    assert state.outer["_last_grip"] == final.outer["_last_grip"]
    assert state.data.time == final.data.time
    for field in ("qpos", "qvel", "ctrl", "qacc_warmstart", "act"):
        assert (
            getattr(state.data, field).tobytes() == getattr(final.data, field).tobytes()
        ), field


def test_invalid_commands_rejected_before_stepping(scene, monkeypatch):
    monkeypatch.setenv("SO101_KERNELS", "stroke")
    evaluator = StrokeEvaluator(scene)
    start = scene.data.time
    with (
        patch.object(scene, "on_frame", None),
        pytest.raises(ValueError, match="six columns"),
    ):
        evaluator._stroke(np.zeros((1, 5)), {"frames": 0})
    assert scene.data.time == start
