"""Differential tests of isolated execution against the replay integrator."""

import mujoco as mj
import numpy as np
import pytest

from shelf_search.robots.kuka import vamp
from shelf_search.robots.kuka.dynamics import Objects, execute
from shelf_search.robots.kuka.model import Scene, build
from shelf_search.robots.kuka.routes import Posture


@pytest.fixture(scope="module")
def scene():
    s = Scene()
    return build(s, [(0.96, 0.1), (0.96, 0)]), s


@pytest.fixture
def native(monkeypatch):
    try:
        _ = vamp._library().iiwa_stroke_v1
    except (OSError, AttributeError):
        if vamp.kernel_enabled("stroke"):
            raise
        pytest.skip("build the native KUKA stroke kernel")
    monkeypatch.setenv("KUKA_SIMD", "0")
    monkeypatch.setenv("KUKA_KERNELS", "stroke")


def test_invalid_command_width_rejected_before_native_step(scene, monkeypatch):
    m, s = scene
    monkeypatch.setenv("KUKA_KERNELS", "stroke")
    rows = Posture().stroke(np.array([0.89, 0]), np.array([0.90, 0]))[1]
    plan = [(phase, np.pad(q, ((0, 0), (0, 1)))) for phase, q in rows]
    with pytest.raises(ValueError, match="8-column"):
        execute(m, s, plan, Objects.read(mj.MjData(m)))


@pytest.mark.parametrize(
    "start,end,y,expected",
    [
        (0.89, 0.921, 0, set()),
        (0.89, 0.897, 0, {"new_dwell_contact", "separation_contact"}),
        (0.89, 0.901, 0.1, {"target_contact", "miss"}),
        (0.90, 0.95, 0, {"off_gray", "unsettled", "moving", "penetration"}),
    ],
)
def test_isolated_stroke_matches_python(
    scene, native, monkeypatch, start, end, y, expected
):
    m, s = scene
    plan = Posture().stroke(np.array([start, y]), np.array([end, y]))[1]
    state = Objects.read(mj.MjData(m))
    monkeypatch.setenv("KUKA_KERNELS", "")
    ref, control = execute(m, s, plan, state)
    assert expected <= set(ref["flags"]) and ref["ok"] == (not expected)
    monkeypatch.setenv("KUKA_KERNELS", "stroke")
    result, actual = execute(m, s, plan, state)
    assert result == ref
    assert actual.quiet == control.quiet
    assert actual.previous == control.previous
    np.testing.assert_array_equal(actual.achieved, control.achieved)
    for field in ("pose", "velocity", "warmstart"):
        np.testing.assert_array_equal(
            getattr(actual.successor, field), getattr(control.successor, field)
        )


def test_release_recontact_after_withdrawal(scene, native, monkeypatch):
    m, s = scene
    plan = Posture(dwell=0).stroke(np.array([0.89, 0]), np.array([0.899, 0]))[1]
    stroke = plan[0][1]
    # Start release in contact, back away, then return to the same pad.
    plan[1] = ("release", np.vstack([stroke[::-1], stroke, stroke[::-1]]))
    state = Objects.read(mj.MjData(m))
    state.velocity[0] = 0.0001
    state.warmstart[0] = 0.1
    monkeypatch.setenv("KUKA_KERNELS", "")
    ref, _ = execute(m, s, plan, state)
    assert ref["first"]["release/A3/o1"] == pytest.approx(0.111)
    assert ref["flags"] == ["separation_contact", "unreleased"]
    monkeypatch.setenv("KUKA_KERNELS", "stroke")
    result, _ = execute(m, s, plan, state)
    assert result == ref
