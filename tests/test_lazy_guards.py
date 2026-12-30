"""Check the attempt boundary using the first ranked Study 58 sweeps.

The endpoints were selected by configuration 394 (Aware192, beam width three,
depth three, budget 32, seed 2311). Pin them so these tests exercise the real
attempt checks without rebuilding the proposal banks.
"""

import mujoco
import pytest

from shelf_search import make_env
from shelf_search.actions import Action
from shelf_search.robots.kuka import adapter as kuka
from shelf_search.robots.so101.runtime import entry, stroke
from shelf_search.robots.so101.runtime.common import cylinder_size
from shelf_search.robots.so101.runtime.skills import sweep


@pytest.fixture
def so101():
    size, heights = cylinder_size.current(), sweep.SWEEP_HEIGHTS_M
    try:
        problem = make_env(
            sweep_planning="lazy", robot="so101", fixture="fresh33", slot=1604
        )
        try:
            yield problem.node(problem.root)
        finally:
            problem.close()
    finally:
        cylinder_size.use(size)
        sweep.SWEEP_HEIGHTS_M = heights


@pytest.fixture
def kuka_wide():
    problem = make_env(
        sweep_planning="lazy",
        robot="kuka_iiwa14_robotiq3f",
        fixture="kuka_wide",
        slot=13,
    )
    try:
        yield problem.node(problem.root)
    finally:
        problem.close()


def forbidden_physics(*args, **kwargs):
    pytest.fail("a refused proposal reached physics")


def assert_uncharged(edge):
    assert edge.cost == edge.info["steps"] == 0
    assert edge.command is None and edge.successor is None and not edge.goal


@pytest.mark.parametrize("refusal", ["fixture", "entry", None])
def test_so101_attempt_checks_path_and_entry_before_stroke(so101, monkeypatch, refusal):
    step = Action(
        "",
        (0.325626173231194, -0.03868710774321209),
        (0.3257314026876748, -0.04603545728405288),
    )
    env = so101.node.env
    start_time = env.data.time
    events = []
    path_hit = env._path_hit
    entry_collision = entry._collision
    run_stroke = stroke.StrokeEvaluator._stroke

    def check_fixture(trajectory):
        assert env.data.time == start_time
        hit = path_hit(trajectory)
        assert hit is None
        events.append("fixture")
        return (0, "test_fixture") if refusal == "fixture" else hit

    def check_entry(env, trajectory):
        assert env.data.time == start_time
        assert events == ["fixture"]
        hit = entry_collision(env, trajectory)
        assert hit is None
        events.append("entry")
        return (0, "test_cylinder") if refusal == "entry" else hit

    def simulate(evaluator, actions, result):
        assert env.data.time == start_time
        assert events == ["fixture", "entry"]
        events.append("physics")
        return run_stroke(evaluator, actions, result)

    monkeypatch.setattr(env, "_path_hit", check_fixture)
    monkeypatch.setattr(entry, "_collision", check_entry)
    if refusal == "entry":
        monkeypatch.setattr(
            entry, "vamp_plan", lambda *a, **kw: (None, {"status": "exhausted"})
        )
    monkeypatch.setattr(
        stroke.StrokeEvaluator, "_stroke", forbidden_physics if refusal else simulate
    )
    if refusal:
        monkeypatch.setattr(mujoco, "mj_step", forbidden_physics)

    edge = so101.attempt(step)
    if refusal == "fixture":
        assert events == ["fixture"]
        assert edge.info["entry_plan"]["status"] == "base_refused"
        assert "path check, would hit test_fixture" in edge.info["reason"]
    elif refusal == "entry":
        assert events == ["fixture", "entry"]
        assert edge.info["entry_plan"]["status"] == "rejected"
        assert edge.info["reason"] == "entry_vamp_exhausted"
    else:
        assert events == ["fixture", "entry", "physics"]
        assert edge.cost == 1 and edge.info["steps"] > 0
        return
    assert edge.stage == "refused"
    assert_uncharged(edge)


@pytest.mark.parametrize("refusal", ["fixture", "entry", None])
def test_kuka_attempt_checks_fixture_and_entry_before_stroke(
    kuka_wide, monkeypatch, refusal
):
    step = Action(
        "o1",
        (0.9515917412420144, -0.02362725453214597),
        (0.9790270177021352, 0.09196023849717642),
    )
    events = []
    fixture_path = kuka.Checks.fixture_path
    route_entry = kuka.Checks.entry
    execute = kuka.execute

    def check_fixture(probe, rows):
        fixture_path(probe, rows)
        events.append("fixture")
        if refusal == "fixture":
            raise kuka.Refusal("test_fixture")

    def check_entry(probe, plan):
        assert events == ["fixture"]
        checked = route_entry(probe, plan)
        events.append("entry")
        if refusal == "entry":
            raise kuka.Refusal("test_entry")
        return checked

    def simulate(*args, **kwargs):
        assert events == ["fixture", "entry"]
        events.append("physics")
        return execute(*args, **kwargs)

    monkeypatch.setattr(kuka.Checks, "fixture_path", check_fixture)
    monkeypatch.setattr(kuka.Checks, "entry", check_entry)
    monkeypatch.setattr(kuka, "execute", forbidden_physics if refusal else simulate)
    if refusal:
        monkeypatch.setattr(mujoco, "mj_step", forbidden_physics)

    edge = kuka_wide.attempt(step)
    if refusal == "fixture":
        assert events == ["fixture"]
        assert edge.info["screen"] == "stroke_fixture"
        assert edge.info["reason"] == "test_fixture"
    elif refusal == "entry":
        assert events == ["fixture", "entry"]
        assert edge.info["screen"] == "entry"
        assert edge.info["reason"] == "test_entry"
    else:
        assert events == ["fixture", "entry", "physics"]
        assert edge.cost == 1 and edge.info["steps"] > 0
        return
    assert edge.info["checks"] > 0 and edge.stage == "entry"
    assert_uncharged(edge)
