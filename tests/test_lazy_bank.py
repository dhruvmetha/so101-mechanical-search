"""The lazy bank ranks endpoint proposals without building a motion plan."""

import pytest

from shelf_search import make_env
from shelf_search.proposals.registry import Config, bank, draw
from shelf_search.robots.kuka.routes import Posture
from shelf_search.robots.so101.runtime import land_samples
from shelf_search.robots.so101.runtime.skills import sweep


@pytest.mark.parametrize(
    "robot,fixture,slot",
    [
        ("so101", "fresh33", 542),
        ("kuka_iiwa14_robotiq3f", "kuka_wide", 13),
    ],
)
def test_endpoints_only(monkeypatch, robot, fixture, slot):
    def forbidden(*args, **kwargs):
        pytest.fail("proposal built a full path")

    monkeypatch.setattr(sweep, "sweep_between", forbidden)
    monkeypatch.setattr(land_samples, "push_start_back_distance", forbidden)
    monkeypatch.setattr(Posture, "stroke", forbidden)
    problem = make_env(robot=robot, slot=slot, fixture=fixture, sweep_planning="lazy")
    try:
        initial = problem.fingerprint(problem.root)
        view = problem.node(problem.root).proposals()
        cfg = Config("aware192", slot)
        actions = bank(view, cfg, 192)
        assert len(actions) == 192
        assert sum(a.cylinder == "" for a in actions) == 64
        assert all(not hasattr(a, "sweep_handoff") for a in actions)
        for label in ("uniform", "blocker", "cylinder"):
            for i in (0, 31):
                assert draw(view, cfg, label, i) in actions
        assert problem.fingerprint(problem.root) == initial
        assert actions == bank(problem.node(problem.root).proposals(), cfg, 192)
    finally:
        problem.close()


def test_unknown_proposal_policy():
    with pytest.raises(ValueError, match="sweep planning"):
        make_env(robot="so101", slot=542, sweep_planning="lzay")
