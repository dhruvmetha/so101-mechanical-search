"""The KUKA ranking cache must never hide a change to a physical scene."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from shelf_search.robots.kuka import geometry, routes
from shelf_search.robots.kuka.adapter import Kuka
from shelf_search.robots.kuka.model import Refusal
from shelf_search.robots.kuka.reuse import GraspReuse


@pytest.fixture
def robot(monkeypatch):
    # Exercise reuse independently of the optional VAMP shared library.
    monkeypatch.delenv("KUKA_SIMD", raising=False)
    monkeypatch.delenv("KUKA_KERNELS", raising=False)
    monkeypatch.delenv("KUKA_DENSE_REUSE", raising=False)
    monkeypatch.delenv("KUKA_RANK_REUSE", raising=False)
    return Kuka(0, fixture="kuka_wide")


def test_lazy_picks_exact_keys_and_private_arrays(robot):
    reuse = GraspReuse()
    xy = robot.root.xy.copy()
    reference = itertools.islice(routes.grasps(robot.s, xy), 3)
    for name, plan in reference:
        found, cached = next(
            (n, cmd) for n, cmd in reuse.grasps(robot.s, xy) if name == n
        )
        assert name == found
        assert [p for p, _ in plan] == [p for p, _ in cached]
        for (_, a), (_, b) in zip(plan, cached, strict=True):
            assert a.tobytes() == b.tobytes()
    assert reuse._pick.cache_info().misses == 3
    first = next(reuse.grasps(robot.s, xy))[1]
    first[0][1][:] = np.nan
    xy[1, 1] += 0.10
    assert np.isfinite(next(reuse.grasps(robot.s, xy))[1][0][1]).all()
    assert reuse._pick.cache_info().misses == 3
    xy[0, 0] = np.nextafter(xy[0, 0], np.inf)
    next(reuse.grasps(robot.s, xy))
    assert reuse._pick.cache_info().misses == 4


def test_swept_discs_match_scalar_and_grays_are_rescanned(robot, monkeypatch):
    node = robot.node(robot.root)
    expected = next(geometry.dependencies(node.c))
    assert expected["blockers"] == ["o1"]
    reuse = GraspReuse()
    monkeypatch.setattr(geometry, "accelerated", lambda: True)
    original = next(geometry.dependencies(node.c, reuse))
    assert original == expected
    assert (
        np.asarray(original["footprint"]).tobytes()
        == np.asarray(expected["footprint"]).tobytes()
    )
    original["footprint"].clear()
    # The parked x is identical. The populated scene has lost its blocker.
    moved = replace(robot.root, pose=robot.root.pose.copy())
    moved.xy[1, 0] = 3.0
    clear = next(geometry.dependencies(robot.node(moved).c, reuse))
    assert clear == dict(expected, blockers=[])
    assert reuse.hits == {"parked": 1, "footprint": 1, "projected": 1}


def test_nearby_ranking_refreshes_blockers_and_keeps_exact_plan(robot, monkeypatch):
    monkeypatch.setattr(geometry, "accelerated", lambda: True)
    monkeypatch.setenv("KUKA_RANK_REUSE", "1")
    reuse = GraspReuse()

    def first(state, bank):
        return next(geometry.dependencies(robot.node(state).c, bank))

    original = first(robot.root, reuse)
    moved = replace(robot.root, pose=robot.root.pose.copy())
    moved.xy[0, 1] += 0.1e-6
    moved.pose[2] -= 4e-6
    moved.xy[1, 0] = 3.0
    updated = first(moved, reuse)
    cold = GraspReuse()
    exact = first(moved, cold)
    assert original["blockers"] == ["o1"]
    assert updated["blockers"] == exact["blockers"] == []
    assert reuse.hits["near_footprint"] == 1 and not reuse.hits["parked"]
    assert reuse._pick.cache_info().misses == 2
    for (_, a), (_, b) in zip(
        reuse.plans["original"], cold.plans["original"], strict=True
    ):
        np.testing.assert_array_equal(a, b)
    expected = np.array(original["footprint"])
    expected[:, 2] += 50e-6
    np.testing.assert_array_equal(updated["footprint"], expected)
    assert first(moved, reuse) == updated
    assert first(robot.root, reuse) == original


def test_nearby_ranking_limits_are_relative_to_projection(robot, monkeypatch):
    monkeypatch.setenv("KUKA_RANK_REUSE", "1")
    reuse = GraspReuse()
    state = replace(robot.root, pose=robot.root.pose.copy())
    path = [("pull", np.zeros((3, 8)))]
    projections = []

    def scan(project):
        projections.append(project)
        return [], [(0.0, 1.0, 2.0)] if project else None

    def query():
        reuse.parked(robot.m, robot.s, state).sweep("original", path, scan)

    query()
    state.pose[3:7] *= -1
    state.pose[2] += 6e-6
    query()
    state.pose[2] += 6e-6
    query()
    state.pose[3:7] = [np.cos(8e-6), 0, 0, np.sin(8e-6)]
    query()
    path[0][1][1, :2] += 6e-6
    query()
    path[0] = ("pull", np.zeros((4, 8)))
    query()
    robot.m.geom("roof").pos[2] += 0.001
    query()
    assert projections == [True, False, True, True, True, True, True]


def test_parked_pose_model_and_repaired_commands_invalidate(robot, monkeypatch):
    reuse = GraspReuse()
    state = replace(robot.root, pose=robot.root.pose.copy())
    state.xy[1, 0] = -1
    name, plan = next(reuse.grasps(robot.s, state.xy))
    calls = []

    def validate(self, command):
        calls.append(self.base.copy())
        if len(calls) == 1:
            raise Refusal("ready/rejected")
        return command

    monkeypatch.setattr(routes.Checks, "grasp", validate)

    def parked():
        return reuse.parked(robot.m, robot.s, state)

    first = parked()
    for query in (first, parked()):
        with pytest.raises(Refusal, match="ready/rejected"):
            query.plan(name, plan)
    assert len(calls) == 1
    state.pose[2] += 0.001  # Same target XY, different attachment.
    second = parked()
    assert second.plan(name, plan) is plan
    with pytest.raises(Refusal):
        first.plan(name, plan)
    state.xy[1, 1] += 0.01
    assert parked().plan(name, plan) is plan
    robot.m.geom("roof").pos[2] += 0.01
    current = parked()
    assert current.plan(name, plan) is plan
    assert len(calls) == 4
    projections = []

    def scan(project):
        projections.append(project)
        return [], [(1.0, 2.0, 3.0)] if project else None

    current.sweep(name, plan, scan)
    current.sweep(name, plan, scan)
    plan[1][1][4, 2] += 0.0001
    current.sweep(name, plan, scan)
    assert projections == [True, False, True]


def test_duplicate_ready_checks_keep_terminal_state(robot):
    reuse = GraspReuse()
    state = replace(robot.root, pose=robot.root.pose.copy())
    state.xy[1, 0] = -1
    parked = reuse.parked(robot.m, robot.s, state)
    ready = next(reuse.grasps(robot.s, state.xy))[1][0]
    parked.path(*ready)
    qpos, samples = parked.d.qpos.copy(), parked.samples
    parked.d.qpos[:13] = 0
    parked.path(*ready)
    assert reuse.hits["ready"] == 1
    np.testing.assert_array_equal(parked.d.qpos, qpos)
    assert parked.samples == 2 * samples
