"""Public search must work without a study worker or an SO-101 simulator object."""

from types import SimpleNamespace
import random
import numpy as np
import pytest


class Fixture:
    meta = dict(robot="fixture", slot=3)
    root = 0

    def __init__(self):
        self.current = None
        self.validations = []

    def restore(self, state):
        self.current = state

    def node(self, state):
        from shelf_search import Action, Edge

        def generate(label):
            assert self.current == state
            yield Action("gray", (0.0, 0.0), (0.5, 0.5))

        def attempt(step, measure):
            assert self.current == state
            self.current = None
            if state == 0:
                return Edge(1, "grasp_blocked", "push", 1, info={"steps": 4})
            return Edge(1, "goal", "extract", goal=True, info={"steps": 8})

        return SimpleNamespace(
            generate=generate,
            attempt=attempt,
            floor=(0, 1, 0, 1),
            metrics={},
            positions={},
            blockers=(),
            sample=None,
            wall=None,
            order=None,
            feedback=None,
            dependencies=None,
            historical=None,
        )

    def replay(self, plan, path):
        assert self.current == 0
        self.validations.append(plan)
        path.write_bytes(b"commands")
        return dict(ok=False, flags=["slip"])


@pytest.mark.parametrize("search", ["beam", "dfs", "bfs", "uct"])
def test_two_pushes_one_independent_replay(search):
    from shelf_search import Shelf, run

    backend = Fixture()
    problem = Shelf(backend, "test", 7)
    rng = random.getstate(), np.random.get_state()
    result = run(
        problem, "phis_native", traversal=search, depth=2, budget=2, controlled=True
    )
    assert backend.validations == [("push", "extract")]
    assert result["calls"] == 2 and result["depth"] == 2
    assert result["steps"] == 12 and result["replays"] == 1
    assert not result["ok"] and result["replay"]["flags"] == ["slip"]
    assert rng[0] == random.getstate()
    np.testing.assert_equal(rng[1], np.random.get_state())
    limited = run(problem, "phis_native", traversal=search, depth=2, budget=1)
    assert limited["calls"] == 1 and limited["replays"] == 0
    assert len(backend.validations) == 1


def test_benchmark_coverage():
    from shelf_search.benchmark import design, panel

    assert len(design()) == 600
    for robot in ("so101", "kuka_iiwa14_robotiq3f"):
        slots = panel(robot)
        assert len(slots) == len(set(slots)) == 320
        assert set(slots).isdisjoint(panel(robot, "pilot"))


@pytest.mark.parametrize("robot", ["kuka_iiwa14_robotiq3f", "so101"])
def test_real_robot_restores_root_after_search(robot):
    from shelf_search import make_env, run

    p = make_env(robot=robot, slot=1604)
    try:
        initial = p.node(p.root).proposals().positions
        report = run(
            p, "phis_native", traversal="uct", budget=1, depth=2, controlled=True
        )
        assert report["robot"] == robot and report["calls"] <= 1
        assert p.snapshot() == p.root
        assert p.node(p.root).proposals().positions == initial
    finally:
        p.close()


def test_design_routes_native_and_controlled_cells():
    from shelf_search.benchmark import configuration

    assert configuration(55)["method"] == "i_m4m"
    assert configuration(55)["timeout"] == 120
    assert configuration(112)["controlled"]
    assert configuration(112)["depth"] == 2
    assert configuration(0)["traversal"] == "beam"
    with pytest.raises(ValueError):
        configuration(-1)


def test_both_robots_supply_native_geometry_without_planner_dispatch():
    from shelf_search import make_env

    for robot in ("kuka_iiwa14_robotiq3f", "so101"):
        p = make_env(robot=robot, slot=1604)
        try:
            with p.node(p.root).geometry() as geometry:
                assert geometry.corridor is not None
                grid = geometry.solver.shelf_problem(geometry.env, geometry.corridor)
                assert len(grid.starts_xy) == 1
        finally:
            p.close()


def test_fixture_screen_does_not_compute_ignored_object_contacts():
    """Fixture screening must leave real clutter intact for entry and dynamics."""
    from shelf_search import make_env
    from shelf_search.robots.kuka.routes import Checks, joints
    from shelf_search.robots.kuka.motion import kind

    env = make_env(robot="kuka_iiwa14_robotiq3f", slot=2788)
    try:
        robot = env.backend
        probe = Checks(robot.m, robot.s, robot.root, 0)
        probe.d.qpos[22] -= 0.002  # deliberately intersect a gray with the floor
        before = probe.d.qpos[13:].copy()
        q = joints(robot.p.pose((0.92, 0.0)))
        probe.check(q, "stroke", empty=True)
        assert all(
            kind(probe.tags[g]) != 1
            for contact in probe.fixture_data.contact
            for g in contact.geom
        )
        np.testing.assert_array_equal(probe.d.qpos[13:], before)
        probe.forward(q)
        assert any(
            kind(probe.tags[g]) == 1
            for contact in probe.d.contact
            for g in contact.geom
        )
    finally:
        env.close()


def test_grasp_graph_observes_cylinder_contacts_even_when_they_do_not_reject_ik():
    from shelf_search import make_env
    from shelf_search.robots.kuka.geometry import grasp_graph

    shelf = make_env(robot="kuka_iiwa14_robotiq3f", slot=542)
    try:
        graph, invalid = grasp_graph(shelf.node(shelf.root).node.c)
        assert not invalid
        assert graph["o0"] == ["o2"]
        assert graph["o2"] == ["o3"]
    finally:
        shelf.close()
