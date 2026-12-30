"""Reject heap traffic from linked C++ kernels after workspace initialization."""

import numpy as np

from experiments.native_checks.probe import Allocations
from shelf_search.proposals.registry import Config, bank
from shelf_search.robots.kuka import dynamics, geometry, routes, vamp
from shelf_search.robots.kuka.adapter import Kuka


def check():
    robot = Kuka(0, fixture="kuka_wide")
    counter = Allocations(vamp._library())

    def report(label, cold=False):
        values = counter.consume()
        print(label, "allocations", values[0], "bytes requested", values[1], flush=True)
        if cold:
            assert values[0] > 0, "cold workspace must exercise the allocation probe"
        else:
            assert tuple(values) == (0, 0), label

    _, plan = next(routes.grasps(robot.s, robot.xy))
    report("grasp IK")
    probe = routes.Checks(robot.m, robot.s, robot.root, 0)
    arm = np.array(geometry.bodies(probe))
    hits, discs = geometry._scan(probe, plan, arm, {robot.m.geom("o1").id}, True)
    report("seven phase scan")
    assert hits == ["o1"]
    for i, size in enumerate([2, 2, 40, 120]):
        probe.path("ready", plan[0][1][:size])
        report(f"dense {size}", cold=i == 0)
    node = robot.node(robot.root)
    actions = bank(node, Config("aware192", 0), 192)
    report("192 draws")
    assert (
        len(node.order("aware", actions, [{"blockers": hits, "footprint": discs}]))
        == 192
    )
    report("192 rankings")
    for length in [0.012, 0.08]:
        _, push, _ = robot.p.stroke(np.array([0.9, 0]), np.array([0.9 + length, 0]))
        report("sweep trajectory")
        _, monitor = dynamics.execute(robot.m, robot.s, push, robot.root)
        report(f"sweep {monitor.steps} steps")


if __name__ == "__main__":
    check()
