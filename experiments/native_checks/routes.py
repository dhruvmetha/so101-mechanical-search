"""Separate the allocations of each VAMP invocation from repeated path checks."""

import mujoco
import numpy as np

from experiments.native_checks.probe import Allocations
from shelf_search.robots.kuka import vamp
from shelf_search.robots.kuka.model import Scene, build, ik
from shelf_search.robots.kuka.motion import pick
from shelf_search.robots.kuka.routes import joints
from shelf_search.robots.so101.adapter import SO101
from shelf_search.robots.so101.runtime import so101_vamp, vamp_plan


def measure(label, library, query):
    counter = Allocations(library)
    reference, _ = query()
    assert reference is not None, label
    counter.consume()
    for _ in range(3):
        path, info = query()
        calls, size = counter.consume()
        assert calls == size == 0, (label, calls, size)
        np.testing.assert_array_equal(reference, path)
        print(
            label, info["status"], info["iterations"], calls, "requests", size, "bytes"
        )


def main():
    scene = Scene()
    xy = [[0.96, 0], [0.95, -0.12], [1.04, 0.13]]
    model = build(scene, xy)
    start, goal = pick(scene, xy, 0.069)[1][1][[0, -1]]
    q = mujoco.MjData(model).qpos.copy()
    q[:13] = joints(start)
    measure(
        "KUKA",
        vamp._library(),
        lambda: vamp.solve(model, q, start[:7], goal[:7], iterations=30),
    )
    a, b = (ik(0.76, y, 0.389) for y in (-0.065, 0.065))
    q[:13] = joints(np.r_[a, start[7]])
    measure("KUKA-detour", vamp._library(), lambda: vamp.solve(model, q, a, b, iterations=30))
    robot = SO101(2905)
    try:
        current = robot.env.env.joint_state.copy()
        other = current.copy()
        other[0] += 0.5
        measure(
            "SO-101",
            so101_vamp._library(),
            lambda: vamp_plan.plan(robot.env, current, other, iterations=30),
        )
    finally:
        robot.close()


if __name__ == "__main__":
    main()
