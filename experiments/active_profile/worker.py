"""Measure actual settled poses and topology outside the timed planner."""

import sys
from pathlib import Path

import mujoco
import numpy as np

from experiments.grasp_profile.worker import Audit
from experiments.lazy_profile.worker import measure
from experiments.native_profile.measure import digest


def details(problem, profile, result):
    robot = problem.backend
    env = robot.env
    m = env.model
    names = sorted(robot.scene["positions"])
    count = len(names)
    assert set(env.env.cyls) == set(names)
    q = robot.root.data.qpos
    poses = {
        name: q[env.env._qadr[name] : env.env._qadr[name] + 7].tolist()
        for name in names
    }
    free = int(np.count_nonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE))
    assert free == env.env.layout.n_cyls and m.nv == 6 + free * 6
    assert env._probe_model.nv == m.nv
    for model in (m, env._probe_model):
        assert (
            len(
                [b for b in range(model.nbody) if model.body(b).name.startswith("cyl_")]
            )
            == free
        )
    floor = m.geom("floor").id
    return {
        "model": problem.meta.get("cylinder_model", "parked"),
        "active": count,
        "free": free,
        "floor_contacts": sum(floor in c.geom for c in robot.root.data.contact),
        "poses": poses,
        "first_bank": digest(profile.records["actions"][0]),
        "first_grasps": digest(profile.records["grasps"][0]),
        "terminal_stage": result["attempts"][-1][3] if result["attempts"] else None,
    }


if __name__ == "__main__":
    measure(
        int(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        sys.argv[4],
        stages=Audit,
        lazy_control=True,
        details=details,
    )
