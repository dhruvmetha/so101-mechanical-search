"""Replay the first contact stroke with the exact interpolated commands in two isolated probes."""

import copy
import json
from unittest.mock import patch

import mujoco
import numpy as np

from shelf_search import make_env, run
from shelf_search.benchmark import configuration
from shelf_search.robots.so101.runtime.so101sim import units
from shelf_search.robots.so101.runtime.stroke import StrokeEvaluator


class Finished(Exception):
    pass


def check(slot):
    original = StrokeEvaluator._stroke

    def probe(self, actions, out):
        env = self.env
        m = env.model
        initial = copy.copy(env.data)
        result = original(self, actions, out)
        if not out["stroke_hit"]:
            return result
        active = set(env.env._cyl_geoms)
        spare = [
            i
            for i in range(m.ngeom)
            if m.geom(i).name.startswith("cyl_gray_") and i not in active
        ]
        start = min(m.body_jntadr[m.geom_bodyid[i]] for i in spare)
        q = m.jnt_qposadr[start]
        v = m.jnt_dofadr[start]
        assert all(m.body_jntadr[m.geom_bodyid[i]] < start for i in active)
        box = env.env.action_space
        targets = units.to_rad(
            np.clip(actions, box.low, box.high), env.env._gripper_range
        )
        sub = env.env._n_substeps
        frames = out["frames"]

        def rollout():
            d = copy.copy(initial)
            history = np.empty((frames * sub, q + v))
            for frame in range(frames):
                goal = targets[min(frame, len(targets) - 1)]
                base = d.ctrl.copy()
                delta = goal - base
                for k in range(1, sub + 1):
                    d.ctrl[:] = goal if k == sub else base + delta * (k / sub)
                    mujoco.mj_step(m, d)
                    history[frame * sub + k - 1, :q] = d.qpos[:q]
                    history[frame * sub + k - 1, q:] = d.qvel[:v]
            return d, history

        d, reference = rollout()
        np.testing.assert_array_equal(d.qpos, env.data.qpos)
        np.testing.assert_array_equal(d.qvel, env.data.qvel)
        m.geom_contype[spare] = 0
        m.geom_conaffinity[spare] = 0
        _, candidate = rollout()
        changed = np.flatnonzero(np.any(reference != candidate, axis=1))
        center = {}
        for geom in sorted(active):
            addr = m.jnt_qposadr[m.body_jntadr[m.geom_bodyid[geom]]]
            delta = reference[:, addr : addr + 3] - candidate[:, addr : addr + 3]
            error_mm = 1000 * np.linalg.norm(delta, axis=1)
            center[m.geom(geom).name] = [float(error_mm.max()), float(error_mm[-1])]
        print(
            json.dumps(
                {
                    "slot": slot,
                    "steps": len(reference),
                    "first_object": out["first_object"],
                    "parked": len(spare),
                    "first_active_difference": int(changed[0] + 1)
                    if changed.size
                    else None,
                    "center_mm_max_final": center,
                    "max_qpos_delta": float(
                        np.max(np.abs(reference[:, :q] - candidate[:, :q]))
                    ),
                    "max_velocity_delta": float(
                        np.max(np.abs(reference[:, q:] - candidate[:, q:]))
                    ),
                }
            ),
            flush=True,
        )
        raise Finished

    problem = make_env(
        robot="so101",
        slot=slot,
        fixture="fresh33_parked",
        sweep_planning="lazy",
        seed=2311,
    )
    try:
        with patch.object(StrokeEvaluator, "_stroke", probe):
            run(problem, **configuration(394))
    except Finished:
        return
    finally:
        problem.close()
    raise RuntimeError("No contact stroke")


if __name__ == "__main__":
    for slot in (542, 2059):
        check(slot)
