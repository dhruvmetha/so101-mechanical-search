"""Diagnostic only. Compare identical controls after disabling contacts off the shelf.

Run in a disposable process. Neither model nor any state enters the panel.
"""

import copy
import json
import time

import mujoco
import numpy as np

from shelf_search import make_env


def compare(slot, steps=600):
    problem = make_env(
        robot="so101", slot=slot, fixture="fresh33_parked", sweep_planning="lazy"
    )
    try:
        env = problem.backend.env
        m = env.model
        active = set(env.env._cyl_geoms)
        spare = [
            i
            for i in range(m.ngeom)
            if m.geom(i).name.startswith("cyl_gray_") and i not in active
        ]
        assert spare and len(spare) + len(active) == 14
        start = min(m.body_jntadr[m.geom_bodyid[i]] for i in spare)
        np_end = m.jnt_qposadr[start]
        nv_end = m.jnt_dofadr[start]
        assert all(m.body_jntadr[m.geom_bodyid[i]] < start for i in active)

        def sample(masked):
            d = copy.copy(env.data)
            q = np.empty((steps, np_end))
            v = np.empty((steps, nv_end))
            if masked:
                m.geom_contype[spare] = 0
                m.geom_conaffinity[spare] = 0
            begin = time.perf_counter()
            for k in range(steps):
                mujoco.mj_step(m, d)
                q[k] = d.qpos[:np_end]
                v[k] = d.qvel[:nv_end]
            return time.perf_counter() - begin, q, v, d.ncon

        a, q, v, n = sample(False)
        b, x, y, f = sample(True)
        diff = np.flatnonzero(np.any(x != q, axis=1) | np.any(y != v, axis=1))
        return {
            "slot": slot,
            "steps": steps,
            "active": len(active),
            "parked": len(spare),
            "initial_contacts": env.data.ncon,
            "initial_parked_contacts": sum(
                any(g in spare for g in c.geom) for c in env.data.contact
            ),
            "final_contacts": [n, f],
            "seconds": [a, b],
            "first_active_difference": int(diff[0] + 1) if diff.size else None,
            "max_qpos_delta": float(np.abs(q - x).max()),
            "max_qvel_delta": float(np.abs(v - y).max()),
        }
    finally:
        problem.close()


if __name__ == "__main__":
    for slot in (542, 2059, 1604):
        print(json.dumps(compare(slot)), flush=True)
