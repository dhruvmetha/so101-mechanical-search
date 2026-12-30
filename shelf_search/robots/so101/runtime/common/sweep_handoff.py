"""Single-process handoff between shelf proposal generation and screening."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from shelf_search.robots.so101.runtime.skills.sweep import SweepPlan


def _model_settings(model):
    # MjModel is mutable, including the separate shelf-margin probe model.
    # Compare exact native snapshots, including geometry and collision options.
    data = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=data)
    return data.tobytes()


def _context(env, sweep):
    data = env.data
    return (
        data.qpos.tobytes(),
        data.qvel.tobytes(),
        data.ctrl.tobytes(),
        data.time,
        env.env._steps,
        env.env.layout,
        env.base_geometry.pan_xy.tobytes(),
        env.geo.pan_xy.tobytes(),
        env.geo.front_x,
        env.geo.standoff_x,
        env.geo.push_z,
        env.geo.grasp_z,
        tuple(sweep.SWEEP_HEIGHTS_M),
        sweep.CONTACT_SPEED_M_S,
        sweep.GRIP_CLOSE,
        sweep.SLOW_LEAD_M,
        sweep.END_HOLD_FRAMES,
        sweep.OUT_HOLD_FRAMES,
        sweep.TOWARD_ROBOT_HALF_ANGLE_DEG,
        sweep.CONTROL_HZ,
        _model_settings(env.model),
        _model_settings(env._probe_model),
    )


def _discard():
    return None


@dataclass(frozen=True, eq=False)
class SweepPlanHandoff:
    """A checked plan lives with its step, never in the environment or a global cache."""

    plan: SweepPlan
    endpoints: tuple
    owners: tuple
    context: tuple
    pid: int

    @classmethod
    def capture(cls, env, start, end, plan, sweep):
        if plan.refused is not None:
            raise ValueError("Only successful sweeps can be handed off")
        rows = plan.trajectory
        frozen = np.frombuffer(rows.tobytes(), rows.dtype).reshape(rows.shape)
        return cls(
            replace(plan, trajectory=frozen),
            (tuple(start), tuple(end)),
            (env.model, env._probe_model, env.base_geometry),
            _context(env, sweep),
            os.getpid(),
        )

    def take(self, env, start, end, sweep) -> SweepPlan | None:
        owners = env.model, env._probe_model, env.base_geometry
        if (
            self.pid != os.getpid()
            or self.endpoints != (tuple(start), tuple(end))
            or not all(a is b for a, b in zip(self.owners, owners))
            or self.context != _context(env, sweep)
        ):
            return None
        return self.plan

    def __reduce__(self):
        # Steps shipped to another worker are ordinary endpoint-only proposals.
        return _discard, ()
