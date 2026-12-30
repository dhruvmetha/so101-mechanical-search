"""Scene-local bindings of the original PHIS, CBS and ranking routines.

Every factory receives its geometry callbacks explicitly. No runtime source
loading or process-wide module replacement is needed to bind the gripper.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace


from .clearance import bind_contact as bind_contact
from .clearance import bind_feedback as bind_feedback
from .clearance import bind_footprint as bind_footprint
from .clearance import bind_ngr as bind_ngr
from .clearance import bind_rank as bind_rank
from .conflicts import bind_cbs as bind_cbs
from .conflicts import bind_group_cbs as bind_group_cbs
from .conflicts import bind_push_from_path as bind_push_from_path
from .sampling import bind_heuristic_sweep as bind_heuristic_sweep
from .sampling import bind_historical as bind_historical
from .sampling import bind_land_samples as bind_land_samples
from .sampling import bind_wall as bind_wall
from .topology import bind_paper as bind_paper
from .topology import bind_ph_planner as bind_ph_planner
from .topology import bind_ph_sweep as bind_ph_sweep


def bind_step(**_):
    @dataclass(frozen=True)
    class Step:
        """One sweep of a plan: the cylinder, the stroke (world xy, m) and where CBS wanted the cylinder to end."""

        cylinder: str
        start_xy: tuple[float, float]
        end_xy: tuple[float, float]
        goal_xy: tuple[float, float]
        path_sweeps: int

    return SimpleNamespace(Step=Step)
