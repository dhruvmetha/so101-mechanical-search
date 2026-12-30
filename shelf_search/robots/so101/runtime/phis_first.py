"""Fresh-scene policy that exhausts PHIS fallback candidates before Group CBS."""

from __future__ import annotations


from shelf_search.robots.so101.runtime.common import (
    group_cbs,
    imm4m,
    ph_planner,
    ph_sweep,
)
from shelf_search.robots.so101.runtime.proposals import _from_root


def _phis_candidates(env):
    h = ph_sweep.min_radius_m(env, "jaw tips")
    return _from_root(
        env, lambda: ph_planner.candidates(env, h, imm4m.Result(), fallback=True)[0]
    )


def _cbs_candidates(env):
    return _from_root(env, lambda: group_cbs.candidates(env, imm4m.Result()))
