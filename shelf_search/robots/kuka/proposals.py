"""Bind frozen PHIS and Group CBS generator functions to a KUKA geometry backend."""

import math
from collections import Counter
from types import SimpleNamespace as NS

import mujoco as mj
import numpy as np

from .envelope import bounds, tipwidth
from .model import BOARD, FRONT, PUSH, Refusal, ik, place, reach
from .motion import kind, names, stroke

from ...planners import cbs as solver
from ...proposals import ph_groups
from . import bindings


def start_distance(env, xy, heading, height, cylinder):
    """First clear trailing distance along actual heading, at fixed push posture."""
    m = env.model
    d = mj.MjData(m)
    axis = np.array([math.cos(heading), math.sin(heading)])
    obj = m.geom(cylinder).id
    hand = [i for i, n in enumerate(names(m)) if kind(n) == 0 and m.geom_contype[i]]

    def clear(distance):
        x, y = xy - axis * distance
        place(m, d, ik(x - reach(PUSH) + 0.030, y, BOARD + height) + [PUSH])
        return all(mj.mj_geomDistance(m, d, i, obj, 0.006, None) >= 0.005 for i in hand)

    lo, hi = 0.0, 0.14
    if not clear(hi):
        raise Refusal("start")
    for _ in range(11):
        mid = (lo + hi) / 2
        if clear(mid):
            hi = mid
        else:
            lo = mid
    return hi


def skill(env, a, b):
    try:
        rows = stroke(a, b)[1][0][1]
        return NS(trajectory=rows, refused=None)
    except Refusal as e:
        return NS(refused=str(e))


def propose(m, s, xy, h, *, backend=None):
    radii = NS(CYL_RADIUS=s.r)
    floor = NS(
        x_min_m=FRONT,
        x_max_m=FRONT + s.depth,
        y_min_m=-s.width / 2,
        y_max_m=s.width / 2,
        contains=lambda p: (
            FRONT <= p[0] <= FRONT + s.depth and abs(p[1]) <= s.width / 2
        ),
    )
    layout = NS(
        front_x=FRONT,
        back_x=FRONT + s.depth,
        half_width=s.width / 2,
        on_board=floor.contains,
    )
    env = NS(
        env=NS(
            grays=["o" + str(i) for i in range(1, len(xy))],
            layout=layout,
            cylinder_pose=lambda n: {"pos": np.array(xy[int(n[1:])])},
        ),
        model=m,
    )
    x, y = xy[0]
    b = bounds(m, s, x, y, h, 0)
    ngr = bindings.bind_ngr(shelf_layout=radii)
    corridor = ngr.Corridor(
        np.array([0, y]),
        np.array([1.0, 0]),
        np.array([0.0, 1]),
        FRONT,
        x + max(s.r, b["inside_front"] / 1000) + 0.005,
        b["inside_left"] / 1000 - 0.005,
        b["inside_right"] / 1000 + 0.005,
    )
    ngr.retrieval_corridor = lambda _: corridor
    width = tipwidth(m)
    common = {
        "ngr": ngr,
        "ph_groups": ph_groups,
        "shelf_layout": radii,
        "gripper_width_m": lambda *_: width,
        "sweep_skill": NS(
            sweep_between=skill,
            SWEEP_HEIGHTS_M=(0.048,),
            toward_robot=lambda a: math.cos(a) < -1e-6,
        ),
        "reachable_floor": lambda _: floor,
        "Unreachable": Refusal,
        "push_start_back_distance": start_distance,
        "PUSH_START_GAP_M": 0.005,
        "CONTROL_HZ": 100,
        "OVERSHOOT_M": 0.03,
        "MIN_STROKE_M": 0.005,
        "SIDE_TIE_M": 0.001,
        "SIDES": {"left": 1.0, "right": -1.0},
    }
    if backend:
        backend.bind(env, common, corridor)
    ps = bindings.bind_ph_sweep(**common)
    planner = bindings.bind_ph_planner(
        **common, ph_sweep=ps, Step=bindings.bind_step().Step
    )
    cbs = bindings.bind_cbs(
        **{
            k: v
            for k, v in vars(solver).items()
            if k.isupper() or k in ("Problem", "solve")
        },
        TARGET="o0",
        shelf_layout=radii,
    )
    if backend:
        # All grid directions, including the outward move.
        problem = cbs.shelf_problem
        cbs.shelf_problem = lambda env, corridor, failed_goals=None, **kw: problem(
            env, corridor, failed_goals, forbid_toward_robot=False
        )
    group = bindings.bind_group_cbs(
        **common,
        cbs=cbs,
        ph_sweep=ps,
        GroupStep=planner.GroupStep,
        GROUP_WIDTH_MODE="jaw tips",
        GOAL_GAP_M=0.005,
        GROUP_ANGLE_TOLERANCE_DEG=30,
        DROPPED_PREFIX="group cbs: ",
        _find=ph_groups._find,
        _union=ph_groups._union,
    )
    result = NS(dropped=Counter(), cbs_calls=0, cbs_failures=0)
    threshold = ps.min_radius_m(env, "jaw tips")
    if backend:
        return backend.sources(
            env,
            common,
            solver=cbs,
            planner=planner,
            ph=ps,
            group=group,
            threshold=threshold,
            result=result,
        )
    phis, _ = planner.candidates(env, threshold, result, fallback=True)
    groups = group.candidates(env, result)
    return dict(
        blockers=ngr.blockers(env, corridor),
        threshold=threshold,
        width=width,
        corridor=[
            corridor.near_s_m,
            corridor.far_s_m,
            corridor.right_l_m,
            corridor.left_l_m,
        ],
        **vars(result),
    ), {"phis": phis, "group_cbs": groups}
