"""One sweep that pushes a whole group of blockers sideways out of the red's corridor (study 15, PHIA and PHIS).

The group comes from `common.ph_groups` (persistent homology of the blocker centres). Its axis-aligned bounding box
in the corridor frame (`common.ngr.Corridor`: s along the ray through the red, l across it) is pushed perpendicular
to the corridor:

- Side: toward the corridor edge the box's centre is nearer to; within SIDE_TIE_M, toward the side with more free
  floor between the corridor edge and the reachable floor's boundary (measured across the corridor at the box's
  centre).
- Line: the stroke runs across the corridor at the s of the group's deepest centre. The closed level arm reaches only
  4.4 mm past the jaw midpoint and spans back from there toward the front edge at cylinder height (measured
  2026-12-17 on three sweeps), so its side meets every member in front of that line too.
- Start: just behind the box's trailing edge (the side away from the push): for each member, the sweep skill's own
  start distance behind it (`shelf_env.push_start_back_distance`, no arm geom within PUSH_START_GAP_M on the way
  in); the start is the farthest back of these.
- End: the jaws stop where the trailing member's centre would be r + OVERSHOOT_M past the corridor edge, so the
  box's trailing edge clears the edge by OVERSHOOT_M (study 13's EDGE_PAST_M, 3 cm).
- Dropped: a start or end off the reachable floor (`heuristic_sweep.reachable_floor`), a heading toward the robot, no
  start distance (IK), or a stroke the skill refuses.

The paper's minimum radius h = 1.1 x gripper width + 2 x cylinder radius uses `gripper_width_m(env, mode)`, the
closed level gripper's width across its ray at cylinder height, measured from the model over the frames of a
reference sweep. Two modes (WIDTH_MODES):

- "jaw tips" (study 15's main run): what enters the gap between two cylinders at sweep height, every arm point
  within JAW_TIP_DEPTH_M of the frontmost one along the ray. The jaws flare backward: 31.1 mm over the front 5 mm,
  35.4 over 10, 39.0 over 15, 43.7 over 20, 48.9 over 30, 57.6 over 50 (2026-12-17, the same on three strokes).
- "gripper" (the paper's rule taken as the whole end effector; study 15's quick_paper_h): the jaws and the gripper
  body (GRIPPER_BODIES), 66.2 mm.

    h = min_radius_m(env, "jaw tips")
    candidate = box_sweep(env, corridor, ["cyl_gray_0", "cyl_gray_2"])            # side=None: the nearer edge
    if candidate.dropped is None: ... sweep_between(env, candidate.start_xy, candidate.end_xy)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from shelf_search.proposals import ph_groups
from shelf_search.robots.so101.runtime.common import retrieval_check
from shelf_search.robots.so101.runtime.common.sweep_handoff import SweepPlanHandoff
from shelf_search.robots.so101.runtime.common.heuristic_sweep import (
    EDGE_PAST_M,
    SIDES,
    Floor,
    reachable_floor,
)
from shelf_search.robots.so101.runtime.common.ngr import Corridor, geom_points
from shelf_search.robots.so101.runtime.common.shelf_env import (
    PUSH_START_GAP_M,
    push_start_back_distance,
)
from shelf_search.robots.so101.runtime.skills import sweep as sweep_skill
from shelf_search.robots.so101.runtime.so101sim import ik, shelf_layout, units
from shelf_search.robots.so101.runtime.so101sim.env import CONTROL_HZ
from shelf_search.robots.so101.runtime.so101sim.primitives import Unreachable

OVERSHOOT_M = (
    EDGE_PAST_M  # the box's trailing edge ends this far past the corridor edge
)
SIDE_TIE_M = 0.001  # box centre this close to equidistant from both edges: push toward the wider free side
MIN_STROKE_M = 0.005  # shorter strokes are dropped (nothing to push)
WIDTH_MODES = ("jaw tips", "gripper")
JAW_TIP_DEPTH_M = (
    0.01  # "jaw tips": arm points this far back from the frontmost one along the ray
)
GRIPPER_BODIES = (
    "gripper",
    "moving_jaw_so101_v1",
)  # "gripper": the jaws and the gripper body
# the reference sweep the width is measured on: across the middle of the board, jaw midpoint (x, y), metres
WIDTH_PROBE_START_XY = (0.38, -0.03)
WIDTH_PROBE_END_XY = (0.38, 0.05)
WIDTH_PROBE_HEIGHT_TOLERANCE_M = (
    0.002  # frames with the jaw midpoint this near sweep height count
)
WIDTH_PROBE_INSIDE_M = 0.03  # ... and this far inside the board's front edge


@dataclass(frozen=True)
class Box:
    """A group's bounding box in corridor coordinates, discs included (metres)."""

    s_min_m: float
    s_max_m: float
    l_min_m: float
    l_max_m: float

    @property
    def centre(self) -> tuple[float, float]:
        return 0.5 * (self.s_min_m + self.s_max_m), 0.5 * (self.l_min_m + self.l_max_m)


@dataclass(frozen=True)
class BoxSweep:
    """The sweep for one group: its cylinders, box, side, stroke (world xy, m), planned robot time of the stroke's
    trajectory (s), and why it was dropped (None if it wasn't)."""

    cylinders: tuple[str, ...]
    box: Box
    side: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    robot_time_s: float = 0.0
    dropped: str | None = None
    sweep_handoff: SweepPlanHandoff | None = field(
        default=None, compare=False, repr=False
    )


def gripper_width_m(env, mode: str) -> float:
    """The closed level gripper's width across its ray at cylinder height on the reference sweep, by `mode` (one of
    WIDTH_MODES; cached on env). Call it with a scene placed: from the env's pose before its first reset the path
    check refuses the probe."""
    cache = env.__dict__.setdefault("_ph_gripper_width_m", {})
    if mode in cache:
        return cache[mode]
    if mode not in WIDTH_MODES:
        raise ValueError(f"width mode {mode!r} not in {WIDTH_MODES}")
    model, layout = env.model, env.env.layout
    plan = sweep_skill.sweep_between(env, WIDTH_PROBE_START_XY, WIDTH_PROBE_END_XY)
    if plan.refused is not None:
        raise RuntimeError(f"gripper width probe refused: {plan.refused}")
    ids = retrieval_check._ids(env)
    probe = mujoco.MjData(model)
    probe.qpos[:] = env.data.qpos
    geoms = [
        g
        for g in ids.arm
        if mode != "gripper" or model.body(model.geom_bodyid[g]).name in GRIPPER_BODIES
    ]
    low, high = layout.board_z, layout.board_z + 2 * shelf_layout.CYL_HALF_HEIGHT
    pan = np.asarray(env.geo.pan_xy, dtype=np.float64)
    widest = 0.0
    for row in plan.trajectory:
        probe.qpos[ids.arm_qpos] = units.to_rad(
            np.asarray(row, dtype=np.float64), ids.gripper_range
        )
        mujoco.mj_kinematics(model, probe)
        jaw = ik.grasp_point(model, probe)
        if (
            abs(jaw[2] - (low + plan.height_m)) > WIDTH_PROBE_HEIGHT_TOLERANCE_M
            or jaw[0] < layout.front_x + WIDTH_PROBE_INSIDE_M
        ):
            continue
        axis = (jaw[:2] - pan) / np.linalg.norm(jaw[:2] - pan)
        across = np.array([-axis[1], axis[0]])
        points = np.concatenate([geom_points(model, probe, g) for g in geoms])
        points = points[(points[:, 2] >= low) & (points[:, 2] <= high)]
        along = (points[:, :2] - jaw[:2]) @ axis
        if mode == "jaw tips":
            points = points[along >= along.max() - JAW_TIP_DEPTH_M]
        l_values = (points[:, :2] - jaw[:2]) @ across
        widest = max(widest, float(l_values.max() - l_values.min()))
    cache[mode] = widest
    return widest


def min_radius_m(env, mode: str) -> float:
    """The paper's h for this env: 1.1 x the gripper width measured by `mode` + 2 x the cylinder radius."""
    return ph_groups.min_radius_m(gripper_width_m(env, mode), shelf_layout.CYL_RADIUS)


def closest_group(env, corridor: Corridor, groups: list[list[str]]) -> list[str]:
    """The group whose member nearest the board's front edge (smallest s) is nearest: the gripper meets it first."""

    def nearest_s(group: list[str]) -> float:
        return min(
            corridor.coordinates(env.env.cylinder_pose(n)["pos"][:2])[0] for n in group
        )

    return min(groups, key=nearest_s)


def group_box(env, corridor: Corridor, names: list[str]) -> Box:
    radius = shelf_layout.CYL_RADIUS
    coords = np.array(
        [corridor.coordinates(env.env.cylinder_pose(n)["pos"][:2]) for n in names]
    )
    return Box(
        float(coords[:, 0].min() - radius),
        float(coords[:, 0].max() + radius),
        float(coords[:, 1].min() - radius),
        float(coords[:, 1].max() + radius),
    )


def preferred_side(env, corridor: Corridor, names: list[str]) -> str:
    """The side the group's box goes by the paper-style rule: the nearer corridor edge, a tie to more free floor."""
    return _side(
        corridor, group_box(env, corridor, names), reachable_floor(env.env.layout)
    )


def start_distance(env, name: str, heading: float) -> float:
    return push_start_back_distance(
        env,
        env.env.cylinder_pose(name)["pos"][:2],
        heading,
        sweep_skill.SWEEP_HEIGHTS_M[0],
        cylinder=name,
    )


def box_sweep(
    env, corridor: Corridor, names: list[str], side: str | None = None, *, distance=None
) -> BoxSweep:
    """The sweep pushing the group `names` sideways out of the corridor (see the module docstring); `side` ("left"
    or "right") overrides the nearer-edge rule."""
    radius = shelf_layout.CYL_RADIUS
    floor = reachable_floor(env.env.layout)
    box = group_box(env, corridor, names)
    side = side or _side(corridor, box, floor)
    sign = SIDES[side]
    push = sign * corridor.across
    heading = math.atan2(push[1], push[0])
    coords = {
        n: corridor.coordinates(env.env.cylinder_pose(n)["pos"][:2]) for n in names
    }
    line_s = max(s for s, _ in coords.values())
    dropped = BoxSweep(
        tuple(names), box, side, (math.nan, math.nan), (math.nan, math.nan)
    )
    try:
        back = {
            n: start_distance(env, n, heading)
            if distance is None
            else distance(n, heading)
            for n in names
        }
    except Unreachable:
        return _dropped(dropped, "no start distance (IK)")
    start_along = min(
        sign * l - back[n] for n, (_, l) in coords.items()
    )  # along the push
    trailing = min(names, key=lambda n: sign * coords[n][1])
    edge_along = corridor.left_l_m if sign > 0 else -corridor.right_l_m
    end_along = edge_along + radius + OVERSHOOT_M - (back[trailing] - PUSH_START_GAP_M)
    start, end = (
        corridor.world(line_s, sign * start_along),
        corridor.world(line_s, sign * end_along),
    )
    candidate = BoxSweep(tuple(names), box, side, tuple(start), tuple(end))
    if end_along - start_along < MIN_STROKE_M:
        return _dropped(candidate, "no travel")
    if sweep_skill.toward_robot(heading):
        return _dropped(candidate, "toward the robot")
    if not (floor.contains(start) and floor.contains(end)):
        return _dropped(candidate, "off the reachable floor")
    plan = sweep_skill.sweep_between(env, start, end)
    if plan.refused is not None:
        return _dropped(candidate, f"refused: {plan.refused.split(':')[0]}")
    return BoxSweep(
        tuple(names),
        box,
        side,
        tuple(start),
        tuple(end),
        len(plan.trajectory) / CONTROL_HZ,
        sweep_handoff=SweepPlanHandoff.capture(env, start, end, plan, sweep_skill),
    )


def _side(corridor: Corridor, box: Box, floor: Floor) -> str:
    """The nearer corridor edge to the box centre; a tie goes to the side with more free floor."""
    centre_s, centre_l = box.centre
    to_left, to_right = corridor.left_l_m - centre_l, centre_l - corridor.right_l_m
    if abs(to_left - to_right) > SIDE_TIE_M:
        return "left" if to_left < to_right else "right"
    free = {side: _free_width_m(corridor, centre_s, side, floor) for side in SIDES}
    return max(free, key=free.get)


def _free_width_m(corridor: Corridor, s_m: float, side: str, floor: Floor) -> float:
    """From the corridor's edge on `side`, at s, across the corridor to the reachable floor's boundary (0 if the
    edge is already off the floor)."""
    sign = SIDES[side]
    edge = corridor.world(s_m, corridor.left_l_m if sign > 0 else corridor.right_l_m)
    if not floor.contains(edge):
        return 0.0
    direction = sign * corridor.across
    limits = []
    for axis, (low, high) in enumerate(
        ((floor.x_min_m, floor.x_max_m), (floor.y_min_m, floor.y_max_m))
    ):
        if direction[axis] > 0:
            limits.append((high - edge[axis]) / direction[axis])
        elif direction[axis] < 0:
            limits.append((low - edge[axis]) / direction[axis])
    return float(min(limits))


def _dropped(candidate: BoxSweep, reason: str) -> BoxSweep:
    return BoxSweep(
        candidate.cylinders,
        candidate.box,
        candidate.side,
        candidate.start_xy,
        candidate.end_xy,
        dropped=reason,
    )
