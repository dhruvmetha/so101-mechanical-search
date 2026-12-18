"""The red's retrieval corridor on the shelf floor, and which cylinders block it.

The level gripper reaches the red along the ray from the pan axis through the red, grasps it and pulls it straight
back out along the same ray, so everything it touches lies in a strip on that ray. The strip here is measured, not
assumed: the planned pick (`retrieval_check.pick_approach_poses`, the same plan the retrieval check uses) is posed
frame by frame with the gripper open, and every part of an arm geom between the board and the cylinder tops, over
the shelf floor, is projected onto the ray (s, along it from the pan axis) and across it (l, positive to the robot's
left). The corridor is the bounding strip of those points, widened by CORRIDOR_MARGIN_M on each side, from the
board's front edge to the gripper's deepest point. The held red on the way out (radius r, centred on the ray) lies
inside it. For r 2.25 cm cylinders the strip is about 41.5 mm to the right of the ray and 50 mm to its left, and
reaches 6.4 mm past the red's centre (three red positions, 2026-12-14).

A blocker is a gray whose footprint disc overlaps the corridor. Difficulty by blocker count: easy 1, medium 2, hard
more than 2; "none" when the red can't be retrieved but no gray is in the corridor (a wall or the path check).

    corridor = retrieval_corridor(env)           # None if the pick plan fails IK
    names = blockers(env, corridor)
    level = difficulty(len(names))
"""

from __future__ import annotations

from dataclasses import dataclass

import common  # noqa: F401  sets sys.path and MUJOCO_GL before mujoco loads
import mujoco
import numpy as np

from common import retrieval_check
from so101sim import shelf_layout
from so101sim.primitives import Unreachable
from so101sim.shelf import TARGET

CORRIDOR_MARGIN_M = retrieval_check.ARM_GRAY_MARGIN_M  # the retrieval check's own arm-gray margin, 5 mm
DIFFICULTY_LEVELS = ("none", "easy", "medium", "hard")  # 0, 1, 2, more than 2 blockers


@dataclass(frozen=True)
class Corridor:
    """A strip on the board along the ray from `origin_xy` (the pan axis) through the red. Coordinates: s along
    `axis` from the origin, l along `across` (the axis turned 90 deg to the robot's left). Metres."""

    origin_xy: np.ndarray
    axis: np.ndarray
    across: np.ndarray
    near_s_m: float  # the board's front edge on the ray
    far_s_m: float  # the gripper's deepest point
    right_l_m: float  # most negative l (robot's right side), margin included
    left_l_m: float  # most positive l, margin included

    def coordinates(self, xy: np.ndarray) -> tuple[float, float]:
        """(s, l) of a world point."""
        offset = np.asarray(xy, dtype=np.float64)[:2] - self.origin_xy
        return float(offset @ self.axis), float(offset @ self.across)

    def world(self, s_m: float, l_m: float) -> np.ndarray:
        """The world xy of corridor coordinates (s, l)."""
        return self.origin_xy + s_m * self.axis + l_m * self.across

    def overlap_m(self, xy: np.ndarray, radius_m: float) -> float:
        """How far a disc of `radius_m` at `xy` reaches into the strip (positive: overlapping; negative: the gap)."""
        s, l = self.coordinates(xy)
        ds = max(self.near_s_m - s, 0.0, s - self.far_s_m)
        dl = max(self.right_l_m - l, 0.0, l - self.left_l_m)
        if ds == 0 and dl == 0:  # the centre is inside: overlap is the distance to the nearest edge plus the radius
            return radius_m + min(s - self.near_s_m, self.far_s_m - s, l - self.right_l_m, self.left_l_m - l)
        return radius_m - float(np.hypot(ds, dl))


def retrieval_corridor(env) -> Corridor | None:
    """The red's corridor in the current state, measured from the planned pick; None if the pick plan fails IK."""
    model, inner = env.model, env.env
    layout = inner.layout
    origin = np.asarray(env.geo.pan_xy, dtype=np.float64)
    red = inner.cylinder_pose(TARGET)["pos"][:2]
    axis = (red - origin) / np.linalg.norm(red - origin)
    across = np.array([-axis[1], axis[0]])
    near_s = (layout.front_x - origin[0]) / axis[0]
    low, high = layout.board_z, layout.board_z + 2 * shelf_layout.CYL_HALF_HEIGHT
    arm = tuple(sorted(inner._arm_ids))
    s_values, l_values = [], []
    try:
        for probe in retrieval_check.pick_approach_poses(env):
            for geom in arm:
                points = geom_points(model, probe, geom)
                points = points[(points[:, 2] >= low) & (points[:, 2] <= high), :2] - origin
                s, l = points @ axis, points @ across
                over_floor = s >= near_s
                s_values.append(s[over_floor])
                l_values.append(l[over_floor])
    except Unreachable:
        return None
    s_all, l_all = np.concatenate(s_values), np.concatenate(l_values)
    return Corridor(origin_xy=origin, axis=axis, across=across, near_s_m=float(near_s),
                    far_s_m=float(s_all.max()) + CORRIDOR_MARGIN_M,
                    right_l_m=float(l_all.min()) - CORRIDOR_MARGIN_M, left_l_m=float(l_all.max()) + CORRIDOR_MARGIN_M)


def blockers(env, corridor: Corridor) -> list[str]:
    """Grays on the board whose footprint overlaps the corridor, nearest the front edge first."""
    inner = env.env
    radius = shelf_layout.CYL_RADIUS  # call time: common.cylinder_size may change it
    found = []
    for name in inner.grays:
        xy = inner.cylinder_pose(name)["pos"][:2]
        if inner.layout.on_board(xy) and corridor.overlap_m(xy, radius) > 0:
            found.append((corridor.coordinates(xy)[0], name))
    return [name for _, name in sorted(found)]


def difficulty(n_blockers: int) -> str:
    """none (0), easy (1), medium (2) or hard (more than 2)."""
    return DIFFICULTY_LEVELS[min(n_blockers, len(DIFFICULTY_LEVELS) - 1)]


def geom_points(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> np.ndarray:
    """World points bounding a geom: a mesh's vertices, else the corners of its local bounding box."""
    rotation, position = data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom]
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        local = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(np.float64)
    else:
        centre, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
        local = centre + signs * half
    return local @ rotation.T + position
