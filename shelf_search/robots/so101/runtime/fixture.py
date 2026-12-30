"""Compare one-sweep policies from the exact same Study 16 layouts."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
from shelf_search.robots.so101.runtime.common import (
    cylinder_size,
    random_sweeps,
    scenes,
)
from shelf_search.robots.so101.runtime.common.shelf_env import RedAndGraysShelf
from shelf_search.robots.so101.runtime.skills import sweep


GRID = Path(__file__).with_name("reach_grid.csv")


class NoImages:
    """Study uses known poses. Avoid allocating rendering contexts in CPU workers."""

    def __init__(self, *args, **kwargs):
        pass

    def enable_segmentation_rendering(self):
        pass

    def close(self):
        pass


def setup_sweep(*, cylinders=None):
    """Use an exact model for a known scene, or the reusable legacy pool if unspecified."""
    # Use the same lowest sweep height throughout. Other heights are not retries.
    sweep.SWEEP_HEIGHTS_M = (0.023,)
    cylinder_size.use(cylinder_size.CylinderSize(0.0225, 0.05))
    with patch.object(mujoco, "Renderer", NoImages):
        model = cylinder_size.shelf_model(cylinders) if cylinders is not None else None
        env = RedAndGraysShelf(model=model)
    env.env._obs = lambda: {}
    zone = scenes.graspable_cells(GRID, grid_m=0.02)

    # Nearly tangent cylinder pairs can report centimeter-scale overlap at 1e-6.
    for model in (env.model, env._probe_model):
        model.opt.ccd_tolerance = 1e-9

    return env, zone


def place(env, zone, seed):
    parts = list(map(int, seed.split("-")))
    _, n, index, _ = parts
    settings = SimpleNamespace(
        n_grays=n - 1,
        max_placement_tries=500,
        zone_grid_m=0.02,
        scene_prefix=f"n{n:02d}",
        friction=0.55,
        description="",
    )
    scene = random_sweeps.draw_candidate(
        settings, index, env.env.layout, zone, seed=parts
    )
    scenes.place_scene(env, scene)
    return scene


def place_checked(env, zone, scene):
    """Reconstruct a frozen layout before any planning or replay."""
    place(env, zone, scene["seed"])
    positions = scene["positions"]
    if set(positions) != set(env.env.cyls):
        raise ValueError(f"Wrong cylinders for {scene['seed']}")
    errors = []
    for name, xy in positions.items():
        if np.shape(xy) != (2,) or not np.isfinite(xy).all():
            raise ValueError(f"Invalid position for {name}")
        errors.append(np.linalg.norm(env.env.cylinder_pose(name)["pos"][:2] - xy))
    if not np.all(np.array(errors) < 1e-5):
        raise ValueError(f"Layout mismatch for {scene['seed']}")
    return max(errors)


def root_state(env):
    return env.data.qpos.copy(), env.data.qvel.copy(), env.data.time


def check_root(env, root):
    q, v, t = root
    if (
        env.env._steps
        or env.data.time != t
        or not np.array_equal(env.data.qpos, q)
        or not np.array_equal(env.data.qvel, v)
    ):
        raise RuntimeError("Simulation leaked into next action")
