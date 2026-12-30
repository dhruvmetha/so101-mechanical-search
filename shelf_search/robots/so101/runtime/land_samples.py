"""One deterministic draw for the fixed one-sweep landscape presets.

Drawing never plans or executes a sweep.  In particular, the caller records a
kinematic/path refusal and asks for its next draw; it must not silently discard
a sampled miss here.
"""

from dataclasses import dataclass
import math

import numpy as np

from shelf_search.robots.so101.runtime.common.shelf_env import push_start_back_distance
from shelf_search.robots.so101.runtime.skills import sweep


# Match common.heuristic_sweep's random baseline and common.random_sweeps'
# cylinder-conditioned sampler exactly where their distributions overlap.
FLOOR_INSET_M = 0.02
LENGTH_RANGE_M = (0.02, 0.12)
MAX_DIRECTION_DEG = 180 - sweep.TOWARD_ROBOT_HALF_ANGLE_DEG
START_SIDEWAYS_M = 0.01
START_BACK_M = 0.01


@dataclass(frozen=True)
class Step:
    cylinder: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    fallback: bool = False


def bounds(env) -> tuple[float, float, float, float]:
    """Reachable shelf-floor rectangle used by uniform sampling and CEM."""
    layout = env.env.layout
    return (
        float(layout.front_x),
        float(layout.back_x - FLOOR_INSET_M),
        float(-layout.half_width + FLOOR_INSET_M),
        float(layout.half_width - FLOOR_INSET_M),
    )


def draw(env, family: str, blockers: list[str], rng: np.random.Generator) -> Step:
    """Draw exactly one fixed-sweep candidate from ``family``.

    ``uniform`` draws independent endpoints without a length or heading filter.
    ``cylinder`` samples any live cylinder (including red); ``blocker`` limits
    that same sampler to ``blockers``, reverting to all cylinders only when
    there are no blockers.
    """
    if family == "uniform":
        start, end = _uniform_points(bounds(env), rng)
        return Step("", _tuple(start), _tuple(end))
    names = tuple(env.env.cyls)
    if family == "cylinder":
        return _cylinder_step(env, names, rng)
    if family == "blocker":
        chosen = tuple(blockers)
        return _cylinder_step(env, chosen or names, rng, fallback=not bool(chosen))
    raise ValueError("unknown sample family: " + family)


def _uniform_points(box, rng):
    xmin, xmax, ymin, ymax = box
    return rng.uniform([xmin, ymin], [xmax, ymax], size=(2, 2))


def _cylinder_step(env, names, rng, fallback=False):
    if not names:
        raise ValueError("cylinder sampler needs at least one cylinder")
    # These five draws, in this order, are random_sweeps.sample_sweep's
    # historical stream.  Do not make them conditional on a later refusal.
    cylinder = names[int(rng.integers(len(names)))]
    direction = math.radians(float(rng.uniform(-MAX_DIRECTION_DEG, MAX_DIRECTION_DEG)))
    length = float(rng.uniform(*LENGTH_RANGE_M))
    sideways = float(rng.uniform(-START_SIDEWAYS_M, START_SIDEWAYS_M))
    extra_back = float(rng.uniform(0, START_BACK_M))
    unit = np.array([math.cos(direction), math.sin(direction)])
    left = np.array([-math.sin(direction), math.cos(direction)])
    xy = np.asarray(env.env.cylinder_pose(cylinder)["pos"][:2], dtype=float)
    back = push_start_back_distance(
        env, xy, direction, sweep.SWEEP_HEIGHTS_M[0], cylinder=cylinder
    )
    start = xy - (back + extra_back) * unit + sideways * left
    return Step(cylinder, _tuple(start), _tuple(start + length * unit), fallback)


def _tuple(xy):
    return float(xy[0]), float(xy[1])
