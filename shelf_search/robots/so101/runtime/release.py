"""Disengage along the final stroke, then require a clear geometric exit."""

import copy

import mujoco
import numpy as np
from shelf_search.robots.so101.runtime.so101sim.shelf import TARGET

ENTRY_M = 0.002
EXIT_M = 0.001
RETRIEVE_M = 0.002
REVERSE_FRAMES = 6


class IncompleteStroke(ValueError):
    pass


def reverse(stroke):
    """Retrace up to six 30 Hz low-speed targets (~4 mm), excluding both holds."""
    if len(stroke) < 4 or not np.all(stroke[-3:] == stroke[-1]):
        raise IncompleteStroke(
            "Expected two endpoint holds and at least one previous target"
        )
    return stroke[-4::-1][:REVERSE_FRAMES].copy()


def samples(start, path, subdivisions):
    """Sample every segment, including the achieved start and exact final goal."""
    line = np.vstack((start, path))
    dense = np.linspace(line[:-1], line[1:], subdivisions, endpoint=False, axis=1)
    return np.vstack((dense.reshape(-1, 6), line[-1]))


def padded(model, inner, margin, *, exempt_red=False):
    """Inflate cylinder radius and half-height on a private, static model only."""
    probe = copy.copy(model)
    probe.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    for i in inner._cyl_geoms:
        if exempt_red and i == inner._geom[TARGET]:
            continue
        if probe.geom_type[i] != mujoco.mjtGeom.mjGEOM_CYLINDER:
            raise ValueError("Cylinder margin requires cylinder geometry")
        probe.geom_size[i, :2] += margin
        probe.geom_aabb[i, 3:] += margin
        probe.geom_rbound[i] += 2 * margin
    return probe


def geometric_view(env, margin, *, retrieval=False):
    """Preserve the live arm and object state. Never step this geometry-only view."""
    view = copy.copy(env)
    view._probe_model = padded(env._probe_model, env.env, margin, exempt_red=retrieval)
    if retrieval:
        # Rigid-payload checks use the shelf's original support-plane tolerance.
        view.model = padded(env.model, env.env, margin, exempt_red=True)
    return view
