"""Study 23 proposals with static entry checking and VAMP repair before physics."""

import zlib

import numpy as np


def endpoint_seed(slot, start):
    """Equal entry targets in the same layout get the same planner seed."""
    coords = np.asarray(start, dtype="<f8")
    return zlib.crc32(coords.tobytes(), 2400 + slot)
