import numpy as np


def _boundaries(raw):
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] != 6 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected finite pick commands")
    changes = np.flatnonzero(raw[:, 5] != raw[0, 5])
    if not len(changes):
        raise ValueError("Missing grasp closure")
    close = int(changes[0])
    goal = close - 1
    while goal > 0 and np.array_equal(raw[goal - 1], raw[goal]):
        goal -= 1
    motion = np.flatnonzero(np.any(raw[close:, :5] != raw[goal, :5], axis=1))
    if not len(motion):
        raise ValueError("Missing post-grasp lift")
    lift = close + int(motion[0])
    return goal, close, lift
