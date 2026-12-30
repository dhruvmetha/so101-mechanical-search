"""One scene per task. Only reconstruct unique reachable grasp failures."""

from shelf_search.robots.so101.runtime import alternatives
from shelf_search.robots.so101.runtime import approach


def multi_grasp(env, seed):
    """Live StrokeEvaluator retrieval callback for future search methods."""
    commands, meta = approach.plan(env, seed)
    if commands is not None or "carry" in meta or "carry" in meta["status"]:
        return commands, meta
    history = dict(attempts={}, choice=None)
    commands, result = alternatives.fallback(env, seed, meta, history)
    return commands, dict(result, grid=history)
