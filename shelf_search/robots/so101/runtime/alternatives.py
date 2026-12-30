"""Paired one-sweep comparison against the recorded Study 26 combined policy."""

import time

from shelf_search.robots.so101.runtime import grasp


def fallback(env, seed, meta, history):
    """Apply the frozen Study 28 grid to one confirmed grasp rejection."""
    history["original_reason"] = meta["reason"]
    before = time.process_time()
    try:
        if meta["reason"] != "red_outside_action_box":
            for variant, cmd, status in grasp.alternatives(env, seed):
                history["attempts"][variant.name] = status
                if cmd is not None:
                    history["choice"] = variant.name
                    return cmd, dict(status="feasible", alternative=variant.name)
            if not history["attempts"]:
                history["skip"] = "reference_ik"
        return None, meta
    finally:
        history["extra_cpu"] = time.process_time() - before
