"""Outcome-blind and failure-responsive orders for a frozen sweep bank.

The policy only orders supplied candidates.  It never updates geometry, learns
across scenes, or treats an outcome as a score for an untried candidate.
Feedback simply suppresses candidates geometrically close to failed paths, with
the endpoint emphasized by the observed failure phase.
"""

from collections.abc import Mapping

import numpy as np

from shelf_search.robots.so101.runtime.land_rank import score


def order(positions, blockers, candidates, mode):
    """Yield frozen-bank indices one at a time, accepting a failed outcome.

    ``geometry`` is the historical stable decreasing ``land_rank.score``.
    ``diverse`` greedily combines that fixed score with distance from paths
    already selected.  ``feedback`` starts from the same rule and, after a
    non-empty mapping, adds a local penalty around the failed endpoint(s).
    An empty mapping is deliberately a no-op, so it is a paired blind control.
    """
    if mode not in {"geometry", "diverse", "feedback"}:
        raise ValueError("unknown feedback mode: " + repr(mode))
    paths = _paths(candidates)
    n = len(paths)
    if mode == "geometry":
        # Python's stable sort makes original bank order the documented tie
        # break, exactly as the existing ranked-free baseline does.
        scores = [score(positions, blockers, *path) for path in paths]
        yield from sorted(range(n), key=lambda i: scores[i], reverse=True)
        return

    base = np.asarray(
        [score(positions, blockers, *path) for path in paths], dtype=float
    )
    # Score has arbitrary units.  A rank-derived primary term preserves its
    # order while making the geometric distance weight scene-scale independent.
    rank = _rank_utility(base)
    selected = []
    penalties = np.zeros(n, dtype=float)
    for _ in range(n):
        remaining = np.ones(n, dtype=bool)
        remaining[selected] = False
        diversity = _diversity(paths, selected)
        value = rank + 0.45 * diversity - penalties
        value[~remaining] = -np.inf
        # argmax returns the lowest original index on exact ties.
        index = int(np.argmax(value))
        outcome = yield index
        selected.append(index)
        if mode == "feedback" and outcome is not None:
            if not isinstance(outcome, Mapping):
                raise TypeError("feedback outcome must be a mapping")
            if outcome:
                penalties += _failure_penalty(paths, index, outcome)


def _paths(candidates):
    paths = np.asarray(candidates, dtype=float)
    if paths.size == 0:
        return np.empty((0, 2, 2), dtype=float)
    if paths.ndim != 3 or paths.shape[1:] != (2, 2):
        raise ValueError("candidates must be pairs of two-vector endpoints")
    if not np.isfinite(paths).all():
        raise ValueError("candidate endpoints must be finite")
    return paths


def _rank_utility(scores):
    n = len(scores)
    utility = np.zeros(n, dtype=float)
    for place, index in enumerate(
        sorted(range(n), key=lambda i: scores[i], reverse=True)
    ):
        utility[index] = (n - place) / max(n, 1)
    return utility


def _diversity(paths, selected):
    if not selected:
        return np.zeros(len(paths), dtype=float)
    # Mean paired-endpoint distance; 6 cm is a meaningfully different sweep.
    distance = np.linalg.norm(
        paths[:, None] - paths[np.asarray(selected)][None], axis=3
    ).mean(axis=2)
    return np.minimum(distance.min(axis=1) / 0.060, 1.0)


def _failure_penalty(paths, failed, outcome):
    """Local, type-specific suppression; outcome values never reward a path."""
    start = np.linalg.norm(paths[:, 0] - paths[failed, 0], axis=1)
    end = np.linalg.norm(paths[:, 1] - paths[failed, 1], axis=1)
    both = 0.5 * (start + end)
    phase = _failure_type(outcome)
    if phase == "entry":
        distance, weight = start, 0.85
    elif phase == "exit":
        distance, weight = end, 0.85
    elif phase == "red":
        distance, weight = both, 0.95
    elif phase == "miss":
        distance, weight = both, 0.40
    else:  # near-clean failures: avoid only near duplicates.
        distance, weight = both, 0.25
    return weight * np.maximum(0.0, 1.0 - distance / 0.035)


def _failure_type(outcome):
    if outcome.get("entry_hit") or outcome.get("first_phase") == "entry":
        return "entry"
    if outcome.get("exit_hit") or outcome.get("first_phase") == "exit":
        return "exit"
    if (
        outcome.get("sweep_arm_red")
        or outcome.get("pick_red_gray")
        or outcome.get("pull_red_gray")
    ):
        return "red"
    if not (
        outcome.get("stroke_hit") or outcome.get("entry_hit") or outcome.get("exit_hit")
    ):
        return "miss"
    return "near_clean"
