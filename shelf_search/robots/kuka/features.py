"""Geometric features shared by KUKA ranking policies."""

import numpy as np
from math import hypot


def _projection(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    if length < 1e-10:
        return 0.0, float("inf"), length, (0.0, 0.0)
    ux, uy = dx / length, dy / length
    along = (point[0] - start[0]) * ux + (point[1] - start[1]) * uy
    perp = abs((point[0] - start[0]) * uy - (point[1] - start[1]) * ux)
    return along, perp, length, (ux, uy)


def ranks(graph, unavailable, start="cyl_red"):
    """Sum products over simple paths. With one grasp all blocked edges have unit weight."""
    scores = {}

    def walk(node, seen):
        if node in seen or node in unavailable:
            return
        if not graph[node]:
            if node != start:
                scores[node] = scores.get(node, 0) + 1
        for nxt in graph[node]:
            walk(nxt, seen | {node})

    walk(start, set())
    return scores


def segments(p, a, b):
    x, y = p
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = max(hypot(dx, dy), 1e-10)
    along = ((x - a[0]) * dx + (y - a[1]) * dy) / length
    u = min(1.0, max(0.0, along / length))
    return hypot(x - a[0] - u * dx, y - a[1] - u * dy), along, length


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
