"""Small deterministic CEM proposal distribution for one-sweep shelf trials.

The runner owns feasibility: draw proposals, discard infeasible ones, then call
``update`` only with the eight executable attempts and their evaluation fields.
"""

from __future__ import annotations

import numpy as np


BATCH = 8
MAX_GENERATIONS = 8


def _xyxy(attempt):
    start, end = attempt["start"], attempt["end"]
    return np.asarray((*start, *end), dtype=float)


def objective(attempt):
    """Higher is better; all terms are available after a completed attempt.

    Optional geometric measurements deliberately dominate near-miss ranking, so
    CEM gets useful feedback even while every retrieval is unsuccessful.
    """
    clearance = attempt.get("clearance_m")
    if clearance is None:
        clearance = attempt.get("clearance_mm", 0) / 1000.0
    score = float(clearance) * 1000.0
    score -= 30.0 * float(attempt.get("blocker_count", 0))
    score += 80.0 * bool(attempt.get("clean")) + 35.0 * bool(attempt.get("full"))
    score += 12.0 * bool(attempt.get("held_pick")) + 8.0 * bool(attempt.get("held_end"))
    score += min(20.0, max(-20.0, float(attempt.get("gap_mm", 0.0))))
    score -= 8.0 * bool(attempt.get("entry_hit")) + 12.0 * bool(attempt.get("exit_hit"))
    score -= 25.0 * bool(attempt.get("toppled")) + 15.0 * bool(
        attempt.get("sweep_arm_red")
    )
    score -= 0.05 * float(attempt.get("peak_force_n", 0.0))
    score -= 0.5 * float(attempt.get("peak_tilt_deg", 0.0))
    return score


class CEM:
    """Diagonal-Gaussian CEM over ``(start_x, start_y, end_x, end_y)``."""

    def __init__(self, bounds, rng):
        xmin, xmax, ymin, ymax = map(float, bounds)
        if not xmin < xmax or not ymin < ymax:
            raise ValueError(
                "bounds must be (xmin, xmax, ymin, ymax) with positive spans"
            )
        self.bounds = (
            np.array([xmin, ymin, xmin, ymin]),
            np.array([xmax, ymax, xmax, ymax]),
        )
        self.rng = rng
        lo, hi = self.bounds
        self.mean = (lo + hi) / 2
        self.std = (hi - lo) / np.sqrt(12)  # uniform-ish first generation
        self.generation = 0

    def draw(self):
        """Draw one clipped XYXY action.  Feasibility filtering remains external."""
        lo, hi = self.bounds
        # A persistent uniform component avoids premature collapse after noisy physics.
        if self.generation and self.rng.random() < 0.20:
            x = self.rng.uniform(lo, hi)
        else:
            x = self.rng.normal(self.mean, self.std)
        x = np.clip(x, lo, hi)
        return tuple(x[:2]), tuple(x[2:])

    def update(self, batch, scores=None):
        """Fit the next distribution from the best three of exactly eight attempts."""
        if self.generation >= MAX_GENERATIONS:
            raise RuntimeError("CEM generation budget exhausted")
        if len(batch) != BATCH:
            raise ValueError(f"CEM update requires exactly {BATCH} executable attempts")
        values = np.asarray([_xyxy(a) for a in batch])
        lo, hi = self.bounds
        if np.any(values < lo) or np.any(values > hi):
            raise ValueError("attempt lies outside CEM bounds")
        if scores is None:
            scores = [objective(a) for a in batch]
        if len(scores) != BATCH or not np.isfinite(scores).all():
            raise ValueError("One finite score required per trial")
        order = np.argsort(scores, kind="stable")[::-1]
        elite = values[order[:3]]
        # Smooth update makes successive noisy physical batches less brittle.
        self.mean = 0.55 * self.mean + 0.45 * elite.mean(axis=0)
        floor = (hi - lo) * 0.08
        self.std = np.maximum(floor, 0.60 * self.std + 0.40 * elite.std(axis=0))
        self.generation += 1
        return {
            "generation": self.generation,
            "objective": [float(scores[i]) for i in order],
            "elite_indices": [int(i) for i in order[:3]],
        }
