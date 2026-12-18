"""Planner comparison tables shared by studies 14 and 15: earlier studies' trials on the same scenes (matched by scene
seed), one summary row per method, and the markdown table.

    rows13, mismatched = earlier_trials(STUDY13_TRIALS, seeds, rename=STUDY13_METHODS)
    print(markdown(by_n, "n_cylinders", "Cylinder count"))
"""

from __future__ import annotations

from pathlib import Path

import common  # noqa: F401  sets sys.path and MUJOCO_GL before mujoco loads
import numpy as np

from common import random_sweeps, runner, sweep_methods

STUDY13_METHODS = {"random": "random (study 13)", "heuristic": "heuristic (study 13)"}
NO_BLOCKED_SCENE = "no blocked scene"
NOT_TRIALS = (NO_BLOCKED_SCENE, sweep_methods.NO_EXECUTABLE_SWEEP, "glitch")  # left out of the rates, counted


def scene_seeds(rows: list[dict]) -> dict[tuple[int, int], str]:
    """(N, scene) -> scene seed, for this run's drawn scenes."""
    return {(r["n_cylinders"], r["scene"]): r["scene_seed"] for r in rows if r["outcome"] != NO_BLOCKED_SCENE}


def earlier_trials(path: Path, seeds: dict[tuple[int, int], str], rename: dict[str, str] | None = None,
                   methods: set[str] | None = None) -> tuple[list[dict], int]:
    """An earlier study's trials on these scenes (same N, scene and seed), with methods renamed by `rename` and kept
    if in `methods` (None: all); and how many of these scenes had a different seed there (should be 0). Rows of
    study 13 (one sweep) get `executed_sweeps`."""
    if not path.exists():
        return [], 0
    matched, mismatched = [], set()
    for r in (runner.typed(r) for r in runner.read_csv(path)):
        key = (r["n_cylinders"], r["scene"])
        if key not in seeds or r["outcome"] == NO_BLOCKED_SCENE:
            continue
        if r["scene_seed"] != seeds[key]:
            mismatched.add(key)
            continue
        method = (rename or {}).get(r["method"], r["method"])
        if methods is not None and method not in methods:
            continue
        row = {**r, "method": method}
        if "executed_sweeps" not in r or r["executed_sweeps"] is None or r["executed_sweeps"] == "":
            row["executed_sweeps"] = int(r["outcome"] != sweep_methods.NO_EXECUTABLE_SWEEP)
        matched.append(row)
    return matched, len(mismatched)


def summary_row(rows: list[dict]) -> dict:
    """Trials, full retrievals (with a 95% interval), topples, mean sweeps run, simulations and planning time."""
    n = len(rows)
    retrieved = sum(bool(r["retrieved"]) for r in rows)

    def mean(key: str) -> float | None:
        values = [r[key] for r in rows if r.get(key) is not None and r.get(key) != ""]
        return round(float(np.mean(values)), 2) if values else None

    return {"trials": n, "retrieved": retrieved, "retrieved_rate": round(retrieved / n, 3) if n else None,
            "retrieved_ci95": random_sweeps.wilson(retrieved, n), "toppled": sum(bool(r["toppled"]) for r in rows),
            "mean_sweeps": mean("executed_sweeps"), "mean_simulations": mean("simulations"),
            "mean_planning_s": mean("planning_s")}


def tables(trials: list[dict], method_order: list[str], levels: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """By N and method (all N together last), and by difficulty and method; NOT_TRIALS left out."""
    trials = [r for r in trials if r["outcome"] not in NOT_TRIALS]
    by_n = [{"n_cylinders": n, "method": m, **summary_row(chosen)}
            for n in [*sorted({r["n_cylinders"] for r in trials}), "all"] for m in method_order
            if (chosen := [r for r in trials if r["method"] == m and (n == "all" or r["n_cylinders"] == n)])]
    by_level = [{"difficulty": d, "method": m, **summary_row(chosen)} for d in levels
                for m in method_order if (chosen := [r for r in trials if r["method"] == m and r["difficulty"] == d])]
    return by_n, by_level


def markdown(table: list[dict], key: str, label: str, intervals: bool = False) -> str:
    """The table as markdown; with `intervals`, each retrieval rate with its 95% Wilson interval."""
    def number(value, unit: str = "") -> str:
        return "-" if value is None else f"{value}{unit}"

    def retrieved(r: dict) -> str:
        text = f"{r['retrieved']} ({r['retrieved_rate']:.0%}"
        if intervals:
            low, high = r["retrieved_ci95"]
            text += f"; {low:.0%} to {high:.0%}"
        return text + ")"

    lines = [f"| {label} | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r[key]} | {r['method']} | {r['trials']} | {retrieved(r)} | "
              f"{r['toppled']} | {number(r['mean_sweeps'])} | {number(r['mean_simulations'])} | "
              f"{number(r['mean_planning_s'], ' s')} |" for r in table]
    return "\n".join(lines)
