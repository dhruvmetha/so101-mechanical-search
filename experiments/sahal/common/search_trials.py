"""What the search studies' runs (15 and 16) share: plans stored as JSON and back, a planner family's methods run on
one scene into trial rows, the group statistics, and a stored plan filmed.

    rows = run_families(env, methods, plan_family, reused, search_planners)
    report = film(env, row, steps_from_json(row["plan"]), label, path)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import common  # noqa: F401  sets sys.path and MUJOCO_GL before mujoco loads
import numpy as np

from common import comparison, group_cbs, imm4m, ph_planner, retrieval_check, sweep_videos
from skills import sweep as sweep_skill
from so101sim.env import CONTROL_HZ
from so101sim.shelf import TARGET

MULTI_BLOCKER_SWEEP = 2  # a sweep that moved at least this many blockers moved "2+ blockers"
VIDEO_AFTER_FAILURE_S = 2.0  # a failure's video holds this long after it


def plan_json(steps: list[imm4m.Step]) -> str:
    """The plan as JSON, floats at full precision so a replay runs the same strokes; group sweeps with their PH
    fields (group-CBS ones also with "source" and the heading), I-M4M's and the checked heuristic's with CBS's goal."""
    plan = []
    for s in steps:
        entry = {"cylinder": s.cylinder, "start": list(s.start_xy), "end": list(s.end_xy)}
        if isinstance(s, ph_planner.GroupStep):
            entry.update({"radius_m": s.radius_m, "n_groups": s.n_groups, "n_blockers": s.n_blockers,
                          "robot_time_s": s.robot_time_s, "side": s.side, "fallback": s.fallback})
            if isinstance(s, group_cbs.CbsGroupStep):
                entry.update({"source": "group cbs", "goal": list(s.goal_xy), "exit_deg": s.exit_deg})
        else:
            entry.update({"goal": list(s.goal_xy), "path_sweeps": s.path_sweeps})
        plan.append(entry)
    return json.dumps(plan)


def steps_from_json(text: str) -> list[imm4m.Step]:
    """A stored plan back as steps (study 15's paper_h tiny test stored no side or fallback: "", False)."""
    steps = []
    for d in json.loads(text):
        start, end = tuple(d["start"]), tuple(d["end"])
        if d.get("source") == "group cbs":
            steps.append(group_cbs.CbsGroupStep(d["cylinder"], start, end, tuple(d["goal"]), 1, d["radius_m"],
                                                d["n_groups"], d["n_blockers"], d["robot_time_s"], d["side"],
                                                d["fallback"], d["exit_deg"]))
        elif "radius_m" in d:
            steps.append(ph_planner.GroupStep(d["cylinder"], start, end, end, 1, d["radius_m"], d["n_groups"],
                                              d["n_blockers"], d["robot_time_s"], d.get("side", ""),
                                              d.get("fallback", False)))
        else:
            steps.append(imm4m.Step(d["cylinder"], start, end, tuple(d.get("goal", end)), d.get("path_sweeps", 1)))
    return steps


def strokes(text: str) -> list[tuple]:
    """A stored plan's strokes (cylinder, start, end), for comparing runs."""
    return [(s.cylinder, s.start_xy, s.end_xy) for s in steps_from_json(text)]


def result_row(env, method: str, planner: str, budget: int, result: imm4m.Result, executions: dict,
               search: bool) -> dict:
    """Run what a planner chose (its plan, or the longest valid chain) and grasp + pull, env put back; one row.
    `executions` holds runs already made from this start by plan: the same plan is run once (deterministic).
    `search`: the planner's `found` means "retrievable", so the execution should agree with it."""
    steps = result.plan if result.found else result.deepest
    key = plan_json(steps)
    if key not in executions:
        records: list[dict] = []
        started = time.perf_counter()
        with retrieval_check.simulation_copy(env):
            executed = imm4m.execute_plan(env, steps, records)
        executions[key] = (executed, records, round(time.perf_counter() - started, 2))
    executed, records, execution_s = executions[key]
    ran = steps[:len(records)]
    moved = [len(r["moved_blockers"]) for r in records]
    return {"method": method, "planner": planner, "max_sweeps": budget, "found": result.found,
            "stop_reason": result.stop_reason, "plan_sweeps": len(steps), "plan": key,
            "group_sizes": " ".join(str(len(s.cylinder.split())) for s in ran),
            "groups_per_sweep": " ".join(str(getattr(s, "n_groups", "")) for s in ran).strip(),
            "fallback_sweeps": sum(getattr(s, "fallback", False) for s in ran),
            "blockers_moved": " ".join(map(str, moved)),
            "multi_blocker_sweeps": sum(m >= MULTI_BLOCKER_SWEEP for m in moved),
            "sweep_simulations": result.sweep_simulations, "retrieval_checks": result.retrieval_checks,
            "simulations": result.simulations, "refused": result.refused, "relaxed_accepted": result.relaxed_accepted,
            "cbs_calls": result.cbs_calls, "cbs_failures": result.cbs_failures,
            "simulated_topples": result.invalid.get("toppled", 0), "invalid": json.dumps(dict(result.invalid)),
            "dropped": json.dumps(dict(result.dropped)), "planning_s": round(result.planning_s, 2), **executed,
            "execution_s": execution_s, "execution_matches_plan": (executed["retrieved"] == result.found) if search
            else None}


PlanFamily = Callable[[str, tuple[int, ...]], tuple[dict[int, imm4m.Result], dict]]


def run_families(env, methods: dict[str, tuple[str, int]], plan_family: PlanFamily, reused: dict[str, dict],
                 search_planners: tuple[str, ...]) -> list[dict]:
    """Every method on the current scene. Methods sharing a planner are one family: `plan_family(planner, budgets)`
    gives each budget's Result from one search, plus extra row fields; a plan shared by two budgets runs once. A
    family whose every method is in `reused` (earlier rows of the same method, rule, scene and seed) is taken from
    there instead."""
    families: dict[str, list[tuple[str, int]]] = {}
    for method, (planner, budget) in methods.items():
        families.setdefault(planner, []).append((method, budget))
    rows, executions = [], {}
    for planner, members in families.items():
        if all(method in reused for method, _ in members):
            rows += [reused[method] for method, _ in members]
            continue
        results, extra = plan_family(planner, tuple(budget for _, budget in members))
        rows += [{**result_row(env, method, planner, budget, results[budget], executions,
                               planner in search_planners), **extra, "reused_from": ""} for method, budget in members]
    return rows


def robot_time_s(env, steps: list[imm4m.Step]) -> float:
    """The arm's time on these sweeps (30 Hz trajectory frames), each planned by the sweep skill from the state the
    earlier ones left, run from the env's current state (put back after). Pick + pull is not included."""
    seconds = 0.0
    with retrieval_check.simulation_copy(env):
        for step in steps:
            plan = sweep_skill.sweep_between(env, step.start_xy, step.end_xy)
            if plan.refused is not None:
                break
            seconds += len(plan.trajectory) / CONTROL_HZ
            if sweep_skill.execute(env, plan)["refused"] is not None:
                break
    return round(seconds, 2)


def numbers(cell) -> list[str]:
    """A space-separated list of counts as saved; a CSV read gives one count as a number (0 included)."""
    return [] if cell is None else str(cell).split()


def group_stats(rows: list[dict], method_names: list[str]) -> list[dict]:
    """Per method: executed sweeps, mean group size pushed, sweeps that moved 2+ blockers, fallback sweeps."""
    table = []
    for method in method_names:
        mine = [r for r in rows if r["method"] == method and r["outcome"] not in comparison.NOT_TRIALS]
        sizes = [int(v) for r in mine for v in numbers(r.get("group_sizes"))]
        moved = [int(v) for r in mine for v in numbers(r.get("blockers_moved"))]
        multi = sum(m >= MULTI_BLOCKER_SWEEP for m in moved)
        table.append({"method": method, "trials": len(mine), "executed_sweeps": len(moved),
                      "mean_group_size": round(float(np.mean(sizes)), 2) if sizes else None,
                      "groups_of_2_plus": sum(s >= MULTI_BLOCKER_SWEEP for s in sizes),
                      "sweeps_moving_2_plus_blockers": multi,
                      "share_moving_2_plus": round(multi / len(moved), 3) if moved else None,
                      "fallback_sweeps": sum(int(r.get("fallback_sweeps") or 0) for r in mine)})
    return table


def group_line(g: dict) -> str:
    share = "" if g["share_moving_2_plus"] is None else f" ({g['share_moving_2_plus']:.0%})"
    return (f"| {g['method']} | {g['trials']} | {g['executed_sweeps']} | {g['mean_group_size']} | "
            f"{g['groups_of_2_plus']} | {g['sweeps_moving_2_plus_blockers']}{share} | {g['fallback_sweeps']} |")


def tally(rows: list[dict], key: str) -> dict[str, int]:
    """How many rows have each value of `key`."""
    values = [str(r[key]) for r in rows]
    return {v: values.count(v) for v in sorted(set(values))}


def film(env, row: dict, steps: list[imm4m.Step], label: str, path: Path) -> dict:
    """Replay a stored plan from its scene, already placed in `env` (a `sweep_videos.RecordingShelf`), then grasp +
    pull; top + wrist video to `path`. Returns the video's line for videos.csv."""
    env.clear_recording()
    replayed = imm4m.execute_plan(env, steps)
    if not replayed["retrieved"]:
        env.hold(VIDEO_AFTER_FAILURE_S, f"after the failure ({replayed['outcome']})")
    lines = tuple((s.start_xy, s.end_xy, s.cylinder) for s in steps)
    red = tuple(env.env.cylinder_pose(TARGET)["pos"][:2])
    first = lines[0] if lines else (red, red, None)
    replay = sweep_videos.Replay(outcome=replayed["outcome"], sample={}, refusals=0, max_contact_force_n=0.0,
                                 start_xy=first[0], end_xy=first[1], cylinder=first[2], strokes=lines)
    frames = sweep_videos.compose(env, replay, f"{label}  ->  {replayed['outcome'].upper()}", "top+wrist")
    sweep_videos.write_mp4(path, frames)
    return {"video": path.name, "n_cylinders": row["n_cylinders"], "scene": row["scene"],
            "scene_seed": row["scene_seed"], "method": row["method"], "difficulty": row["difficulty"],
            "sweeps": len(steps), "groups": " ".join(s.cylinder.replace(" ", "+") for s in steps),
            "saved_outcome": row["outcome"], "replayed_outcome": replayed["outcome"],
            "replay_matches": replayed["outcome"] == row["outcome"],
            "seconds": round(len(frames) / sweep_videos.VIDEO_FPS, 1), "size_mb": round(path.stat().st_size / 1e6, 2)}
