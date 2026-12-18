"""Study 14: an I-M4M-style planner (CBS + simulated sweeps, depth-first) on study 13's scenes, with 1 and 3 sweeps,
against study 13's random and heuristic sweeps and the heuristic with a simulation check.

    experiments/sahal/.venv/bin/python experiments/sahal/studies/14_imm4m/run.py [--quick] [--workers 10]
        [--rule strict]
        [--parts trials analyse videos]

trials: wide cylinders (study 11's r 2.25 cm, 5 cm tall), N = 2 to 5 cylinders counting the red (study 13's scenes:
the same seeds, SCENE_SEED, N, scene, attempt, through random_sweeps.draw_blocked_scene) plus N = 6 and 8 (new scenes
drawn the same way), SCENES_PER_N blocked scenes each. From each scene's settled start, common/imm4m.plan with a
budget of SWEEP_BUDGETS sweeps and at most MAX_SIMULATIONS simulations (sweeps plus retrieval checks), then
common/imm4m.execute_plan runs the plan it found (or, if none, the longest chain of valid sweeps it found) and a
grasp + pull. The planner is deterministic, so the run matches its plan; `execution_matches_plan` checks it.
Also from the same start: "heuristic + sim check", study 13's heuristic candidates in rank order (the same list, same
seed) simulated one by one with I-M4M's validity rules, the first valid one run (none valid within MAX_SIMULATIONS
sweep simulations: no sweep), then grasp + pull; and at BASELINE_NS, study 13's random and heuristic themselves
(common/sweep_methods, study 13's seeds). For N = 2 to 5 those two come from study 13's trials.csv, same scenes.
analyse: tables by N and by difficulty.
videos: VIDEO_PICKS replayed from the stored plans (scene redrawn from its seed) into experiments/sahal/videos/study14/.
--quick: QUICK_SCENES per N into outputs/quick/. --rule relaxed (study 15): the checked heuristic and I-M4M with
imm4m's relaxed validity rule (touching or moving the red allowed if nothing toppled and the red is still
retrievable), into <outputs>/relaxed/, without study 13's methods. See README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/sahal, for `common` and `skills`

import common  # noqa: E402,F401

from common import cbs, comparison, cylinder_size, imm4m, ngr, push_from_path  # noqa: E402
from common import random_sweeps, retrieval_check, runner, scenes, sweep_methods, sweep_videos  # noqa: E402
from common.cylinder_size import CylinderSize  # noqa: E402
from so101sim.shelf import TARGET  # noqa: E402

# ---- settings ------------------------------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent / "outputs"
STUDIES_DIR = Path(__file__).resolve().parents[1]
STUDY13_TRIALS = STUDIES_DIR / "13_heuristic_vs_random" / "outputs" / "trials.csv"
SCENE_SEED = 13  # study 13's scenes
SIZE = CylinderSize(0.0225, 0.05)  # study 11's choice
FRICTION = 0.55
NS = [2, 3, 4, 5, 6, 8]  # cylinders on the board, the red included
SCENES_PER_N = 100
SCENES_PER_JOB = 2
MAX_SCENE_ATTEMPTS = 100  # as study 13
QUICK_SCENES = 5
QUICK_SCENES_PER_JOB = 1
SWEEP_BUDGETS = (1, 3)  # most sweeps in a plan
MAX_SIMULATIONS = 30  # sweep simulations plus retrieval checks per plan; about 2 to 3 s each
METHODS = {1: "I-M4M, 1 sweep", 3: "I-M4M, 3 sweeps"}
STUDY13_METHODS = comparison.STUDY13_METHODS
CHECKED_HEURISTIC = "heuristic + sim check"
METHOD_ORDER = [*STUDY13_METHODS.values(), CHECKED_HEURISTIC, *METHODS.values()]
BASELINE_NS = (6, 8)  # study 13's random and heuristic run here; study 13's own trials cover N = 2 to 5
NO_BLOCKED_SCENE = comparison.NO_BLOCKED_SCENE
BASE = random_sweeps.Settings(
    study_seed=SCENE_SEED, scene_dir=scenes.SCENES_DIR / "clutter", out_dir=OUT_DIR, scene_prefix="s14", size=SIZE,
    friction=FRICTION, zone_csv=STUDIES_DIR / "11_wide_cylinders" / "outputs" / "reach_grid.csv", zone_grid_m=0.02,
    outcome_rule="v2", description="random: red in the wide graspable zone, N - 1 grays anywhere, not retrievable")
VIDEO_DIR = Path(__file__).resolve().parents[2] / "videos" / "study14"
# (video, sweep budget, which): "most sweeps" = the retrieved plan with the most sweeps (first such), "failure" = the
# not-retrieved scene with the most sweeps run (first such)
VIDEO_PICKS = [("imm4m3_success_most_sweeps", 3, "most sweeps"), ("imm4m3_failure", 3, "failure")]
VIDEO_AFTER_FAILURE_S = 2.0

_ENV = None


def _init() -> None:
    """Worker start: the cylinder size and this process's env."""
    global _ENV
    _ENV = random_sweeps.make_env(BASE)


def settings_for(n_cylinders: int) -> random_sweeps.Settings:
    return replace(BASE, n_grays=n_cylinders - 1, scene_prefix=f"n{n_cylinders:02d}")


def draw_blocked_scene(env, n_cylinders: int, scene_index: int) -> tuple[scenes.Scene | None, dict]:
    """Study 13's blocked scene for (N, scene), left placed."""
    return random_sweeps.draw_blocked_scene(settings_for(n_cylinders), env, scene_index, MAX_SCENE_ATTEMPTS)


# ---- one scene, two budgets ----------------------------------------------------------------------------------

def plan_json(steps: list[imm4m.Step]) -> str:
    """The plan as JSON, floats at full precision so a replay runs the same strokes."""
    return json.dumps([{"cylinder": s.cylinder, "start": list(s.start_xy), "end": list(s.end_xy),
                        "goal": list(s.goal_xy), "path_sweeps": s.path_sweeps} for s in steps])


def steps_from_json(text: str) -> list[imm4m.Step]:
    return [imm4m.Step(d["cylinder"], tuple(d["start"]), tuple(d["end"]), tuple(d["goal"]), d["path_sweeps"])
            for d in json.loads(text)]


def planner_row(method: str, result: imm4m.Result, env) -> dict:
    """Run what a planner chose (its plan, or I-M4M's longest valid chain if none) and grasp + pull, the env put
    back after; one trials.csv row."""
    steps = result.plan if result.found else result.deepest
    started = time.perf_counter()
    with retrieval_check.simulation_copy(env):
        executed = imm4m.execute_plan(env, steps)
    return {"method": method, "found": result.found, "stop_reason": result.stop_reason, "plan_sweeps": len(steps),
            "plan": plan_json(steps), "sweep_simulations": result.sweep_simulations,
            "retrieval_checks": result.retrieval_checks, "simulations": result.simulations, "refused": result.refused,
            "cbs_calls": result.cbs_calls, "cbs_failures": result.cbs_failures, "no_candidates": result.no_candidates,
            "simulated_topples": result.invalid.get("toppled", 0), "invalid": json.dumps(dict(result.invalid)),
            "dropped": json.dumps(dict(result.dropped)), "planning_s": round(result.planning_s, 2),
            "relaxed_accepted": result.relaxed_accepted, **executed,
            "execution_s": round(time.perf_counter() - started, 2)}


def run_budget(env, max_sweeps: int, rule: str) -> dict:
    """I-M4M with this sweep budget and validity rule from the current state."""
    result = imm4m.plan(env, max_sweeps=max_sweeps, max_simulations=MAX_SIMULATIONS, start_blocked=True, rule=rule)
    row = planner_row(METHODS[max_sweeps], result, env)
    return {**row, "max_sweeps": max_sweeps, "execution_matches_plan": row["retrieved"] == result.found}


def run_checked_heuristic(env, n_cylinders: int, scene_index: int, corridor: ngr.Corridor, names: list[str],
                          rule: str) -> dict:
    """Study 13's heuristic candidates (its seed, so the same list), simulated in rank order; the first valid runs."""
    result, n_candidates = sweep_methods.checked_heuristic(env, SCENE_SEED, n_cylinders, scene_index, corridor, names,
                                                           MAX_SIMULATIONS, rule)
    return {**planner_row(CHECKED_HEURISTIC, result, env), "candidates": n_candidates}


def run_baseline(env, method: str, n_cylinders: int, scene_index: int, corridor: ngr.Corridor,
                 names: list[str]) -> dict:
    """Study 13's random or heuristic itself, with study 13's seed for this scene."""
    rng = sweep_methods.method_rng(SCENE_SEED, n_cylinders, scene_index, method)
    started = time.perf_counter()
    with retrieval_check.simulation_copy(env):
        row = sweep_methods.run_method(env, method, corridor, names, rng)
    row.pop("_plan", None)
    ran = row["outcome"] != sweep_methods.NO_EXECUTABLE_SWEEP
    return {**row, "method": STUDY13_METHODS[method], "executed_sweeps": int(ran),
            "execution_s": round(time.perf_counter() - started, 2)}


def scene_job(job: tuple[str, int, list[int]]) -> list[dict]:
    """A block of scenes at one N: draw each, find its corridor and blockers, then plan and run each budget with the
    job's validity rule (study 13's own methods only under "strict": the rule doesn't touch them)."""
    rule, n_cylinders, scene_indices = job
    baselines = rule == "strict" and n_cylinders in BASELINE_NS
    env = _ENV
    rows = []
    for scene_index in scene_indices:
        scene, drawn = draw_blocked_scene(env, n_cylinders, scene_index)
        record = {"n_cylinders": n_cylinders, "scene": scene_index, **drawn}
        if scene is None:
            rows += [{**record, "method": m, "outcome": NO_BLOCKED_SCENE} for m in METHOD_ORDER
                     if baselines or m not in STUDY13_METHODS.values()]
            continue
        corridor = ngr.retrieval_corridor(env)
        names = ngr.blockers(env, corridor) if corridor is not None else []
        record.update({"n_blockers": len(names), "difficulty": ngr.difficulty(len(names)), "blockers": " ".join(names)})
        if baselines:
            rows += [{**record, **run_baseline(env, m, n_cylinders, scene_index, corridor, names)}
                     for m in STUDY13_METHODS]
        rows.append({**record, **run_checked_heuristic(env, n_cylinders, scene_index, corridor, names, rule)})
        rows += [{**record, **run_budget(env, budget, rule)} for budget in SWEEP_BUDGETS]
    return rows


def part_trials(out: Path, rule: str, quick: bool, workers: int) -> None:
    n_scenes, per_job = (QUICK_SCENES, QUICK_SCENES_PER_JOB) if quick else (SCENES_PER_N, SCENES_PER_JOB)
    jobs = [(rule, n, list(range(s, min(s + per_job, n_scenes)))) for n in sorted(NS, reverse=True)
            for s in range(0, n_scenes, per_job)]
    started = time.perf_counter()
    rows = [r for block in runner.run_parallel(jobs, scene_job, _init, workers, "scene blocks: ") for r in block]
    rows.sort(key=lambda r: (r["n_cylinders"], r["scene"], METHOD_ORDER.index(r["method"])))
    runner.write_csv(out / "trials.csv", rows)
    analyse(out, rows, round(time.perf_counter() - started, 1), workers)


# ---- tables --------------------------------------------------------------------------------------------------

def study13_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Study 13's random and heuristic trials on this run's scenes at N = 2 to 5 (same N, scene and seed), in this
    study's columns; and how many of those scenes had a different seed there (should be 0)."""
    seeds = {k: v for k, v in comparison.scene_seeds(rows).items() if k[0] not in BASELINE_NS}
    return comparison.earlier_trials(STUDY13_TRIALS, seeds, rename=STUDY13_METHODS)


def tables(rows: list[dict], baseline: list[dict]) -> tuple[list[dict], list[dict]]:
    """By N and method (all N together last), and by difficulty and method; trials leave out NOT_TRIALS."""
    return comparison.tables(baseline + rows, METHOD_ORDER, ngr.DIFFICULTY_LEVELS)


def analyse(out: Path, rows: list[dict], wall_s: float | None, workers: int | None) -> None:
    baseline, mismatched = study13_rows(rows)
    by_n, by_level = tables(rows, baseline)
    runner.write_csv(out / "table_by_n.csv", by_n)
    runner.write_csv(out / "table_by_difficulty.csv", by_level)
    every = baseline + rows
    per_method = {m: {"outcomes": {o: sum(r["outcome"] == o for r in every if r["method"] == m)
                                   for o in sorted({r["outcome"] for r in every})}} for m in METHOD_ORDER}
    for m in [CHECKED_HEURISTIC, *METHODS.values()]:
        mine = [r for r in rows if r["method"] == m and r["outcome"] != NO_BLOCKED_SCENE]
        per_method[m].update({"stop_reasons": {s: sum(r["stop_reason"] == s for r in mine)
                                               for s in sorted({r["stop_reason"] for r in mine})},
                              "simulated_topples": sum(r["simulated_topples"] for r in mine),
                              "cbs_failures": sum(r["cbs_failures"] for r in mine)})
    for m in METHODS.values():
        per_method[m]["execution_mismatches"] = sum(not r["execution_matches_plan"] for r in rows
                                                    if r["method"] == m and r["outcome"] != NO_BLOCKED_SCENE)
    summary = {"run_wall_s": wall_s, "workers": workers, "trials": len(rows),
               "no_blocked_scene": sum(r["outcome"] == NO_BLOCKED_SCENE for r in rows if r["method"] == METHODS[1]),
               "study13_seed_mismatches": mismatched, "per_method": per_method, "by_n": by_n, "by_difficulty": by_level}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    text = (comparison.markdown(by_n, "n_cylinders", "Cylinder count") + "\n\n"
            + comparison.markdown(by_level, "difficulty", "Difficulty"))
    (out / "tables.md").write_text(text + "\n")
    print(text)
    print(json.dumps({k: summary[k] for k in ("no_blocked_scene", "study13_seed_mismatches", "per_method")}, indent=1))


def part_analyse(out: Path) -> None:
    previous = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    analyse(out, [runner.typed(r) for r in runner.read_csv(out / "trials.csv")], previous.get("run_wall_s"),
            previous.get("workers"))


# ---- videos --------------------------------------------------------------------------------------------------

def picked(rows: list[dict], max_sweeps: int, which: str) -> dict | None:
    chosen = [r for r in rows if r["method"] == METHODS[max_sweeps] and r["outcome"] != NO_BLOCKED_SCENE]
    if which == "most sweeps":
        successes = [r for r in chosen if r["retrieved"]]
        return max(successes, key=lambda r: r["plan_sweeps"], default=None)
    return max((r for r in chosen if not r["retrieved"]), key=lambda r: r["plan_sweeps"], default=None)


def part_videos(out: Path) -> None:
    rows = [runner.typed(r) for r in runner.read_csv(out / "trials.csv")]
    cylinder_size.use(SIZE)
    env = sweep_videos.RecordingShelf()
    env.measure_all_contacts = True
    report = []
    try:
        for name, max_sweeps, which in VIDEO_PICKS:
            row = picked(rows, max_sweeps, which)
            if row is None:
                print(f"{name}: no such trial", flush=True)
                continue
            draw_blocked_scene(env, row["n_cylinders"], row["scene"])
            steps = steps_from_json(row["plan"])
            env.clear_recording()
            replayed = imm4m.execute_plan(env, steps)
            if not replayed["retrieved"]:
                env.hold(VIDEO_AFTER_FAILURE_S, f"after the failure ({replayed['outcome']})")
            strokes = tuple((s.start_xy, s.end_xy, s.cylinder) for s in steps)
            red = tuple(env.env.cylinder_pose(TARGET)["pos"][:2])
            first = strokes[0] if strokes else (red, red, None)
            replay = sweep_videos.Replay(outcome=replayed["outcome"], sample={}, refusals=0, max_contact_force_n=0.0,
                                         start_xy=first[0], end_xy=first[1], cylinder=first[2], strokes=strokes)
            label = (f"N = {row['n_cylinders']}  scene {row['scene']}  {row['difficulty']}  {row['method']}: "
                     f"{len(steps)} sweep(s), {row['simulations']} sims  ->  {row['outcome'].upper()}")
            frames = sweep_videos.compose(env, replay, label, "top+wrist")
            path = VIDEO_DIR / f"{name}.mp4"
            sweep_videos.write_mp4(path, frames)
            report.append({"video": path.name, "n_cylinders": row["n_cylinders"], "scene": row["scene"],
                           "scene_seed": row["scene_seed"], "method": row["method"], "difficulty": row["difficulty"],
                           "sweeps": len(steps), "cylinders": " ".join(s.cylinder for s in steps),
                           "saved_outcome": row["outcome"], "replayed_outcome": replayed["outcome"],
                           "replay_matches": replayed["outcome"] == row["outcome"],
                           "seconds": round(len(frames) / sweep_videos.VIDEO_FPS, 1),
                           "size_mb": round(path.stat().st_size / 1e6, 2)})
            print(report[-1], flush=True)
    finally:
        env.close()
    runner.write_csv(VIDEO_DIR / "videos.csv", report)
    runner.save_config(VIDEO_DIR, {"picks": VIDEO_PICKS, "after_failure_s": VIDEO_AFTER_FAILURE_S,
                                   "fps": sweep_videos.VIDEO_FPS, "quality": sweep_videos.QUALITY,
                                   "size": SIZE.__dict__, "trials_csv": str(out / "trials.csv")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="QUICK_SCENES per N, into outputs/quick/")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--rule", default="strict", choices=imm4m.RULES,
                        help="validity rule for the simulated sweeps; relaxed writes to <outputs>/relaxed/")
    parser.add_argument("--parts", nargs="+", default=["trials"], choices=["trials", "analyse", "videos"])
    args = parser.parse_args()
    out = OUT_DIR / "quick" if args.quick else OUT_DIR
    out = out / "relaxed" if args.rule == "relaxed" else out
    out.mkdir(parents=True, exist_ok=True)
    if "trials" in args.parts:
        part_trials(out, args.rule, args.quick, args.workers)
    if "analyse" in args.parts:
        part_analyse(out)
    if "videos" in args.parts:
        part_videos(out)
    if set(args.parts) - {"videos"}:  # the videos keep their own config.json in VIDEO_DIR
        runner.save_config(out, {
            "rule": args.rule, "quick": args.quick, "parts": args.parts, "scene_seed": SCENE_SEED,
            "size": SIZE.__dict__, "ns": NS,
            "scenes_per_n": QUICK_SCENES if args.quick else SCENES_PER_N, "max_scene_attempts": MAX_SCENE_ATTEMPTS,
            "sweep_budgets": SWEEP_BUDGETS, "max_simulations": MAX_SIMULATIONS, "baseline_ns": BASELINE_NS,
            "max_sweep_attempts": sweep_methods.MAX_SWEEP_ATTEMPTS,
            "imm4m": {k: getattr(imm4m, k) for k in ("RED_MOVED_LIMIT_M", "REPLANS_PER_STATE", "CANDIDATE_KEY_MM")},
            "cbs": {k: getattr(cbs, k) for k in ("GRID_M", "WALL_GAP_M", "RED_GAP_M", "FAILED_GOAL_RADIUS_M",
                                                  "FAILED_GOAL_PENALTY_STEPS", "HORIZON_EXTRA_STEPS", "MAX_CT_NODES",
                                                  "MAX_LOW_LEVEL_EXPANSIONS")},
            "push_from_path": {k: getattr(push_from_path, k) for k in ("OVERSHOOT_M", "SHORTCUT_STEP_M")},
            "corridor_margin_m": ngr.CORRIDOR_MARGIN_M, "random_sweeps": BASE.config(),
            "study13_trials": str(STUDY13_TRIALS)})


if __name__ == "__main__":
    main()
