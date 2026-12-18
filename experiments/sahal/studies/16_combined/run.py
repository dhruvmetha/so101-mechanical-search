"""Study 16 (stage 3): the combined planner (group-CBS candidates first, then PHIS + fallback's; the first
retrievable plan wins) on study 15's 300 scenes plus 50 new blocked scenes at N = 10, against the earlier rows of
I-M4M, PHIS + fallback and PHIS + fallback without grouping.

    experiments/sahal/.venv/bin/python experiments/sahal/studies/16_combined/run.py [--quick] [--workers 10]
        [--parts trials analyse videos]

trials: study 14's scene draw (wide cylinders, seed [13, N, scene, attempt], random_sweeps.draw_blocked_scene), scenes
0 to SCENES_PER_N - 1 at each N in NS (QUICK_SCENES with --quick). Only the combined planner runs
(common/combined_planner, rule B "first found", relaxed rule, MAX_SIMULATIONS simulations, the 1- and 3-sweep budgets
from one search); its plan runs, then grasp + pull (common/search_trials.run_families). The baselines' rows are
reused from REUSE_SOURCES (same method, rule, scene and seed; a row's scene seed must match the scene drawn here):
study 15's full runs at N = 2 to 8, and this study's rule A tiny test at N = 10 (scenes 0 to 4 only). The full run
also reuses this study's rule B tiny test for the combined planner. Every row, reused or not, gets its robot time:
its executed sweeps replayed from the scene's start (common/search_trials.robot_time_s).
analyse: by N; all N and by difficulty on the scenes every method has; the same held out (scene >= HELD_OUT_FROM);
the combined planner alone on every scene; 95% intervals and mean robot time; group statistics (executed sweeps
that pushed 2+ cylinders) and the combined planner's group-CBS use and CBS failures; cost per scene.
videos: VIDEO_PICKS replayed from the stored plans (into the outputs' videos/ with --quick, else videos/study16/).
See README.md.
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
import numpy as np  # noqa: E402

from common import combined_planner, comparison, cylinder_size, group_cbs, imm4m, ngr, ph_sweep  # noqa: E402
from common import random_sweeps, runner, scenes, search_trials, sweep_videos  # noqa: E402
from common.cylinder_size import CylinderSize  # noqa: E402

# ---- settings ------------------------------------------------------------------------------------------------

OUT_DIR = Path(__file__).resolve().parent / "outputs"
STUDIES_DIR = Path(__file__).resolve().parents[1]
STUDY15_OUT = STUDIES_DIR / "15_ph" / "outputs"
VIDEO_DIR = Path(__file__).resolve().parents[2] / "videos" / "study16"
SCENE_SEED = 13  # study 13's, 14's and 15's scenes
SIZE = CylinderSize(0.0225, 0.05)  # study 11's choice
FRICTION = 0.55
NS = [2, 3, 4, 5, 6, 8, 10]  # cylinders on the board, the red included; 10 is new here (9 grays fit: checked)
SCENES_PER_N = 50  # as study 15's main run
QUICK_SCENES = 5
HELD_OUT_FROM = QUICK_SCENES  # scenes 0 to 4 at each N were study 15's and this study's tiny tests
SCENES_PER_JOB = 1
MAX_SCENE_ATTEMPTS = 100  # as studies 13 to 15
SWEEP_BUDGETS = (1, 3)
MAX_SIMULATIONS = 30  # sweep simulations plus retrieval checks per plan, as studies 14 and 15
RULE = "relaxed"  # Sahal, 2026-12-17 (study 15)
FIRST_FOUND = True  # rule B: the first retrievable plan wins (Sahal, 2026-12-17); rule A's tiny test: quick_rule_a/
WIDTH_MODE = "jaw tips"  # h for PH and for grouping: 1.1 x the closed jaw tips' width + 2r (study 15, option 2)
COMBINED = "combined, first found"
# (name, planner, sweep budget). The baselines are study 15's, under its names, and used the least-robot-time rule
BASELINES = (("I-M4M (relaxed), 1 sweep", "I-M4M", 1), ("I-M4M (relaxed), 3 sweeps", "I-M4M", 3),
             ("PHIS + fallback (relaxed), 1 sweep", "PHIS + fallback", 1),
             ("PHIS + fallback (relaxed), 3 sweeps", "PHIS + fallback", 3),
             ("PHIS + fallback, no grouping (relaxed), 1 sweep", "PHIS + fallback, no grouping", 1),
             ("PHIS + fallback, no grouping (relaxed), 3 sweeps", "PHIS + fallback, no grouping", 3))
COMBINED_METHODS = {f"{COMBINED} (relaxed), 1 sweep": (COMBINED, 1), f"{COMBINED} (relaxed), 3 sweeps": (COMBINED, 3)}
METHODS = {**{name: (planner, budget) for name, planner, budget in BASELINES}, **COMBINED_METHODS}
METHOD_ORDER = list(METHODS)
SEARCH_PLANNERS = ("I-M4M", "PHIS + fallback", "PHIS + fallback, no grouping", COMBINED)  # found = retrievable
REUSE_SOURCES = (STUDY15_OUT / "main" / "trials.csv", STUDY15_OUT / "no_grouping" / "trials.csv",
                 OUT_DIR / "quick_rule_a" / "trials.csv")  # first holder of a method wins
QUICK_REUSE_SOURCE = OUT_DIR / "quick" / "trials.csv"  # the full run also reuses the rule B tiny test
BASE = random_sweeps.Settings(
    study_seed=SCENE_SEED, scene_dir=scenes.SCENES_DIR / "clutter", out_dir=OUT_DIR, scene_prefix="s16", size=SIZE,
    friction=FRICTION, zone_csv=STUDIES_DIR / "11_wide_cylinders" / "outputs" / "reach_grid.csv", zone_grid_m=0.02,
    outcome_rule="v2", description="random: red in the wide graspable zone, N - 1 grays anywhere, not retrievable")
# (video, method, which): "group cbs hard" = a retrieved hard-scene trial whose executed plan used a group-CBS
# sweep, the largest such group first, then the most sweeps; "group 2+" = the same on any scene, a group of 2+ only;
# "failure" = the not-retrieved trial with the most planned sweeps. Ties go to the first in trials.csv order, and a
# scene already filmed in this run is skipped.
VIDEO_PICKS = [("combined3_group_cbs_hard", f"{COMBINED} (relaxed), 3 sweeps", "group cbs hard"),
               ("combined3_group_of_2_plus", f"{COMBINED} (relaxed), 3 sweeps", "group 2+"),
               ("combined3_failure", f"{COMBINED} (relaxed), 3 sweeps", "failure")]

_ENV = None


def _init() -> None:
    """Worker start: the cylinder size and this process's env."""
    global _ENV
    _ENV = random_sweeps.make_env(BASE)


def draw_blocked_scene(env, n_cylinders: int, scene_index: int) -> tuple[scenes.Scene | None, dict]:
    """Study 14's blocked scene for (N, scene), left placed."""
    settings = replace(BASE, n_grays=n_cylinders - 1, scene_prefix=f"n{n_cylinders:02d}")
    return random_sweeps.draw_blocked_scene(settings, env, scene_index, MAX_SCENE_ATTEMPTS)


# ---- trials --------------------------------------------------------------------------------------------------

def executed_steps(row: dict) -> list[imm4m.Step]:
    """The steps of a row's plan that ran (`executed_sweeps`: study 14's rows, reused through study 15 at scenes 0 to
    4, have no per-sweep records)."""
    return search_trials.steps_from_json(row["plan"])[:int(row.get("executed_sweeps") or 0)]


def scene_job(job: tuple[int, list[int], dict]) -> list[dict]:
    """A block of scenes at one N: draw each, record its corridor and blockers, run the combined planner, add the
    reusable baseline rows (`reusable`, {scene: {method: row}}, kept when their scene seed is the one drawn here) and
    give every row its robot time."""
    n_cylinders, scene_indices, reusable = job
    env = _ENV
    rows = []
    for scene_index in scene_indices:
        scene, drawn = draw_blocked_scene(env, n_cylinders, scene_index)
        record = {"n_cylinders": n_cylinders, "scene": scene_index, **drawn}
        if scene is None:
            rows += [{**record, "method": m, "outcome": comparison.NO_BLOCKED_SCENE} for m in COMBINED_METHODS]
            continue
        h = ph_sweep.min_radius_m(env, WIDTH_MODE)  # measured once per env, on a placed scene
        corridor = ngr.retrieval_corridor(env)
        names = ngr.blockers(env, corridor) if corridor is not None else []
        record.update({"n_blockers": len(names), "difficulty": ngr.difficulty(len(names)), "blockers": " ".join(names),
                       "min_radius_mm": round(h * 1000, 1)})
        reused = {m: {**row, **record, "method": m} for m, row in reusable.get(scene_index, {}).items()
                  if row["scene_seed"] == record["scene_seed"]}

        def plan_family(planner: str, budgets: tuple[int, ...]) -> tuple[dict[int, imm4m.Result], dict]:
            return combined_planner.plan_budgets(env, budgets, MAX_SIMULATIONS, h, RULE, first_found=FIRST_FOUND), {}

        here = [reused[m] for m in METHODS if m in reused and m not in COMBINED_METHODS]
        here += search_trials.run_families(env, COMBINED_METHODS, plan_family, reused, SEARCH_PLANNERS)
        timed: dict[str, float] = {}
        for row in here:
            if row["plan"] not in timed:
                timed[row["plan"]] = search_trials.robot_time_s(env, executed_steps(row))
            rows.append({**record, **row, "robot_time_s": timed[row["plan"]]})
    return rows


def reusable_rows(n_cylinders: int, sources: tuple[Path, ...]) -> dict[int, dict[str, dict]]:
    """Earlier rows of METHODS at this N, {scene: {method: row}}, the first source holding a method winning."""
    found: dict[int, dict[str, dict]] = {}
    for path in sources:
        if not path.exists():
            continue
        for row in (runner.typed(r) for r in runner.read_csv(path)):
            if (row["method"] in METHODS and row["n_cylinders"] == n_cylinders
                    and row["outcome"] != comparison.NO_BLOCKED_SCENE):
                found.setdefault(row["scene"], {}).setdefault(
                    row["method"], {**row, "reused_from": str(path.relative_to(STUDIES_DIR))})
    return found


def part_trials(out: Path, quick: bool, workers: int) -> None:
    n_scenes = QUICK_SCENES if quick else SCENES_PER_N
    sources = REUSE_SOURCES if quick else (*REUSE_SOURCES, QUICK_REUSE_SOURCE)
    jobs = []
    for n in sorted(NS, reverse=True):
        earlier = reusable_rows(n, sources)
        for s in range(0, n_scenes, SCENES_PER_JOB):
            block = list(range(s, min(s + SCENES_PER_JOB, n_scenes)))
            jobs.append((n, block, {k: earlier[k] for k in block if k in earlier}))
    started = time.perf_counter()
    rows = [r for block in runner.run_parallel(jobs, scene_job, _init, workers, "scene blocks: ") for r in block]
    rows.sort(key=lambda r: (r["n_cylinders"], r["scene"], METHOD_ORDER.index(r["method"])))
    runner.write_csv(out / "trials.csv", rows)
    analyse(out, rows, round(time.perf_counter() - started, 1), workers)


# ---- tables --------------------------------------------------------------------------------------------------

def with_robot_time(table: list[dict], rows: list[dict], key: str) -> list[dict]:
    """`comparison.tables` rows with each cell's mean robot time (the same trials: NOT_TRIALS left out)."""
    trials = [r for r in rows if r["outcome"] not in comparison.NOT_TRIALS]
    out = []
    for cell in table:
        chosen = [r for r in trials if r["method"] == cell["method"]
                  and (cell[key] == "all" or r[key] == cell[key]) and r.get("robot_time_s") is not None]
        out.append({**cell, "mean_robot_time_s": round(float(np.mean([r["robot_time_s"] for r in chosen])), 1)
                    if chosen else None})
    return out


def markdown(table: list[dict], key: str, label: str) -> str:
    """comparison.markdown's table with 95% intervals, plus the mean robot time."""
    base = comparison.markdown(table, key, label, intervals=True).splitlines()
    lines = [base[0] + " Avg robot time |", base[1] + "---|"]
    lines += [line + f" {'-' if r['mean_robot_time_s'] is None else str(r['mean_robot_time_s']) + ' s'} |"
              for line, r in zip(base[2:], table)]
    return "\n".join(lines)


def tables(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    by_n, by_level = comparison.tables(rows, METHOD_ORDER, ngr.DIFFICULTY_LEVELS)
    return with_robot_time(by_n, rows, "n_cylinders"), with_robot_time(by_level, rows, "difficulty")


def on_every_method(rows: list[dict]) -> list[dict]:
    """The rows of the scenes where every method has a row."""
    have: dict[tuple, set] = {}
    for r in rows:
        have.setdefault((r["n_cylinders"], r["scene"]), set()).add(r["method"])
    full = {k for k, methods_here in have.items() if methods_here >= set(METHODS)}
    return [r for r in rows if (r["n_cylinders"], r["scene"]) in full]


def group_cbs_use(rows: list[dict], method: str) -> dict:
    """For a combined method: successes whose executed plan used a group-CBS sweep, those sweeps and their group
    sizes, and how often step 1's CBS found no solution."""
    mine = [r for r in rows if r["method"] == method and r["outcome"] not in comparison.NOT_TRIALS]
    successes = [r for r in mine if r["retrieved"]]
    cbs_steps = [s for r in mine for s in executed_steps(r) if isinstance(s, group_cbs.CbsGroupStep)]
    calls, failures = sum(int(r["cbs_calls"] or 0) for r in mine), sum(int(r["cbs_failures"] or 0) for r in mine)
    used = sum(any(isinstance(s, group_cbs.CbsGroupStep) for s in executed_steps(r)) for r in successes)
    sizes = [len(s.cylinder.split()) for s in cbs_steps]
    return {"method": method, "trials": len(mine), "successes": len(successes), "successes_using_group_cbs": used,
            "share_using_group_cbs": round(used / len(successes), 3) if successes else None,
            "group_cbs_sweeps_run": len(cbs_steps),
            "mean_group_cbs_group_size": round(sum(sizes) / len(sizes), 2) if sizes else None,
            "group_cbs_groups_of_2_plus": sum(z >= search_trials.MULTI_BLOCKER_SWEEP for z in sizes),
            "cbs_calls": calls, "cbs_failures": failures,
            "cbs_failure_share": round(failures / calls, 3) if calls else None,
            "scenes_with_a_cbs_failure": sum(int(r["cbs_failures"] or 0) > 0 for r in mine)}


def cost(rows: list[dict]) -> dict:
    """Planning plus execution seconds per scene of the rows computed here (not reused), by N: for time estimates.
    A plan shared by two budgets ran once; the family's search is its largest budget's planning time."""
    by_n: dict[str, dict] = {}
    for n in sorted({r["n_cylinders"] for r in rows}):
        computed = [r for r in rows if r["n_cylinders"] == n and not r.get("reused_from")
                    and r["outcome"] != comparison.NO_BLOCKED_SCENE]
        scenes_here = {r["scene"] for r in computed}
        planning = {s: max(float(r.get("planning_s") or 0) for r in computed if r["scene"] == s) for s in scenes_here}
        executions = {(r["scene"], r["plan"]): float(r.get("execution_s") or 0) for r in computed}
        seconds = sum(planning.values()) + sum(executions.values())
        by_n[str(n)] = {"scenes": len(scenes_here),
                        "seconds_per_scene": round(seconds / len(scenes_here), 1) if scenes_here else None}
    return by_n


def analyse(out: Path, rows: list[dict], wall_s: float | None, workers: int | None) -> None:
    common_rows = on_every_method(rows)
    combined_rows = [r for r in rows if r["method"] in COMBINED_METHODS]
    sections = {
        "by_n": tables(rows)[0],
        "common_by_n": tables(common_rows)[0], "common_by_difficulty": tables(common_rows)[1],
        "held_out_by_n": tables([r for r in common_rows if r["scene"] >= HELD_OUT_FROM])[0],
        "held_out_by_difficulty": tables([r for r in common_rows if r["scene"] >= HELD_OUT_FROM])[1],
        "combined_by_difficulty": tables(combined_rows)[1],
        "combined_held_out": tables([r for r in combined_rows if r["scene"] >= HELD_OUT_FROM])[0]}
    for name, table in sections.items():
        runner.write_csv(out / f"table_{name}.csv", table)
    groups = search_trials.group_stats(rows, METHOD_ORDER)
    runner.write_csv(out / "group_stats.csv", groups)
    cbs_use = [group_cbs_use(rows, m) for m in COMBINED_METHODS]
    runner.write_csv(out / "group_cbs_use.csv", cbs_use)
    first = [r for r in rows if r["method"] == next(iter(COMBINED_METHODS))]
    summary = {"run_wall_s": wall_s, "workers": workers, "trials": len(rows),
               "reused_rows": sum(bool(r.get("reused_from")) for r in rows),
               "scenes_with_every_method": len({(r["n_cylinders"], r["scene"]) for r in common_rows}),
               "no_blocked_scene": sum(r["outcome"] == comparison.NO_BLOCKED_SCENE for r in first),
               "blockers": search_trials.tally([r for r in first if r["outcome"] != comparison.NO_BLOCKED_SCENE],
                                               "n_blockers"),
               "execution_mismatches": sum(r.get("execution_matches_plan") is False for r in rows),
               "group_cbs_use": cbs_use, "cost_by_n": cost(rows),
               "outcomes": {m: search_trials.tally([r for r in rows if r["method"] == m], "outcome")
                            for m in METHOD_ORDER},
               "group_stats": groups, "held_out_from": HELD_OUT_FROM, **sections}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    group_lines = ["| Method | Trials | Sweeps run | Avg group size | Sweeps pushing a group of 2+ | Sweeps that moved "
                   "2+ blockers | Fallback sweeps |", "|---|---|---|---|---|---|---|"]
    group_lines += [search_trials.group_line(g) for g in groups]
    cbs_lines = ["| Method | Successes | Used a group-CBS sweep | Group-CBS sweeps run | Avg group size | Groups of 2+ "
                 "| CBS calls | CBS no solution |", "|---|---|---|---|---|---|---|---|"]
    cbs_lines += [f"| {c['method']} | {c['successes']} | {c['successes_using_group_cbs']} "
                  f"({c['share_using_group_cbs'] or 0:.0%}) | {c['group_cbs_sweeps_run']} | "
                  f"{c['mean_group_cbs_group_size']} | {c['group_cbs_groups_of_2_plus']} | {c['cbs_calls']} | "
                  f"{c['cbs_failures']} ({c['cbs_failure_share'] or 0:.0%}) |" for c in cbs_use]
    text = "\n\n".join([
        "By N (each method on the scenes it has; the baselines at N = 10 only on scenes 0 to 4):",
        markdown(sections["by_n"], "n_cylinders", "Cylinder count"),
        "All N and by difficulty, on the scenes every method has:",
        markdown([r for r in sections["common_by_n"] if r["n_cylinders"] == "all"], "n_cylinders", "Cylinder count"),
        markdown(sections["common_by_difficulty"], "difficulty", "Difficulty"),
        f"Held out (scenes {HELD_OUT_FROM} and up), on the scenes every method has:",
        markdown([r for r in sections["held_out_by_n"] if r["n_cylinders"] == "all"], "n_cylinders",
                 "Cylinder count"),
        markdown(sections["held_out_by_difficulty"], "difficulty", "Difficulty"),
        "The combined planner on every scene, by difficulty, and held out:",
        markdown(sections["combined_by_difficulty"], "difficulty", "Difficulty"),
        markdown(sections["combined_held_out"], "n_cylinders", "Cylinder count"),
        "\n".join(group_lines), "\n".join(cbs_lines)])
    (out / "tables.md").write_text(text + "\n")
    print(text)
    print(json.dumps({k: summary[k] for k in ("reused_rows", "scenes_with_every_method", "no_blocked_scene",
                                              "blockers", "execution_mismatches", "cost_by_n", "outcomes")}, indent=1))


def part_analyse(out: Path) -> None:
    previous = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    analyse(out, [runner.typed(r) for r in runner.read_csv(out / "trials.csv")], previous.get("run_wall_s"),
            previous.get("workers"))


# ---- videos --------------------------------------------------------------------------------------------------

def picked(rows: list[dict], method: str, which: str, filmed: set) -> dict | None:
    """The trial a VIDEO_PICKS entry asks for (see there), not on a scene in `filmed`."""
    mine = [r for r in rows if r["method"] == method and r["outcome"] not in comparison.NOT_TRIALS
            and (r["n_cylinders"], r["scene"]) not in filmed]
    if which == "failure":
        return max((r for r in mine if not r["retrieved"]), key=lambda r: r["plan_sweeps"], default=None)

    def largest_cbs_group(r: dict) -> int:
        return max((len(s.cylinder.split()) for s in executed_steps(r) if isinstance(s, group_cbs.CbsGroupStep)),
                   default=0)
    smallest = search_trials.MULTI_BLOCKER_SWEEP if which == "group 2+" else 1
    chosen = [r for r in mine if r["retrieved"] and largest_cbs_group(r) >= smallest
              and (which != "group cbs hard" or r["difficulty"] == "hard")]
    return max(chosen, key=lambda r: (largest_cbs_group(r), r["plan_sweeps"]), default=None)


def part_videos(out: Path, video_dir: Path) -> None:
    rows = [runner.typed(r) for r in runner.read_csv(out / "trials.csv")]
    cylinder_size.use(SIZE)
    env = sweep_videos.RecordingShelf()
    env.measure_all_contacts = True
    report, filmed = [], set()
    try:
        for name, method, which in VIDEO_PICKS:
            row = picked(rows, method, which, filmed)
            if row is None:
                print(f"{name}: no such trial", flush=True)
                continue
            filmed.add((row["n_cylinders"], row["scene"]))
            draw_blocked_scene(env, row["n_cylinders"], row["scene"])
            steps = search_trials.steps_from_json(row["plan"])
            kinds = " ".join("cbs" if isinstance(s, group_cbs.CbsGroupStep) else "ph" for s in steps)
            label = (f"N = {row['n_cylinders']}  scene {row['scene']}  {row['difficulty']}  {method}: "
                     f"{len(steps)} sweep(s) [{kinds or '-'}], groups {row['group_sizes'] or '-'}")
            report.append(search_trials.film(env, row, steps, label, video_dir / f"{name}.mp4"))
            print(report[-1], flush=True)
    finally:
        env.close()
    runner.write_csv(video_dir / "videos.csv", report)
    runner.save_config(video_dir, {"picks": VIDEO_PICKS, "after_failure_s": search_trials.VIDEO_AFTER_FAILURE_S,
                                   "fps": sweep_videos.VIDEO_FPS, "quality": sweep_videos.QUALITY,
                                   "size": SIZE.__dict__, "trials_csv": str(out / "trials.csv")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="QUICK_SCENES per N, into outputs/quick/")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--parts", nargs="+", default=["trials"], choices=["trials", "analyse", "videos"])
    args = parser.parse_args()
    out = OUT_DIR / "quick" if args.quick else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    if "trials" in args.parts:
        part_trials(out, args.quick, args.workers)
    if "analyse" in args.parts:
        part_analyse(out)
    if "videos" in args.parts:
        part_videos(out, out / "videos" if args.quick else VIDEO_DIR)
    if "trials" not in args.parts and (out / "config.json").exists():  # a re-analysis keeps the run's settings
        runner.note_rerun(out)
    elif set(args.parts) - {"videos"}:  # the videos keep their own config.json
        runner.save_config(out, {
            "quick": args.quick, "parts": args.parts, "scene_seed": SCENE_SEED, "size": SIZE.__dict__, "ns": NS,
            "friction": FRICTION, "scenes_per_n": QUICK_SCENES if args.quick else SCENES_PER_N,
            "held_out_from": HELD_OUT_FROM, "max_scene_attempts": MAX_SCENE_ATTEMPTS, "sweep_budgets": SWEEP_BUDGETS,
            "max_simulations": MAX_SIMULATIONS, "rule": RULE, "first_found": FIRST_FOUND, "width_mode": WIDTH_MODE,
            "methods": METHODS, "computed": list(COMBINED_METHODS),
            "reuse_sources": [str(p) for p in (REUSE_SOURCES if args.quick else (*REUSE_SOURCES, QUICK_REUSE_SOURCE))],
            "group_cbs": {"GROUP_ANGLE_TOLERANCE_DEG": group_cbs.GROUP_ANGLE_TOLERANCE_DEG,
                          "GROUP_WIDTH_MODE": group_cbs.GROUP_WIDTH_MODE, "GOAL_GAP_M": group_cbs.GOAL_GAP_M,
                          "overshoot_m": group_cbs.OVERSHOOT_M},
            "ph_sweep": {k: getattr(ph_sweep, k) for k in ("OVERSHOOT_M", "SIDE_TIE_M", "MIN_STROKE_M",
                                                           "JAW_TIP_DEPTH_M")},
            "imm4m": {k: getattr(imm4m, k) for k in ("RED_MOVED_LIMIT_M", "BLOCKER_MOVED_M")},
            "multi_blocker_sweep": search_trials.MULTI_BLOCKER_SWEEP, "corridor_margin_m": ngr.CORRIDOR_MARGIN_M,
            "scene_settings": BASE.config()})


if __name__ == "__main__":
    main()
