"""Study 15: persistent homology on the shelf (PHIA and PHIS, after Vieira et al., ICRA 2022), alone, no CBS, on
study 14's scenes, with 1 and 3 sweeps, against study 14's rows.

    experiments/sahal/.venv/bin/python experiments/sahal/studies/15_ph/run.py [--variant jaw_tips] [--quick]
        [--workers 10] [--parts trials analyse videos]

--variant (VARIANTS): paper_h, h from the whole closed gripper's width (option 1; run only as the tiny test);
jaw_tips, h from the closed jaw tips' width (option 2, the main run); fallback, jaw_tips plus fallback candidates
(option 3, methods labelled "+ fallback"); jaw_tips_relaxed and fallback_relaxed, their checked methods with
imm4m's relaxed validity rule (labelled "(relaxed)"; tables also show study 14's checked methods under the same
rule, from studies/14_imm4m/run.py --rule relaxed); main, the relaxed rule only, MAIN_METHODS on MAIN_SCENES_PER_N
scenes per N: checked heuristic, I-M4M, PHIA blind and PHIS + fallback, each family's 1- and 3-sweep budgets from
one shared search, rows of the same method, rule, scene and seed reused from REUSE_SOURCES (--no-reuse computes
them all, and analyse reports how the computed rows match those sources). Outputs in outputs/<variant>/
(outputs/quick/<variant>/ with --quick).

trials: study 14's scenes (wide cylinders, N = 2, 3, 4, 5, 6, 8, SCENES_PER_N blocked scenes each, seed [13, N, scene,
attempt] through random_sweeps.draw_blocked_scene). From each scene's settled start, each method of the variant plans
(common/ph_planner: PHIA blind, PHIA sim-checked, PHIS; SWEEP_BUDGETS sweeps; MAX_SIMULATIONS simulations for the
checked ones), then common/imm4m.execute_plan runs the plan (or the longest valid chain if none) and grasp + pull,
recording which blockers each sweep moved. The persistent homology of the start's blockers is recorded per scene.
analyse: tables by N and by difficulty with study 14's rows on the same scenes (its trials.csv, and study 13's for
random and heuristic at N = 2 to 5), group sizes and multi-blocker sweeps.
analyse for fallback also shows the jaw_tips rows on the same scenes, if they exist.
videos: VIDEO_PICKS replayed from the stored plans (into the outputs' videos/ with --quick, else
videos/study15/<variant>/). --quick: QUICK_SCENES per N. See README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/sahal, for `common` and `skills`

import common  # noqa: E402,F401

from common import comparison, cylinder_size, imm4m, ngr, ph_groups, ph_planner, ph_sweep  # noqa: E402
from common import random_sweeps, runner, scenes, search_trials, sweep_methods  # noqa: E402
from common import sweep_videos  # noqa: E402
from common.search_trials import MULTI_BLOCKER_SWEEP, VIDEO_AFTER_FAILURE_S, group_line, group_stats  # noqa: E402
from common.search_trials import numbers  # noqa: E402
from common.search_trials import steps_from_json, strokes, tally  # noqa: E402
from common.cylinder_size import CylinderSize  # noqa: E402

# ---- settings ------------------------------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent / "outputs"
STUDIES_DIR = Path(__file__).resolve().parents[1]
STUDY13_TRIALS = STUDIES_DIR / "13_heuristic_vs_random" / "outputs" / "trials.csv"
STUDY14_TRIALS = STUDIES_DIR / "14_imm4m" / "outputs" / "trials.csv"
SCENE_SEED = 13  # study 13's and 14's scenes
SIZE = CylinderSize(0.0225, 0.05)  # study 11's choice
FRICTION = 0.55
NS = [2, 3, 4, 5, 6, 8]  # cylinders on the board, the red included
SCENES_PER_N = 100
SCENES_PER_JOB = 2
MAX_SCENE_ATTEMPTS = 100  # as studies 13 and 14
QUICK_SCENES = 5
QUICK_SCENES_PER_JOB = 1
SWEEP_BUDGETS = (1, 3)  # most sweeps in a plan
MAX_SIMULATIONS = 30  # sweep simulations plus retrieval checks per plan, as study 14
PLANNERS = ("PHIA blind", "PHIA + sim check", "PHIS")


CHECKED_PLANNERS = PLANNERS[1:]  # the ones a validity rule applies to


@dataclass(frozen=True)
class Variant:
    width_mode: str  # ph_sweep.WIDTH_MODES: which gripper width sets h
    fallback: bool  # ph_planner's fallback candidates after the paper's
    rule: str  # imm4m.RULES: validity rule for simulated sweeps
    label: str  # added to the planner's name in the tables
    planners: tuple[str, ...] = PLANNERS
    compared: tuple[str, ...] = ()  # its tables also show these variants' rows on the same scenes
    scenes_per_n: int = SCENES_PER_N
    methods_table: tuple[tuple[str, str, int], ...] = ()  # (name, planner, budget): replaces planners x budgets
    grouping: bool = True  # False: every blocker its own group, h = 0 (ph_planner.candidates)


RELAXED_LABEL = " (relaxed)"
# "main": the relaxed rule for every simulated method, the 1- and 3-sweep searches of a planner run together (the
# shared first level done once), PHIA blind without fallbacks, MAIN_SCENES_PER_N scenes per N (Sahal, 2026-12-17)
MAIN_SCENES_PER_N = 50
MAIN_METHODS = (("heuristic + sim check (relaxed)", "heuristic + sim check", 1),
                ("I-M4M (relaxed), 1 sweep", "I-M4M", 1), ("I-M4M (relaxed), 3 sweeps", "I-M4M", 3),
                ("PHIA blind, 1 sweep", "PHIA blind", 1),
                ("PHIS + fallback (relaxed), 1 sweep", "PHIS + fallback", 1),
                ("PHIS + fallback (relaxed), 3 sweeps", "PHIS + fallback", 3))
# "no_grouping": the ablation of PHIS + fallback (relaxed) with grouping switched off, on main's scenes (Sahal,
# 2026-12-17): does the gain come from the PH groups or from the fallbacks and the simulation check?
ABLATION_PLANNER = "PHIS + fallback, no grouping"
ABLATION_METHODS = ((f"{ABLATION_PLANNER} (relaxed), 1 sweep", ABLATION_PLANNER, 1),
                    (f"{ABLATION_PLANNER} (relaxed), 3 sweeps", ABLATION_PLANNER, 3))
VARIANTS = {
    "paper_h": Variant("gripper", False, "strict", ""),
    "jaw_tips": Variant("jaw tips", False, "strict", ""),
    "fallback": Variant("jaw tips", True, "strict", " + fallback", compared=("jaw_tips",)),
    "jaw_tips_relaxed": Variant("jaw tips", False, "relaxed", RELAXED_LABEL, CHECKED_PLANNERS, ("jaw_tips",)),
    "fallback_relaxed": Variant("jaw tips", True, "relaxed", " + fallback" + RELAXED_LABEL, CHECKED_PLANNERS,
                                ("jaw_tips", "fallback", "jaw_tips_relaxed")),
    "main": Variant("jaw tips", True, "relaxed", "", (), scenes_per_n=MAIN_SCENES_PER_N, methods_table=MAIN_METHODS),
    "no_grouping": Variant("jaw tips", True, "relaxed", "", (), ("main",), MAIN_SCENES_PER_N, ABLATION_METHODS,
                           grouping=False),
}
DEFAULT_VARIANT = "jaw_tips"
STUDY14_CHECKED = ("heuristic + sim check", "I-M4M, 1 sweep", "I-M4M, 3 sweeps")  # rows study 14 can rerun relaxed


def methods(variant: str) -> dict[str, tuple[str, int]]:
    """Method name -> (planner, sweep budget) for a variant."""
    chosen = VARIANTS[variant]
    if chosen.methods_table:
        return {name: (planner, budget) for name, planner, budget in chosen.methods_table}
    return {f"{planner}{chosen.label}, {budget} sweep{'s' if budget > 1 else ''}": (planner, budget)
            for planner in chosen.planners for budget in SWEEP_BUDGETS}


def relaxed_name(method: str) -> str:
    """Study 14's method name under the relaxed rule: "I-M4M (relaxed), 1 sweep", "heuristic + sim check (relaxed)"."""
    head, comma, tail = method.partition(",")
    return f"{head}{RELAXED_LABEL}{comma}{tail}"


STUDY14_METHODS = [*comparison.STUDY13_METHODS.values(), *STUDY14_CHECKED]
METHOD_ORDER = list(dict.fromkeys([*STUDY14_METHODS, *map(relaxed_name, STUDY14_CHECKED),
                                   *(m for v in VARIANTS for m in methods(v))]))
QUICK_DIR = OUT_DIR / "quick"
STUDY14_QUICK_RELAXED = STUDY14_TRIALS.parent / "quick" / "relaxed" / "trials.csv"
# "main" reuses earlier rows of exactly the same method, rule, scene and seed: method -> (trials.csv, name there)
REUSE_SOURCES = {
    "heuristic + sim check (relaxed)": (STUDY14_QUICK_RELAXED, "heuristic + sim check"),
    "I-M4M (relaxed), 1 sweep": (STUDY14_QUICK_RELAXED, "I-M4M, 1 sweep"),
    "I-M4M (relaxed), 3 sweeps": (STUDY14_QUICK_RELAXED, "I-M4M, 3 sweeps"),
    "PHIA blind, 1 sweep": (QUICK_DIR / "jaw_tips" / "trials.csv", "PHIA blind, 1 sweep"),
    "PHIS + fallback (relaxed), 1 sweep": (QUICK_DIR / "fallback_relaxed" / "trials.csv",
                                           "PHIS + fallback (relaxed), 1 sweep"),
    "PHIS + fallback (relaxed), 3 sweeps": (QUICK_DIR / "fallback_relaxed" / "trials.csv",
                                            "PHIS + fallback (relaxed), 3 sweeps"),
}
MATCH_FIELDS = ("outcome", "retrieved", "found", "stop_reason", "plan_sweeps", "sweep_simulations",
                "retrieval_checks", "simulations")  # with the strokes: what must agree with an earlier run's row
# planners whose `found` means "retrievable" (so execution should match it), not "executed"
SEARCH_PLANNERS = ("PHIA + sim check", "PHIS", "I-M4M", "PHIS + fallback", ABLATION_PLANNER)
BASE = random_sweeps.Settings(
    study_seed=SCENE_SEED, scene_dir=scenes.SCENES_DIR / "clutter", out_dir=OUT_DIR, scene_prefix="s15", size=SIZE,
    friction=FRICTION, zone_csv=STUDIES_DIR / "11_wide_cylinders" / "outputs" / "reach_grid.csv", zone_grid_m=0.02,
    outcome_rule="v2", description="random: red in the wide graspable zone, N - 1 grays anywhere, not retrievable")
VIDEO_DIR = Path(__file__).resolve().parents[2] / "videos" / "study15"
# (video, planner, sweep budget, which): "largest group" = the retrieved trial whose plan pushed the largest group;
# "failure" = the not-retrieved trial with the most planned sweeps; "hard success" = the retrieved hard-scene trial
# with the most planned sweeps; "beats I-M4M" = the same among trials retrieved where VIDEO_BEATEN's trial on that
# scene was not. Ties go to the first in trials.csv order, and a scene already filmed in this run is skipped. File
# names get the variant; picks whose method the variant lacks are skipped.
VIDEO_PICKS = [("phis3_success_largest_group", "PHIS", 3, "largest group"),
               ("phia_blind3_failure", "PHIA blind", 3, "failure"),
               ("phis_fallback3_hard_success", "PHIS + fallback", 3, "hard success"),
               ("phis_fallback3_beats_imm4m", "PHIS + fallback", 3, "beats I-M4M"),
               ("phis_fallback3_failure", "PHIS + fallback", 3, "failure")]
VIDEO_BEATEN = ("I-M4M", 3)  # (planner, sweep budget) a "beats I-M4M" pick must have failed on the same scene

_ENV = None


def _init() -> None:
    """Worker start: the cylinder size and this process's env."""
    global _ENV
    _ENV = random_sweeps.make_env(BASE)


def draw_blocked_scene(env, n_cylinders: int, scene_index: int) -> tuple[scenes.Scene | None, dict]:
    """Study 14's blocked scene for (N, scene), left placed."""
    settings = replace(BASE, n_grays=n_cylinders - 1, scene_prefix=f"n{n_cylinders:02d}")
    return random_sweeps.draw_blocked_scene(settings, env, scene_index, MAX_SCENE_ATTEMPTS)


# ---- one scene, every method ---------------------------------------------------------------------------------

def run_method(env, variant: str, method: str, min_radius_m: float) -> dict:
    """Plan with one method from the current state, run what it chose and grasp + pull (env put back); a row."""
    planner, budget = methods(variant)[method]
    fallback, rule = VARIANTS[variant].fallback, VARIANTS[variant].rule
    if planner == "PHIA blind":
        result = ph_planner.phia_blind(env, budget, min_radius_m, fallback)
    elif planner == "PHIA + sim check":
        result = ph_planner.phia_checked(env, budget, MAX_SIMULATIONS, min_radius_m, fallback, rule)
    else:
        result = ph_planner.phis(env, budget, MAX_SIMULATIONS, min_radius_m, fallback, rule)
    return search_trials.result_row(env, method, planner, budget, result, {}, planner in SEARCH_PLANNERS)


def run_table(env, variant: str, n_cylinders: int, scene_index: int, corridor, names: list[str],
              min_radius_m: float, reused: dict[str, dict]) -> list[dict]:
    """A methods_table variant's methods on one scene: each planner's budgets in one search (imm4m.plan_budgets,
    ph_planner.phis_budgets), a plan shared by two budgets run once; a planner whose every method is in `reused`
    (earlier rows of the same method, rule, scene and seed) is taken from there instead."""
    rule, grouping = VARIANTS[variant].rule, VARIANTS[variant].grouping

    def plan_family(planner: str, budgets: tuple[int, ...]) -> tuple[dict[int, imm4m.Result], dict]:
        if planner == "heuristic + sim check":
            result, n_candidates = sweep_methods.checked_heuristic(env, SCENE_SEED, n_cylinders, scene_index, corridor,
                                                                   names, MAX_SIMULATIONS, rule)
            return {1: result}, {"candidates": n_candidates}
        if planner == "I-M4M":
            return imm4m.plan_budgets(env, budgets, MAX_SIMULATIONS, start_blocked=True, rule=rule), {}
        if planner == "PHIA blind":
            return {budget: ph_planner.phia_blind(env, budget, min_radius_m) for budget in budgets}, {}
        return ph_planner.phis_budgets(env, budgets, MAX_SIMULATIONS, min_radius_m, True, rule, grouping), {}

    return search_trials.run_families(env, methods(variant), plan_family, reused, SEARCH_PLANNERS)


def scene_job(job: tuple[str, int, list[int], dict]) -> list[dict]:
    """A block of scenes at one N for one variant: draw each, record its corridor, blockers and persistent homology,
    run every method. The job's last part: earlier rows to reuse, {scene: {method: row}} (methods_table variants),
    each kept only if its scene seed is the one drawn here."""
    variant, n_cylinders, scene_indices, reusable = job
    width_mode, names_of_methods = VARIANTS[variant].width_mode, methods(variant)
    env = _ENV
    rows = []
    for scene_index in scene_indices:
        scene, drawn = draw_blocked_scene(env, n_cylinders, scene_index)
        record = {"n_cylinders": n_cylinders, "scene": scene_index, **drawn}
        if scene is None:
            rows += [{**record, "method": m, "outcome": comparison.NO_BLOCKED_SCENE} for m in names_of_methods]
            continue
        min_radius_m = ph_sweep.min_radius_m(env, width_mode)  # measured once per env, on a placed scene
        corridor = ngr.retrieval_corridor(env)
        names = ngr.blockers(env, corridor) if corridor is not None else []
        record.update({"n_blockers": len(names), "difficulty": ngr.difficulty(len(names)), "blockers": " ".join(names),
                       "width_mode": width_mode,
                       "gripper_width_mm": round(ph_sweep.gripper_width_m(env, width_mode) * 1000, 1),
                       **ph_planner.describe(env, min_radius_m)})
        if VARIANTS[variant].methods_table:
            reused = {m: {**row, **record, "method": m} for m, row in reusable.get(scene_index, {}).items()
                      if row["scene_seed"] == record["scene_seed"]}
            rows += [{**record, **row} for row in run_table(env, variant, n_cylinders, scene_index, corridor, names,
                                                            min_radius_m, reused)]
        else:
            rows += [{**record, **run_method(env, variant, method, min_radius_m)} for method in names_of_methods]
    return rows


def reusable_rows(n_cylinders: int) -> dict[int, dict[str, dict]]:
    """Earlier rows (REUSE_SOURCES) at this N: {scene: {method here: row there, with reused_from}}."""
    found: dict[int, dict[str, dict]] = {}
    for method, (path, there) in REUSE_SOURCES.items():
        if not path.exists():
            continue
        for row in (runner.typed(r) for r in runner.read_csv(path)):
            if (row["method"] == there and row["n_cylinders"] == n_cylinders
                    and row["outcome"] != comparison.NO_BLOCKED_SCENE):
                found.setdefault(row["scene"], {})[method] = {**row, "reused_from": str(path.relative_to(STUDIES_DIR))}
    return found


def part_trials(out: Path, variant: str, quick: bool, workers: int, reuse: bool) -> None:
    n_scenes = QUICK_SCENES if quick else VARIANTS[variant].scenes_per_n
    per_job = QUICK_SCENES_PER_JOB if quick else SCENES_PER_JOB
    jobs = []
    for n in sorted(NS, reverse=True):
        earlier = reusable_rows(n) if reuse and VARIANTS[variant].methods_table else {}
        for s in range(0, n_scenes, per_job):
            block = list(range(s, min(s + per_job, n_scenes)))
            jobs.append((variant, n, block, {k: earlier[k] for k in block if k in earlier}))
    started = time.perf_counter()
    rows = [r for block in runner.run_parallel(jobs, scene_job, _init, workers, "scene blocks: ") for r in block]
    rows.sort(key=lambda r: (r["n_cylinders"], r["scene"], METHOD_ORDER.index(r["method"])))
    runner.write_csv(out / "trials.csv", rows)
    analyse(out, variant, rows, round(time.perf_counter() - started, 1), workers)


# ---- tables --------------------------------------------------------------------------------------------------

def earlier_rows(rows: list[dict], out: Path, variant: str) -> tuple[list[dict], dict]:
    """Study 14's methods on this run's scenes: its own trials (checked heuristic, I-M4M; random and heuristic at
    N = 6 and 8) and study 13's random and heuristic at N = 2 to 5; the variant's `compared` variants from the
    sibling folders; for a relaxed variant, study 14's checked methods under the relaxed rule (its relaxed/ folder
    of the same quick or full run, renamed by relaxed_name). Seed mismatches counted (should be 0)."""
    seeds = comparison.scene_seeds(rows)
    compared, mismatched_variant = [], 0
    for other in VARIANTS[variant].compared:
        found, mismatched = comparison.earlier_trials(out.parent / other / "trials.csv", seeds)
        compared, mismatched_variant = compared + found, mismatched_variant + mismatched
    if VARIANTS[variant].rule == "relaxed" and not VARIANTS[variant].methods_table:  # "main" runs them itself
        relaxed14 = STUDY14_TRIALS.parent / ("quick" if out.parent.name == "quick" else "") / "relaxed" / "trials.csv"
        found, mismatched = comparison.earlier_trials(relaxed14, seeds,
                                                      rename={m: relaxed_name(m) for m in STUDY14_CHECKED})
        compared, mismatched_variant = compared + found, mismatched_variant + mismatched
    rows14, mismatched14 = comparison.earlier_trials(STUDY14_TRIALS, seeds)
    seeds13 = {k: v for k, v in seeds.items() if k[0] not in {r["n_cylinders"] for r in rows14
                                                               if r["method"] in comparison.STUDY13_METHODS.values()}}
    rows13, mismatched13 = comparison.earlier_trials(STUDY13_TRIALS, seeds13, rename=comparison.STUDY13_METHODS)
    return rows13 + rows14 + compared, {"study13_seed_mismatches": mismatched13,
                                        "study14_seed_mismatches": mismatched14,
                                        "compared_variant_seed_mismatches": mismatched_variant,
                                        "compared_variant_trials": len(compared)}


def start_homology(rows: list[dict], first_method: str) -> dict:
    """At the scenes' starts: groups at h and persistent radii, counted over scenes (one method's rows)."""
    first = [r for r in rows if r["method"] == first_method and r["outcome"] != comparison.NO_BLOCKED_SCENE]
    return {"scenes": len(first), "min_radius_mm": sorted({r["min_radius_mm"] for r in first}),
            "gripper_width_mm": sorted({r["gripper_width_mm"] for r in first}),
            "groups_at_h": tally(first, "groups_at_h"), "persistent_radii": tally(first, "persistent_radii"),
            "blockers": tally(first, "n_blockers")}


def earlier_match(rows: list[dict], variant: str) -> dict:
    """For a methods_table variant: each computed row (not reused) against the earlier run's row of the same
    method, rule, scene and seed (REUSE_SOURCES), on MATCH_FIELDS and the strokes. Shows the shared searches give
    what separate runs gave."""
    report = {}
    for method, (path, there) in REUSE_SOURCES.items():
        if not path.exists() or method not in methods(variant):
            continue
        earlier = {(r["n_cylinders"], r["scene"], r["scene_seed"]): r for r in map(runner.typed, runner.read_csv(path))
                   if r["method"] == there}
        compared, mismatches = 0, []
        for r in rows:
            other = earlier.get((r["n_cylinders"], r["scene"], r["scene_seed"]))
            if r["method"] != method or r.get("reused_from") or other is None:
                continue
            compared += 1
            differ = [f for f in MATCH_FIELDS if str(r.get(f)) != str(other.get(f))]
            if strokes(r["plan"]) != strokes(other["plan"]):
                differ.append("strokes")
            if differ:
                mismatches.append({"n_cylinders": r["n_cylinders"], "scene": r["scene"], "fields": differ})
        report[method] = {"compared": compared, "matched": compared - len(mismatches), "mismatches": mismatches}
    return report


def analyse(out: Path, variant: str, rows: list[dict], wall_s: float | None, workers: int | None) -> None:
    names_of_methods = list(methods(variant))
    earlier, mismatches = earlier_rows(rows, out, variant)
    by_n, by_level = comparison.tables(earlier + rows, METHOD_ORDER, ngr.DIFFICULTY_LEVELS)
    runner.write_csv(out / "table_by_n.csv", by_n)
    runner.write_csv(out / "table_by_difficulty.csv", by_level)
    held_out = None
    if VARIANTS[variant].methods_table:  # the scenes the tiny test did not see
        unseen = [r for r in earlier + rows if r["scene"] >= QUICK_SCENES]
        held_out = comparison.tables(unseen, METHOD_ORDER, ngr.DIFFICULTY_LEVELS)
        runner.write_csv(out / "table_held_out_by_n.csv", held_out[0])
        runner.write_csv(out / "table_held_out_by_difficulty.csv", held_out[1])
    groups = group_stats(rows, names_of_methods)
    runner.write_csv(out / "group_stats.csv", groups)
    per_method = {}
    for method in names_of_methods:
        mine = [r for r in rows if r["method"] == method and r["outcome"] != comparison.NO_BLOCKED_SCENE]
        dropped: dict[str, int] = {}
        invalid: dict[str, int] = {}
        for r in mine:
            for source, target in ((r["dropped"], dropped), (r["invalid"], invalid)):
                for k, v in json.loads(source).items():
                    target[k] = target.get(k, 0) + v
        per_method[method] = {"outcomes": tally(mine, "outcome"), "stop_reasons": tally(mine, "stop_reason"),
                              "dropped": dropped, "invalid": invalid,
                              "relaxed_accepted": sum(int(r.get("relaxed_accepted") or 0) for r in mine),
                              "execution_mismatches": sum(r["execution_matches_plan"] is False for r in mine)}
    summary = {"variant": variant, "run_wall_s": wall_s, "workers": workers, "trials": len(rows), **mismatches,
               "no_blocked_scene": sum(r["outcome"] == comparison.NO_BLOCKED_SCENE for r in rows
                                       if r["method"] == names_of_methods[0]),
               "reused_rows": sum(bool(r.get("reused_from")) for r in rows),
               "earlier_match": earlier_match(rows, variant) if VARIANTS[variant].methods_table else None,
               "start_homology": start_homology(rows, names_of_methods[0]), "group_stats": groups,
               "per_method": per_method, "by_n": by_n, "by_difficulty": by_level,
               "held_out_scenes_from": QUICK_SCENES if held_out else None,
               "held_out_by_n": held_out[0] if held_out else None,
               "held_out_by_difficulty": held_out[1] if held_out else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    group_lines = ["| Method | Trials | Sweeps run | Avg group size | Groups of 2+ | Sweeps that moved 2+ blockers "
                   "| Fallback sweeps |", "|---|---|---|---|---|---|---|"]
    group_lines += [group_line(g) for g in groups]
    text = (comparison.markdown(by_n, "n_cylinders", "Cylinder count", intervals=True) + "\n\n"
            + comparison.markdown(by_level, "difficulty", "Difficulty", intervals=True) + "\n\n"
            + "\n".join(group_lines))
    if held_out:
        text += (f"\n\nHeld-out scenes ({QUICK_SCENES} to {VARIANTS[variant].scenes_per_n - 1} per N, not in the tiny "
                 "test):\n\n" + comparison.markdown(held_out[0], "n_cylinders", "Cylinder count", intervals=True)
                 + "\n\n" + comparison.markdown(held_out[1], "difficulty", "Difficulty", intervals=True))
    (out / "tables.md").write_text(text + "\n")
    print(text)
    print(json.dumps({k: summary[k] for k in ("no_blocked_scene", "study13_seed_mismatches",
                                              "study14_seed_mismatches", "compared_variant_seed_mismatches",
                                              "compared_variant_trials", "reused_rows", "earlier_match",
                                              "start_homology", "per_method")}, indent=1))


def part_analyse(out: Path, variant: str) -> None:
    previous = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    analyse(out, variant, [runner.typed(r) for r in runner.read_csv(out / "trials.csv")], previous.get("run_wall_s"),
            previous.get("workers"))


# ---- videos --------------------------------------------------------------------------------------------------

def picked(rows: list[dict], variant: str, method: str, which: str, filmed: set) -> dict | None:
    """The trial a VIDEO_PICKS entry asks for (see there), not on a scene in `filmed`."""
    chosen = [r for r in rows if r["method"] == method and r["outcome"] not in comparison.NOT_TRIALS
              and (r["n_cylinders"], r["scene"]) not in filmed]
    if which == "largest group":
        def largest(r: dict) -> int:
            return max((int(v) for v in numbers(r["group_sizes"])), default=0)
        return max((r for r in chosen if r["retrieved"]), key=largest, default=None)
    if which == "failure":
        return max((r for r in chosen if not r["retrieved"]), key=lambda r: r["plan_sweeps"], default=None)
    if which == "hard success":
        chosen = [r for r in chosen if r["retrieved"] and r["difficulty"] == "hard"]
    else:  # "beats I-M4M"
        beaten = next((m for m, c in methods(variant).items() if c == VIDEO_BEATEN), None)
        lost = {(r["n_cylinders"], r["scene"]) for r in rows if r["method"] == beaten and not r["retrieved"]
                and r["outcome"] not in comparison.NOT_TRIALS}
        chosen = [r for r in chosen if r["retrieved"] and (r["n_cylinders"], r["scene"]) in lost]
    return max(chosen, key=lambda r: r["plan_sweeps"], default=None)


def part_videos(out: Path, variant: str, video_dir: Path) -> None:
    rows = [runner.typed(r) for r in runner.read_csv(out / "trials.csv")]
    cylinder_size.use(SIZE)
    env = sweep_videos.RecordingShelf()
    env.measure_all_contacts = True
    report, filmed = [], set()
    try:
        for base_name, planner, budget, which in VIDEO_PICKS:
            name = f"{variant}_{base_name}"
            method = next((m for m, chosen in methods(variant).items() if chosen == (planner, budget)), None)
            if method is None:
                continue
            row = picked(rows, variant, method, which, filmed)
            if row is None:
                print(f"{name}: no such trial", flush=True)
                continue
            filmed.add((row["n_cylinders"], row["scene"]))
            draw_blocked_scene(env, row["n_cylinders"], row["scene"])
            label = (f"N = {row['n_cylinders']}  scene {row['scene']}  {row['difficulty']}  {method}: "
                     f"{row['plan_sweeps']} sweep(s), groups {row['group_sizes'] or '-'}")
            report.append(search_trials.film(env, row, steps_from_json(row["plan"]), label, video_dir / f"{name}.mp4"))
            print(report[-1], flush=True)
    finally:
        env.close()
    runner.write_csv(video_dir / "videos.csv", report)
    runner.save_config(video_dir, {"picks": VIDEO_PICKS, "beaten": VIDEO_BEATEN,
                                   "after_failure_s": VIDEO_AFTER_FAILURE_S,
                                   "fps": sweep_videos.VIDEO_FPS, "quality": sweep_videos.QUALITY,
                                   "size": SIZE.__dict__, "trials_csv": str(out / "trials.csv")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default=DEFAULT_VARIANT, choices=list(VARIANTS))
    parser.add_argument("--quick", action="store_true", help="QUICK_SCENES per N, into outputs/quick/<variant>/")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--no-reuse", action="store_true",
                        help="main: compute every row (the tiny test, to check against the earlier runs)")
    parser.add_argument("--parts", nargs="+", default=["trials"], choices=["trials", "analyse", "videos"])
    args = parser.parse_args()
    out = (OUT_DIR / "quick" if args.quick else OUT_DIR) / args.variant
    out.mkdir(parents=True, exist_ok=True)
    if "trials" in args.parts:
        part_trials(out, args.variant, args.quick, args.workers, not args.no_reuse)
    if "analyse" in args.parts:
        part_analyse(out, args.variant)
    if "videos" in args.parts:
        part_videos(out, args.variant, out / "videos" if args.quick else VIDEO_DIR / args.variant)
    if "trials" not in args.parts and (out / "config.json").exists():  # a re-analysis keeps the run's settings
        runner.note_rerun(out)
    elif set(args.parts) - {"videos"}:  # the videos keep their own config.json
        runner.save_config(out, {
            "variant": args.variant, "variant_settings": VARIANTS[args.variant].__dict__,
            "reuse": not args.no_reuse,
            "reuse_sources": {m: [str(p), there] for m, (p, there) in REUSE_SOURCES.items()},
            "quick": args.quick, "parts": args.parts, "scene_seed": SCENE_SEED, "size": SIZE.__dict__, "ns": NS,
            "scenes_per_n": QUICK_SCENES if args.quick else VARIANTS[args.variant].scenes_per_n,
            "max_scene_attempts": MAX_SCENE_ATTEMPTS,
            "sweep_budgets": SWEEP_BUDGETS, "max_simulations": MAX_SIMULATIONS, "methods": methods(args.variant),
            "ph_groups": {k: getattr(ph_groups, k) for k in ("PERSISTENCE_M", "GRIPPER_WIDTH_FACTOR")},
            "ph_sweep": {k: getattr(ph_sweep, k) for k in ("OVERSHOOT_M", "SIDE_TIE_M", "MIN_STROKE_M",
                                                           "JAW_TIP_DEPTH_M", "GRIPPER_BODIES",
                                                           "WIDTH_PROBE_START_XY", "WIDTH_PROBE_END_XY")},
            "imm4m": {k: getattr(imm4m, k) for k in ("RED_MOVED_LIMIT_M", "BLOCKER_MOVED_M")},
            "multi_blocker_sweep": MULTI_BLOCKER_SWEEP, "corridor_margin_m": ngr.CORRIDOR_MARGIN_M,
            "random_sweeps": BASE.config(), "rules": imm4m.RULES, "study13_trials": str(STUDY13_TRIALS),
            "study14_trials": str(STUDY14_TRIALS)})


if __name__ == "__main__":
    main()
