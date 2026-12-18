"""Study 13: one heuristic sweep against one random sweep, both given as (start, end) on the shelf floor.

    experiments/sahal/.venv/bin/python experiments/sahal/studies/13_heuristic_vs_random/run.py [--quick] [--workers 10]
        [--parts trials analyse videos]

trials: wide cylinders (study 11's r 2.25 cm, 5 cm tall), N = 2 to 5 cylinders counting the red, SCENES_PER_N
scenes each. Each scene is drawn as in study 12 (seed STUDY_SEED, N, scene, attempt; the red in the wide cylinders'
graspable zone, the grays anywhere) and kept only if it stands and can_retrieve(mode="exact") says no, up to
MAX_SCENE_ATTEMPTS. Its corridor and blockers come from common/ngr.py. From the same settled start (the state is put
back between them), two methods each run one sweep through skills/sweep.sweep_between, then, if the sweep did not
fail, one grasp + pull (retrieval_check.pick_and_pull):
  random     start and end uniform over the reachable floor, 2 to 12 cm, not toward the robot
             (common/heuristic_sweep.random_points); a stroke the skill or the env refuses is drawn again.
  heuristic  common/heuristic_sweep.heuristic_candidates, best first; a refused one gives way to the next.
Per trial: contact (the arm touched any cylinder during the sweep), topple (any cylinder past 20 deg, sweep or
retrieval), full retrieval (the red pulled out and held), blockers and difficulty, the sweep's outcome by rule v2.
analyse: tables from trials.csv. videos: the VIDEO_PICKS failures replayed (scene redrawn from its seed, the same
method seed) into experiments/sahal/videos/study13/, each checked against trials.csv. --quick: QUICK_SCENES per N into
outputs/quick/. See README.md.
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

from common import cylinder_size, heuristic_sweep, ngr, random_sweeps, retrieval_check, runner, scenes  # noqa: E402
from common import sweep_methods, sweep_videos  # noqa: E402
from common.cylinder_size import CylinderSize  # noqa: E402
from skills import sweep as sweep_skill  # noqa: E402

# ---- settings ------------------------------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent / "outputs"
STUDIES_DIR = Path(__file__).resolve().parents[1]
STUDY_SEED = 13
SIZE = CylinderSize(0.0225, 0.05)  # study 11's choice
FRICTION = 0.55
NS = [2, 3, 4, 5]  # cylinders on the board, the red included
SCENES_PER_N = 100
SCENES_PER_JOB = 5
MAX_SCENE_ATTEMPTS = 100
QUICK_SCENES = 5
QUICK_SCENES_PER_JOB = 1
METHODS = sweep_methods.METHODS
BASE = random_sweeps.Settings(
    study_seed=STUDY_SEED, scene_dir=scenes.SCENES_DIR / "clutter", out_dir=OUT_DIR, scene_prefix="s13", size=SIZE,
    friction=FRICTION, zone_csv=STUDIES_DIR / "11_wide_cylinders" / "outputs" / "reach_grid.csv", zone_grid_m=0.02,
    outcome_rule="v2", description="random: red in the wide graspable zone, N - 1 grays anywhere, not retrievable")
NO_BLOCKED_SCENE = "no blocked scene"
NO_EXECUTABLE_SWEEP = sweep_methods.NO_EXECUTABLE_SWEEP
VIDEO_DIR = Path(__file__).resolve().parents[2] / "videos" / "study13"
# (video, method, kind, difficulty or None): the first trial in trials.csv of each kind
VIDEO_PICKS = [("heuristic_toppled", "heuristic", "toppled", None),
               ("heuristic_not_retrieved", "heuristic", "still blocked", None),
               ("heuristic_jammed", "heuristic", "jammed", None), ("random_toppled", "random", "toppled", None),
               ("random_no_contact", "random", "no contact", None),
               ("heuristic_success_easy", "heuristic", "retrieved", "easy"),
               ("heuristic_success_medium", "heuristic", "retrieved", "medium"),
               ("heuristic_success_hard", "heuristic", "retrieved", "hard")]
VIDEO_AFTER_FAILURE_S = 2.0
MAX_VIDEO_S = 30.0

_ENV = None


def _init() -> None:
    """Worker start: the cylinder size and this process's env."""
    global _ENV
    _ENV = random_sweeps.make_env(BASE)


def settings_for(n_cylinders: int) -> random_sweeps.Settings:
    return replace(BASE, n_grays=n_cylinders - 1, scene_prefix=f"n{n_cylinders:02d}")


# ---- one scene, two methods ----------------------------------------------------------------------------------

def draw_blocked_scene(env, n_cylinders: int, scene_index: int) -> tuple[scenes.Scene | None, dict]:
    """This study's blocked scene (seed STUDY_SEED, N, scene, attempt), left placed; see
    random_sweeps.draw_blocked_scene."""
    return random_sweeps.draw_blocked_scene(settings_for(n_cylinders), env, scene_index, MAX_SCENE_ATTEMPTS)


def method_rng(n_cylinders: int, scene_index: int, method: str) -> np.random.Generator:
    return sweep_methods.method_rng(STUDY_SEED, n_cylinders, scene_index, method)


def scene_job(job: tuple[int, list[int]]) -> list[dict]:
    """A block of scenes at one N: draw each, find its corridor and blockers, then run both methods from its start."""
    n_cylinders, scene_indices = job
    env = _ENV
    rows = []
    for scene_index in scene_indices:
        started = time.perf_counter()
        scene, drawn = draw_blocked_scene(env, n_cylinders, scene_index)
        record = {"n_cylinders": n_cylinders, "scene": scene_index, **drawn}
        if scene is None:
            rows += [{**record, "method": m, "outcome": NO_BLOCKED_SCENE} for m in METHODS]
            continue
        corridor = ngr.retrieval_corridor(env)
        names = ngr.blockers(env, corridor) if corridor is not None else []
        record.update({"n_blockers": len(names), "difficulty": ngr.difficulty(len(names)), "blockers": " ".join(names)})
        for method in METHODS:
            method_started = time.perf_counter()
            with retrieval_check.simulation_copy(env):
                row = sweep_methods.run_method(env, method, corridor, names, method_rng(n_cylinders, scene_index, method))
            row.pop("_plan", None)
            rows.append({**record, **row, "wall_s": round(time.perf_counter() - method_started, 2)})
        rows[-1]["scene_total_s"] = round(time.perf_counter() - started, 2)
    return rows


def part_trials(out: Path, quick: bool, workers: int) -> None:
    n_scenes, per_job = (QUICK_SCENES, QUICK_SCENES_PER_JOB) if quick else (SCENES_PER_N, SCENES_PER_JOB)
    jobs = [(n, list(range(s, min(s + per_job, n_scenes)))) for n in sorted(NS, reverse=True)
            for s in range(0, n_scenes, per_job)]
    started = time.perf_counter()
    rows = [r for block in runner.run_parallel(jobs, scene_job, _init, workers, "scene blocks: ") for r in block]
    rows.sort(key=lambda r: (r["n_cylinders"], r["scene"], METHODS.index(r["method"])))
    runner.write_csv(out / "trials.csv", rows)
    analyse(out, rows, round(time.perf_counter() - started, 1), workers)


# ---- tables --------------------------------------------------------------------------------------------------

def rate_row(rows: list[dict]) -> dict:
    """Trials (a sweep ran, no glitch), and contact, topple and full-retrieval counts with rates and 95% intervals.
    Glitches and scenes with no executable sweep are counted apart."""
    ran = [r for r in rows if r["outcome"] not in (NO_BLOCKED_SCENE, NO_EXECUTABLE_SWEEP, "glitch")]
    out = {"trials": len(ran), "glitches": sum(r["outcome"] == "glitch" for r in rows),
           "no_executable_sweep": sum(r["outcome"] == NO_EXECUTABLE_SWEEP for r in rows)}
    for key in ("contact", "toppled", "retrieved"):
        k = sum(bool(r[key]) for r in ran)
        out[key] = k
        out[f"{key}_rate"] = round(k / len(ran), 3) if ran else None
        out[f"{key}_ci95"] = random_sweeps.wilson(k, len(ran))
    out["mean_refusals"] = round(float(np.mean([r["refusals"] for r in ran])), 2) if ran else None
    return out


def tables(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """By N and method (with all N together), and by difficulty and method."""
    swept = [r for r in rows if r["outcome"] != NO_BLOCKED_SCENE]
    by_n = [{"n_cylinders": n, "method": m, **rate_row([r for r in swept if r["n_cylinders"] == n and r["method"] == m])}
            for n in [*sorted({r["n_cylinders"] for r in swept}), "all"] for m in METHODS
            if n == "all" or any(r["n_cylinders"] == n for r in swept)]
    for row in by_n:
        if row["n_cylinders"] == "all":
            row.update(rate_row([r for r in swept if r["method"] == row["method"]]))
    by_level = [{"difficulty": d, "method": m, **rate_row([r for r in swept if r["difficulty"] == d and r["method"] == m])}
                for d in ngr.DIFFICULTY_LEVELS for m in METHODS if any(r["difficulty"] == d for r in swept)]
    return by_n, by_level


def markdown(table: list[dict], key: str, label: str) -> str:
    def cell(row: dict, k: str) -> str:
        return f"{row[k]} ({row[f'{k}_rate']:.0%})" if row["trials"] else "-"
    lines = [f"| {label} | Sampling method | Trials | Contact | Topples | Full retrievals |", "|---|---|---|---|---|---|"]
    lines += [f"| {r[key]} | {r['method']} | {r['trials']} | {cell(r, 'contact')} | {cell(r, 'toppled')} | "
              f"{cell(r, 'retrieved')} |" for r in table]
    return "\n".join(lines)


def analyse(out: Path, rows: list[dict], wall_s: float | None, workers: int | None) -> None:
    by_n, by_level = tables(rows)
    runner.write_csv(out / "table_by_n.csv", by_n)
    runner.write_csv(out / "table_by_difficulty.csv", by_level)
    scenes_rows = [r for r in rows if r["method"] == METHODS[0]]
    drawing = {n: {"scenes": sum(r["n_cylinders"] == n for r in scenes_rows),
                   "draws": sum(r["attempts"] for r in scenes_rows if r["n_cylinders"] == n),
                   "solvable_draws": sum(r["solvable"] for r in scenes_rows if r["n_cylinders"] == n),
                   "no_blocked_scene": sum(r["outcome"] == NO_BLOCKED_SCENE for r in scenes_rows
                                           if r["n_cylinders"] == n)}
               for n in sorted({r["n_cylinders"] for r in scenes_rows})}
    outcomes = {m: {o: sum(r["outcome"] == o for r in rows if r["method"] == m)
                    for o in sorted({r["outcome"] for r in rows})} for m in METHODS}
    summary = {"run_wall_s": wall_s, "workers": workers, "trials": len(rows), "scene_drawing": drawing,
               "outcomes": outcomes, "by_n": by_n, "by_difficulty": by_level}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    text = markdown(by_n, "n_cylinders", "Cylinder count") + "\n\n" + markdown(by_level, "difficulty", "Difficulty")
    (out / "tables.md").write_text(text + "\n")
    print(text)
    print(json.dumps({"scene_drawing": drawing, "outcomes": outcomes}, indent=1))


def part_analyse(out: Path) -> None:
    previous = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    analyse(out, [runner.typed(r) for r in runner.read_csv(out / "trials.csv")], previous.get("run_wall_s"),
            previous.get("workers"))


# ---- videos --------------------------------------------------------------------------------------------------

def picked(rows: list[dict], method: str, kind: str, difficulty: str | None) -> dict | None:
    """The first trial of `method` that ended this way ("no contact": the sweep touched nothing, not retrieved), at
    this difficulty if one is given."""
    for r in rows:
        if r["method"] != method or r["outcome"] in (NO_BLOCKED_SCENE, NO_EXECUTABLE_SWEEP):
            continue
        if difficulty is not None and r["difficulty"] != difficulty:
            continue
        if (kind == "no contact" and not r["contact"] and not r["retrieved"]) or r["outcome"] == kind:
            return r
    return None


def part_videos(out: Path) -> None:
    rows = [runner.typed(r) for r in runner.read_csv(out / "trials.csv")]
    cylinder_size.use(SIZE)
    env = sweep_videos.RecordingShelf()
    env.measure_all_contacts = True
    report = []
    try:
        for name, method, kind, difficulty in VIDEO_PICKS:
            row = picked(rows, method, kind, difficulty)
            if row is None:
                print(f"{name}: no such trial", flush=True)
                continue
            scene, _ = draw_blocked_scene(env, row["n_cylinders"], row["scene"])
            corridor = ngr.retrieval_corridor(env)
            names = ngr.blockers(env, corridor)
            env.clear_recording()
            replayed = sweep_methods.run_method(env, method, corridor, names, method_rng(row["n_cylinders"], row["scene"], method),
                                  VIDEO_AFTER_FAILURE_S)
            plan = replayed.pop("_plan")
            replay = sweep_videos.Replay(outcome=replayed["outcome"], sample={}, refusals=replayed["refusals"],
                                         max_contact_force_n=replayed["max_contact_force_n"],
                                         start_xy=plan.start_xy_m, end_xy=plan.end_xy_m,
                                         cylinder=(row.get("aimed_at") or "").split(" ")[0] or None)
            aimed = f"aimed at {row['aimed_at'].replace('cyl_', '')} ({row['side']})" if row.get("aimed_at") else "random"
            label = (f"N = {row['n_cylinders']}  scene {row['scene']}  {row['difficulty']}  {method}, {aimed}  "
                     f"dir {row['direction_deg']:+.0f} deg  {row['length_cm']:.1f} cm  ->  {row['outcome'].upper()}")
            frames = sweep_videos.compose(env, replay, label, "top+wrist")
            path = VIDEO_DIR / f"{name}.mp4"
            sweep_videos.write_mp4(path, frames)
            same = all(replayed[k] == row[k] for k in ("outcome", "refusals", "direction_deg", "max_contact_force_n"))
            report.append({"video": path.name, "n_cylinders": row["n_cylinders"], "scene": row["scene"],
                           "scene_seed": row["scene_seed"], "method": method, "blockers": row["n_blockers"],
                           "difficulty": row["difficulty"],
                           "aimed_at": row.get("aimed_at"), "direction_deg": row["direction_deg"],
                           "length_cm": row["length_cm"], "saved_outcome": row["outcome"],
                           "replayed_outcome": replayed["outcome"], "replay_matches": same,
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
    parser.add_argument("--parts", nargs="+", default=["trials"], choices=["trials", "analyse", "videos"])
    args = parser.parse_args()
    out = OUT_DIR / "quick" if args.quick else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    if "trials" in args.parts:
        part_trials(out, args.quick, args.workers)
    if "analyse" in args.parts:
        part_analyse(out)
    if "videos" in args.parts:
        part_videos(out)
    if set(args.parts) - {"videos"}:  # the videos keep their own config.json in VIDEO_DIR
        runner.save_config(out, {
            "quick": args.quick, "parts": args.parts, "study_seed": STUDY_SEED, "size": SIZE.__dict__, "ns": NS,
            "scenes_per_n": QUICK_SCENES if args.quick else SCENES_PER_N, "max_scene_attempts": MAX_SCENE_ATTEMPTS,
            "max_sweep_attempts": sweep_methods.MAX_SWEEP_ATTEMPTS, "methods": METHODS,
            "contact_speed_cm_s": sweep_skill.CONTACT_SPEED_M_S * 100,
            "heuristic": {k: getattr(heuristic_sweep, k) for k in (
                "NOISE_SIGMA_M", "NOISY_COPIES", "EDGE_PAST_M", "ALIGN_TOLERANCE_RADII", "CARRY_EXTRA_M", "FLOOR_INSET_M",
                "LENGTH_RANGE_M")},
            "corridor_margin_m": ngr.CORRIDOR_MARGIN_M, "random_sweeps": BASE.config()})


if __name__ == "__main__":
    main()
