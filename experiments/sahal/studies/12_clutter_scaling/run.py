"""Study 12: success of one random sweep against clutter (Dhruv's request).

    experiments/sahal/.venv/bin/python experiments/sahal/studies/12_clutter_scaling/run.py [--quick] [--workers 10]
        [--parts reclassify trials analyse]

reclassify (step 0): outcome rule v2 (common/random_sweeps.py: glitch only for a solver blow-up, any contact over
1000 N or a cylinder over 5 m/s; then toppled, any cylinder past 20 deg; jammed; gray off; success or still blocked)
applied to studies 10 and 11. Their trials that v2 can reclassify (saved as glitch, toppled, jammed, off the board or
arm hit) are replayed with the same seed, so the same sweep, and classified by v2, the exact check deciding where v2
finds no failure; a random REPLAY_CHECK_SAMPLE of their success and still-blocked trials is replayed too, to check
that v2 leaves those alone. A replay whose v1 outcome or arm force differs from the saved trial (study 10's scene
random4_0000 ran partly with the friction-order bug) keeps its saved outcome and is counted apart.

trials: wide cylinders (study 11's r 2.25 cm, 5 cm tall), for N = 3 to 10 cylinders (the red and N - 1 grays),
TRIALS_PER_N trials each. Every trial draws its own scene (seed STUDY_SEED, N, trial, attempt): the red uniform in the
wide cylinders' graspable zone (study 11's reach grid, inside the env's action box), the grays uniform over the board,
5 mm apart; a scene is kept if it stands and can_retrieve(mode="exact") says no, else another is drawn, up to
MAX_SCENE_ATTEMPTS. Then one random sweep, sampled as in studies 10 and 11 (common.random_sweeps.run_trial; refused
sweeps redrawn), classified by rule v2, and the exact check decides success. Example scene pictures go to
outputs/examples/. analyse: tables and plots again from trials.csv. --quick: N = 3 and 10, QUICK_TRIALS each, into
outputs/quick/.

videos: the VIDEO_PICKS trials replayed (the scene redrawn from its seed, the same sweep) and rendered with
common/sweep_videos.py, top-down view | wrist camera, into experiments/sahal/videos/study12/, plus one clip of the
successes side by side on the same board scale. Each replay is checked against trials.csv (videos.csv). See README.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # experiments/sahal, for `common` and `skills`

import common  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import cylinder_size, plotting, random_sweeps, retrieval_check, runner, scenes, sweep_videos  # noqa: E402
from common.cylinder_size import CylinderSize  # noqa: E402
from skills import sweep as sweep_skill  # noqa: E402
from so101sim.shelf import TARGET  # noqa: E402

# ---- settings ------------------------------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent / "outputs"
STUDIES_DIR = Path(__file__).resolve().parents[1]
STUDY_SEED = 12
SIZE = CylinderSize(0.0225, 0.05)  # study 11's choice
FRICTION = 0.55
NS = list(range(3, 11))  # cylinders on the board, the red included
TRIALS_PER_N = 500
TRIALS_PER_JOB = 10
MAX_SCENE_ATTEMPTS = 50
EXAMPLES_PER_N = 3
QUICK_NS = [3, 10]
QUICK_TRIALS = 20
QUICK_TRIALS_PER_JOB = 2  # small blocks so every worker is busy, as in the full run (timing)
BASE = random_sweeps.Settings(
    study_seed=STUDY_SEED, scene_dir=scenes.SCENES_DIR / "clutter", out_dir=OUT_DIR, scene_prefix="clutter",
    size=SIZE, friction=FRICTION, zone_csv=STUDIES_DIR / "11_wide_cylinders" / "outputs" / "reach_grid.csv",
    zone_grid_m=0.02, outcome_rule="v2", description="random: red in the wide graspable zone, N - 1 grays anywhere")
NO_BLOCKED_SCENE = "no blocked scene"  # a trial whose MAX_SCENE_ATTEMPTS draws found no blocked, standing scene
# reclassify: the two studies as they ran (their run.py settings)
EARLIER = {
    "study 10": (random_sweeps.Settings(study_seed=10, scene_dir=scenes.SCENES_DIR / "random4",
                                        out_dir=STUDIES_DIR / "10_random_sweeps" / "outputs", scene_prefix="random4"),
                 STUDIES_DIR / "10_random_sweeps" / "outputs" / "trials.csv"),
    "study 11": (random_sweeps.Settings(study_seed=11, scene_dir=scenes.SCENES_DIR / "wide4",
                                        out_dir=STUDIES_DIR / "11_wide_cylinders" / "outputs", scene_prefix="wide4",
                                        size=SIZE),
                 STUDIES_DIR / "11_wide_cylinders" / "outputs" / "trials.csv"),
}
# videos: the first trial in trials.csv with each N and outcome (none hand-picked)
VIDEO_DIR = Path(__file__).resolve().parents[2] / "videos" / "study12"
VIDEO_PICKS = [("n03_success", 3, "success"), ("n03_fail_still_blocked", 3, "still blocked"),
               ("n06_success", 6, "success"), ("n06_fail_jammed", 6, "jammed"),
               ("n10_success", 10, "success"), ("n10_fail_toppled", 10, "toppled")]
SIDE_BY_SIDE_NAME = "successes_n03_n06_n10"  # the three successes above, top-down only, the whole board in each
VIDEO_AFTER_FAILURE_S = 2.0
MAX_VIDEO_S = 30.0
UNCHANGED_OUTCOMES = ("success", "still blocked")  # no env failure, arm force <= 100 N, speeds <= 1 m/s (rule v1)
REPLAY_CHECK_SAMPLE = 100
OUTCOMES_V2 = ("success", "still blocked", "toppled", "jammed", "gray left the board", "red left the board",
               "arm hit the shelf", "glitch")

_ENV = None
_ENV_SIZE: CylinderSize | None = None


def _env_for(size: CylinderSize):
    """This worker's env (measuring every contact, for rule v2), rebuilt when a job needs another cylinder size."""
    global _ENV, _ENV_SIZE
    if _ENV_SIZE != size:
        if _ENV is not None:
            _ENV.close()
        _ENV, _ENV_SIZE = random_sweeps.make_env(dataclasses.replace(BASE, size=size)), size
    return _ENV


def _init() -> None:
    """Worker start: the env is built by the first job, for its cylinder size."""


# ---- step 0: reclassify studies 10 and 11 --------------------------------------------------------------------

def replay_job(job: tuple[str, random_sweeps.Settings, dict]) -> dict:
    """Replay one saved trial's sweep (same seed) and classify it by rules v1 and v2."""
    study, settings, row = job
    env = _env_for(settings.size)
    scene = scenes.load_scene(settings.scene_dir / f"{row['scene']}.json")
    scenes.place_scene(env, scene)
    refusals: list[str] = []
    rng = random_sweeps.trial_rng(settings, row["scene_index"], row["trial"])
    sample, _, info = random_sweeps.first_executable_sweep(settings, env, rng, sorted(scene.positions), refusals)
    log = env.log
    v1 = random_sweeps.classify(env, info, "v1")
    v2 = random_sweeps.classify_v2(log, info["failure"])
    if v1 is None or v2 is None:
        ok, _ = retrieval_check.can_retrieve(env, mode="exact")
        v1, v2 = v1 or ("success" if ok else "still blocked"), v2 or ("success" if ok else "still blocked")
    arm_force = round(max(log.max_contact_force_n, log.max_gray_contact_force_n), 1)
    return {"study": study, "scene": row["scene"], "trial": row["trial"], "cylinder": sample["cylinder"],
            "saved_outcome": row["outcome"], "replayed_v1": v1, "outcome_v2": v2,
            "reproduced": v1 == row["outcome"] and arm_force == row["max_contact_force_n"]
            and sample["direction_deg"] == row["direction_deg"],
            "arm_force_n": arm_force, "max_any_contact_force_n": round(log.max_any_contact_force_n, 1),
            "max_speed_m_s": round(max(log.max_red_speed_m_s, log.max_gray_speed_m_s), 3),
            "max_cylinder_tilt_deg": round(log.max_cylinder_tilt_deg, 1), "failure": info["failure"]}


def corrected_table(rows: list[dict], replays: list[dict]) -> dict:
    """Rule v2 counts over all trials: replayed ones by their v2 outcome, unless the replay didn't reproduce the
    saved trial; the rest (success and still blocked) as saved."""
    by_trial = {(r["scene"], r["trial"]): r for r in replays}
    outcomes, not_reproduced = [], 0
    for row in rows:
        replay = by_trial.get((row["scene"], row["trial"]))
        if replay is None:
            outcomes.append(row["outcome"])
        elif replay["reproduced"]:
            outcomes.append(replay["outcome_v2"])
        else:
            not_reproduced += 1
            outcomes.append(row["outcome"])
    return outcome_shares(outcomes) | {"not_reproduced_kept_as_saved": not_reproduced}


def outcome_shares(outcomes: list[str]) -> dict:
    """Counts of each outcome, and rates over non-glitch trials (glitches over all) with 95% intervals."""
    total = len(outcomes)
    valid = total - outcomes.count("glitch")
    table = {"trials": total, "non_glitch": valid}
    for o in OUTCOMES_V2:
        n, of = outcomes.count(o), (total if o == "glitch" else valid)
        table[o] = {"count": n, "rate": round(n / of, 4) if of else None, "ci95": random_sweeps.wilson(n, of)}
    return table


def part_reclassify(out: Path, workers: int) -> None:
    jobs, saved = [], {}
    for study, (settings, trials_csv) in EARLIER.items():
        rows = [random_sweeps.typed(r) for r in runner.read_csv(trials_csv)]
        saved[study] = rows
        unchanged = [r for r in rows if r["outcome"] in UNCHANGED_OUTCOMES]
        rng = np.random.default_rng([STUDY_SEED, 0, list(EARLIER).index(study)])
        check = [unchanged[i] for i in sorted(rng.choice(len(unchanged), REPLAY_CHECK_SAMPLE, replace=False))]
        jobs += [(study, settings, r) for r in rows if r["outcome"] not in UNCHANGED_OUTCOMES]
        jobs += [(study, settings, r) for r in check]
    jobs.sort(key=lambda j: j[1].size.radius_m)  # keep each worker on one cylinder size as long as possible
    started = time.perf_counter()
    replays = runner.run_parallel(jobs, replay_job, _init, workers, "replays: ")
    runner.write_csv(out / "reclassify_replays.csv", replays)
    summary = {"wall_s": round(time.perf_counter() - started, 1)}
    for study, rows in saved.items():
        mine = [r for r in replays if r["study"] == study]
        sample = [r for r in mine if r["saved_outcome"] in UNCHANGED_OUTCOMES]
        moved: dict[str, int] = {}
        for r in mine:
            if r["reproduced"] and r["outcome_v2"] != r["saved_outcome"]:
                key = f"{r['saved_outcome']} -> {r['outcome_v2']}"
                moved[key] = moved.get(key, 0) + 1
        summary[study] = {"v1_as_saved": outcome_shares([r["outcome"] for r in rows]),
                          "v2": corrected_table(rows, [r for r in mine if r["saved_outcome"] not in UNCHANGED_OUTCOMES]),
                          "replayed": len(mine) - len(sample), "reproduced": sum(r["reproduced"] for r in mine
                                                                                 if r not in sample),
                          "check_sample": len(sample),
                          "check_sample_changed_by_v2": sum(r["outcome_v2"] != r["saved_outcome"] for r in sample),
                          "check_sample_not_reproduced": sum(not r["reproduced"] for r in sample),
                          "moved": dict(sorted(moved.items(), key=lambda kv: -kv[1]))}
    (out / "reclassify_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    runner.write_csv(out / "reclassify_table.csv", [
        {"outcome": o, **{f"{study.replace(' ', '')}_{rule}": _cell(summary[study][rule][o])
                          for study in saved for rule in ("v1_as_saved", "v2")}} for o in OUTCOMES_V2])
    print(json.dumps(summary, indent=1))


def _cell(entry: dict) -> str:
    ci = entry["ci95"]
    return f"{entry['count']} ({entry['rate']:.1%}; {ci[0]:.1%} to {ci[1]:.1%})" if ci else str(entry["count"])


# ---- step 1: trials over N ------------------------------------------------------------------------------------

def settings_for(n_cylinders: int) -> random_sweeps.Settings:
    return dataclasses.replace(BASE, n_grays=n_cylinders - 1, scene_prefix=f"n{n_cylinders:02d}")


def scene_seed(n_cylinders: int, trial: int, attempt: int) -> list[int]:
    return [STUDY_SEED, n_cylinders, trial, attempt]


def trial_job(job: tuple[int, list[int], Path | None]) -> list[dict]:
    """A block of trials at one N: per trial, draw scenes until one stands and is blocked, then one random sweep."""
    n_cylinders, trials, examples = job
    settings = settings_for(n_cylinders)
    env = _env_for(SIZE)
    zone = random_sweeps.graspable_zone(settings)
    rows = []
    for trial in trials:
        started = time.perf_counter()
        drawn = {"no_room": 0, "did_not_settle": 0, "solvable": 0}
        record = {"n_cylinders": n_cylinders, "trial": trial}
        for attempt in range(MAX_SCENE_ATTEMPTS):
            seed = scene_seed(n_cylinders, trial, attempt)
            scene = random_sweeps.draw_candidate(settings, trial, env.env.layout, zone, seed=seed)
            if scene is None:
                drawn["no_room"] += 1
                continue
            try:
                scenes.place_scene(env, scene)
            except scenes.SceneError:
                drawn["did_not_settle"] += 1
                continue
            if retrieval_check.can_retrieve(env, mode="exact")[0]:
                drawn["solvable"] += 1
                continue
            break
        else:
            rows.append({**record, "scene_seed": None, "attempts": MAX_SCENE_ATTEMPTS, **drawn,
                         "outcome": NO_BLOCKED_SCENE, "refusals": 0,
                         "trial_total_s": round(time.perf_counter() - started, 2)})
            continue
        record.update({"scene_seed": "-".join(map(str, seed)), "attempts": attempt + 1, **drawn})
        if examples is not None and trial < EXAMPLES_PER_N:
            random_sweeps.picture_scene(examples / f"n{n_cylinders:02d}_trial{trial:03d}.png", scene, env)
        before = retrieval_check.min_gray_clearance(env)
        before_mm = round(before * 1000, 1) if before is not None else None
        result = random_sweeps.run_trial(settings, env, n_cylinders, trial, sorted(scene.positions), before_mm)
        rows.append({**record, **{k: v for k, v in result.items() if k not in ("scene_index", "trial")},
                     "swept": "red" if result.get("cylinder") == TARGET else "gray",
                     "trial_total_s": round(time.perf_counter() - started, 2)})  # scene search + sweep + check
    return rows


def part_trials(out: Path, quick: bool, workers: int) -> None:
    ns, n_trials = (QUICK_NS, QUICK_TRIALS) if quick else (NS, TRIALS_PER_N)
    per_job = QUICK_TRIALS_PER_JOB if quick else TRIALS_PER_JOB
    examples = out / "examples"
    examples.mkdir(parents=True, exist_ok=True)
    # largest N first: its trials are the slowest, so the pool doesn't end waiting on them
    jobs = [(n, list(range(t, min(t + per_job, n_trials))), examples)
            for n in sorted(ns, reverse=True) for t in range(0, n_trials, per_job)]
    started = time.perf_counter()
    rows = [r for block in runner.run_parallel(jobs, trial_job, _init, workers, "trial blocks: ") for r in block]
    rows.sort(key=lambda r: (r["n_cylinders"], r["trial"]))
    wall = round(time.perf_counter() - started, 1)
    runner.write_csv(out / "trials.csv", rows)
    analyse(out, rows, wall, workers)


# ---- outputs ---------------------------------------------------------------------------------------------------

def per_n_table(rows: list[dict]) -> list[dict]:
    table = []
    for n in sorted({r["n_cylinders"] for r in rows}):
        mine = [r for r in rows if r["n_cylinders"] == n]
        swept = [r for r in mine if r["outcome"] != NO_BLOCKED_SCENE]
        drawn = sum(r["attempts"] for r in mine)
        placed = drawn - sum(r["no_room"] + r["did_not_settle"] for r in mine)
        row = {"n_cylinders": n, "trials": len(mine), "trials_hit_attempt_limit": len(mine) - len(swept),
               "scenes_drawn": drawn, "no_room": sum(r["no_room"] for r in mine),
               "did_not_settle": sum(r["did_not_settle"] for r in mine),
               "already_solvable": sum(r["solvable"] for r in mine),
               "already_solvable_share": round(sum(r["solvable"] for r in mine) / placed, 3) if placed else None,
               "crowded_share": round((drawn - placed) / drawn, 3) if drawn else None}
        row.update(random_sweeps.rate_row(swept))
        for kind in ("red", "gray"):
            sub = random_sweeps.rate_row([r for r in swept if r.get("swept") == kind])
            row.update({f"{kind}_swept_trials": sub["executed"] - sub["glitches"],
                        f"{kind}_success_rate": sub["success_rate"], f"{kind}_success_ci95": sub["success_ci95"]})
        table.append(row)
    return table


def plot_success(path: Path, table: list[dict]) -> None:
    """Success rate against N, overall and by what was swept, with 95% intervals."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    series = {"all sweeps": ("success_rate", "success_ci95", "#222222", "o"),
              "swept the red": ("red_success_rate", "red_success_ci95", plotting.OUTCOME_STYLE["toppled"][0], "s"),
              "swept a gray": ("gray_success_rate", "gray_success_ci95", "#8a8a86", "^")}
    for k, (label, (rate, ci, colour, marker)) in enumerate(series.items()):
        rows = [r for r in table if r[rate] is not None]
        ns = np.array([r["n_cylinders"] for r in rows]) + (k - 1) * 0.08
        values = np.array([r[rate] for r in rows])
        errors = np.array([[v - r[ci][0], r[ci][1] - v] for v, r in zip(values, rows)]).T
        ax.errorbar(ns, values, yerr=errors, color=colour, marker=marker, ms=5, lw=1.6 if k == 0 else 1.0,
                    capsize=2, label=label)
    ax.set_xlabel("cylinders on the board, N (the red and N - 1 grays)", fontsize=8)
    ax.set_ylabel("one random sweep frees the red (95% interval)", fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xticks([r["n_cylinders"] for r in table])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e5e5e2", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    plotting.save(fig, path, dpi=130)
    plt.close(fig)


def plot_outcomes(path: Path, table: list[dict]) -> None:
    """Share of each outcome against N (all trials with a blocked scene, glitches included), stacked."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ns = [r["n_cylinders"] for r in table]
    bottom = np.zeros(len(table))
    for outcome in OUTCOMES_V2:
        shares = np.array([r[f"n_{outcome.replace(' ', '_')}"] / r["executed"] if r["executed"] else 0
                           for r in table])
        if shares.any():
            ax.bar(ns, shares, 0.7, bottom=bottom, color=random_sweeps.OUTCOME_COLOURS[outcome], label=outcome,
                   edgecolor="white", linewidth=0.6)
            bottom += shares
    ax.set_xlabel("cylinders on the board, N", fontsize=8)
    ax.set_ylabel("share of trials", fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xticks(ns)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    plotting.save(fig, path, dpi=130)
    plt.close(fig)


def analyse(out: Path, rows: list[dict], wall_s: float | None, workers: int | None) -> None:
    table = per_n_table(rows)
    runner.write_csv(out / "per_n_table.csv", table)
    timed = [r["wall_s"] for r in rows if r.get("wall_s") is not None]
    summary = {"run_wall_s": wall_s, "workers": workers, "trials": len(rows),
               "sweep_trial_wall_s_median": round(float(np.median(timed)), 2) if timed else None,
               "trial_total_s_mean_by_n": {n: round(float(np.mean([r["trial_total_s"] for r in rows
                                                                   if r["n_cylinders"] == n])), 2)
                                           for n in sorted({r["n_cylinders"] for r in rows})},
               "per_n": table}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_n"}, indent=1))
    plot_success(out / "success_vs_n.png", table)
    plot_outcomes(out / "outcomes_vs_n.png", table)


def part_analyse(out: Path) -> None:
    previous = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    rows = [_typed(r) for r in runner.read_csv(out / "trials.csv")]
    analyse(out, rows, previous.get("run_wall_s"), previous.get("workers"))


def _typed(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if v == "":
            out[k] = None
        elif k in ("cylinder", "outcome", "swept", "scene_seed"):
            out[k] = v
        else:
            out[k] = float(v) if any(c in v for c in ".e") else int(v)
    return out


# ---- videos ----------------------------------------------------------------------------------------------------

def replay_saved(env: sweep_videos.RecordingShelf, row: dict) -> sweep_videos.Replay:
    """Redraw the trial's scene from its seed, place it, run the same checks the trial ran before its sweep (so
    the state the sweep starts from is the same), then replay the sweep and, if it didn't fail, the pick + pull."""
    n_cylinders, trial = row["n_cylinders"], row["trial"]
    settings = settings_for(n_cylinders)
    scene = random_sweeps.draw_candidate(settings, trial, env.env.layout, random_sweeps.graspable_zone(settings),
                                         seed=scene_seed(n_cylinders, trial, row["attempts"] - 1))
    scenes.place_scene(env, scene)
    if retrieval_check.can_retrieve(env, mode="exact")[0]:
        raise SystemExit(f"N {n_cylinders} trial {trial}: the redrawn scene is not blocked")
    retrieval_check.min_gray_clearance(env)
    return sweep_videos.replay_from_start(settings, env, scene, n_cylinders, row, VIDEO_AFTER_FAILURE_S)


def part_videos(out: Path) -> None:
    rows = [_typed(r) for r in runner.read_csv(out / "trials.csv")]
    cylinder_size.use(SIZE)
    env = sweep_videos.RecordingShelf()
    report, boards = [], []
    try:
        for name, n_cylinders, outcome in VIDEO_PICKS:
            row = next(r for r in rows if r["n_cylinders"] == n_cylinders and r["outcome"] == outcome)
            replay = replay_saved(env, row)
            frames = sweep_videos.compose(env, replay, f"N = {n_cylinders}  {sweep_videos.sweep_label(row)}",
                                          "top+wrist")
            report.append({"n_cylinders": n_cylinders, "scene_seed": row["scene_seed"],
                           **sweep_videos.write_video(VIDEO_DIR / f"{name}.mp4", frames, replay, row, MAX_VIDEO_S)})
            print(report[-1], flush=True)
            if outcome == "success":
                label = f"N = {n_cylinders}  trial {row['trial']}  swept {row['cylinder'].replace('cyl_', '')}"
                boards.append((sweep_videos.compose(env, replay, label, "board"), replay, row))
    finally:
        env.close()
    frames = sweep_videos.side_by_side([clip for clip, _, _ in boards])
    path = VIDEO_DIR / f"{SIDE_BY_SIDE_NAME}.mp4"
    sweep_videos.write_mp4(path, frames)
    report.append({"video": path.name, "n_cylinders": " ".join(str(r["n_cylinders"]) for _, _, r in boards),
                   "trial": " ".join(str(r["trial"]) for _, _, r in boards), "saved_outcome": "success",
                   "replay_matches": all(sweep_videos.matches(replay, r) for _, replay, r in boards),
                   "seconds": round(len(frames) / sweep_videos.VIDEO_FPS, 1),
                   "size_mb": round(path.stat().st_size / 1e6, 2)})
    print(report[-1], flush=True)
    runner.write_csv(VIDEO_DIR / "videos.csv", report)
    runner.save_config(VIDEO_DIR, {"picks": VIDEO_PICKS, "side_by_side": SIDE_BY_SIDE_NAME,
                                   "after_failure_s": VIDEO_AFTER_FAILURE_S, "fps": sweep_videos.VIDEO_FPS,
                                   "slow_motion_repeat": sweep_videos.SLOW_MOTION_REPEAT,
                                   "slow_motion_pad_frames": sweep_videos.SLOW_MOTION_PAD_FRAMES,
                                   "end_hold_s": sweep_videos.END_HOLD_S, "quality": sweep_videos.QUALITY,
                                   "size": SIZE.__dict__, "random_sweeps": BASE.config()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="N = 3 and 10, QUICK_TRIALS each, into outputs/quick/")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--parts", nargs="+", default=["trials"], choices=["reclassify", "trials", "analyse", "videos"])
    args = parser.parse_args()
    out = OUT_DIR / "quick" if args.quick else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    if "reclassify" in args.parts:
        part_reclassify(out, args.workers)
    if "trials" in args.parts:
        part_trials(out, args.quick, args.workers)
    if "analyse" in args.parts:
        part_analyse(out)
    if "videos" in args.parts:
        part_videos(out)
    if set(args.parts) - {"videos"}:  # the videos keep their own config.json in VIDEO_DIR
        runner.save_config(out, {
            "quick": args.quick, "parts": args.parts, "study_seed": STUDY_SEED, "size": SIZE.__dict__,
            "ns": QUICK_NS if args.quick else NS, "trials_per_n": QUICK_TRIALS if args.quick else TRIALS_PER_N,
            "max_scene_attempts": MAX_SCENE_ATTEMPTS, "examples_per_n": EXAMPLES_PER_N,
            "replay_check_sample": REPLAY_CHECK_SAMPLE, "sweep_heights_m": sweep_skill.SWEEP_HEIGHTS_M,
            "random_sweeps": BASE.config(), "cylinder_size_open_gap_slack_m": cylinder_size.OPEN_GAP_SLACK_M})


if __name__ == "__main__":
    main()
