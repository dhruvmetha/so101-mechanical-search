# Handoff: grasp, pull, sweep and retrieval on the shelf

For Dhruv (dm1487) and for the next Claude Code session, from Sahal. Started 2026-11-21; restructured 2026-12-17 so a
new session can continue from this file alone. Results come from the output files named in each section; parameter
values come from the code. Nothing outside `experiments/sahal/` was changed.

## 1. Start here: goal, problem setting, rules

**Read this section, then section 19 (the plan) and section 23 (next steps).** Sections 7 to 18b are the studies,
section 20 the known issues.

**Project.** The SO-101 arm (Hugging Face / TheRobotStudio) simulated in MuJoCo, in Dhruv's repo (`so101sim/`, his
code; see the repo's own `CLAUDE.md`). Sahal works on the shelf task: a shelf bay with one **red target cylinder**
and **gray movable cylinders** standing on the board; the level gripper reaches in sideways along rays from the pan
axis. The goal is a planner that gets the red out (grasp + pull) by first sweeping grays out of its way.

**Problem setting now** (studies 12 to 14):

- **Fully observable**: every method reads the exact simulator state (poses, geometry). The simulation-checked
  methods (study 14) also use the exact simulator as their model. No cameras, no uncertainty.
- **Wide cylinders**: r 2.25 cm, 5 cm tall (study 11's choice, through `common/cylinder_size.py`; the repo's own
  size is r 1.5 cm, 8 cm tall), friction μ 0.55, density 900. N = 2 to 10 cylinders counting the red.
- **The action: one sweep, `sweep_between(env, start_xy, end_xy)`** (`skills/sweep.py`): jaws closed, gripper level,
  jaw midpoint at a fixed low height (the lowest of 23 to 26 mm above the board that passes the path check; 23 mm in
  most runs), **contact speed 2.0 cm/s** (1/3 of the repo's normal 6.0 cm/s, only over the stroke and the last 1 cm
  before it). Sweeps toward the robot (within 22.5° of straight at it) are refused.
- **The one-sweep question** (studies 10 to 13): from a blocked scene (the exact retrieval check says the red can't
  be grasped and pulled out), how often does one sweep make it retrievable? Study 14 adds planners that may use up
  to 3 sweeps.
- **Constraints** (outcome rule v2, section 15): nothing may topple (any cylinder past 20°), nothing may leave the
  board, the arm may not jam against a wall or hit the shelf, and the red must not be pushed (the planners in study
  14 also reject any sweep where the arm touches the red or the red moves 5 mm or more). Success = the repo's pick
  then pull gets the red out (`retrieval_check.pick_and_pull`; the env's `is_success`).

**Rules for working here** (Sahal's; they override the repo's own instructions where they differ):

1. **Only change files inside `experiments/sahal/`.** That includes `docs/knowledge/`: the repo's hook asks every
   session to write back to `docs/knowledge/state.md` and `journal.md`; don't. Wrap or subclass repo code instead.
2. **Never push to git** unless Sahal asks in that session. When he does: copy with rsync into the push clone
   `~/Desktop/so101-git` (exclude `.venv/` and `__pycache__/`, include `experiments/sahal/videos/`), show `git
   status` and the file list with sizes, wait for his OK, then push only to branch `sahal-experiments`. If the push
   fails on file size or permissions, stop and tell him; don't try other ways.
3. **Don't install packages** without asking. The venv is `experiments/sahal/.venv` (native arm64 Python 3.11).
4. **Run a tiny test (`--quick`) and show the results before any full run**, and wait where Sahal says to wait.
5. **No pytest** in the venv: run `experiments/sahal/tests/test_cbs.py` with the venv's Python.
6. Follow `experiments/sahal/CLAUDE.md`: named constants with units, no copy-paste between studies (shared code in
   `common/`), fixed seeds with every job carrying everything that decides its result, `config.json` next to every
   output, numbers in READMEs and here only from output files, no dead code or scratch files.
7. Sahal often asks for videos and plots in `~/Downloads/"Research "` (the folder name ends in a space), each file
   prefixed `studyNN_`.

**Where things stand (2026-12-17).** Stages 1 and 2 of the plan (section 19) are done: study 14 (I-M4M) and study
15 (persistent homology). On 300 scenes under the relaxed validity rule, PHIS + fallback (3 sweeps) retrieves the red
in 92%, against 82% for I-M4M (section 18). The ablation without grouping gets 91%: the gain comes from the
fallback candidates and the simulation check, and the grouping matters only with a 1-sweep budget (88% against
79%). Stage 3 is done too (study 16, section 18b). The combined
planner (group CBS candidates first, then PHIS + fallback's; the first retrievable plan wins) retrieves 90% and 93%
on the 305 scenes every method has, against PHIS + fallback's 87% and 92%, with about half the simulations; its
clearest gain is on hard scenes with 1 sweep (78% against 70%). With 10 cylinders it gets 56% and 86%. Last push: commit 48183ce on `sahal-experiments` (study 12's
results). **Not pushed:** study 12's videos, the parked-cylinder fix (section 20, item 7), the retrieval-check fix
(item 6), studies 13, 14 and 15, `common/` modules `ngr.py`, `heuristic_sweep.py`, `sweep_methods.py`, `cbs.py`,
`push_from_path.py`, `imm4m.py`, `ph_groups.py`, `ph_sweep.py`, `ph_planner.py`, `comparison.py`, study 16 and its
modules `group_cbs.py`, `combined_planner.py` and `search_trials.py`, `tests/`, and this rewrite. **Undecided:** whether to rerun study 12 after the
parked-cylinder fix (about 1 h 50 min).

## 2. Setup

The venv in `experiments/sahal/.venv` is a native arm64 CPython 3.11 made with uv (an x86 Python under Rosetta can't
import mujoco on Apple Silicon). To make it again, from the repo root:

```bash
uv python install cpython-3.11-macos-aarch64-none
uv venv --python ~/.local/share/uv/python/cpython-3.11.17-macos-aarch64-none/bin/python3.11 experiments/sahal/.venv
uv pip install --python experiments/sahal/.venv/bin/python "mujoco==3.8.1" gymnasium numpy "imageio[ffmpeg]" matplotlib
```

`so101sim` is not installed into it; `common/__init__.py` puts the repo root on `sys.path`. Run each study from the
repo root (on Linux, drop `MUJOCO_GL=cgl` and the repo's default, egl, applies; `common` also sets cgl itself on
macOS):

```bash
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/01_grasp_pull/run.py     # ~4 min, 10 workers
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/02_sweep_height/run.py   # ~1.5 min
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/03_sweep_factors/run.py  # ~2 min
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/04_sweep_speed/run.py    # ~1 min
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/05_sweep_skill/run.py
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/06_entry_above/run.py   # seconds
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/07_retrieval_check/run.py --mode hybrid --seeds test
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/08_scenes/run.py         # ~35 s
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/10_random_sweeps/run.py --parts scenes trials   # ~50 min
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/11_wide_cylinders/run.py --parts gripper sizes  # ~5 min
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/11_wide_cylinders/run.py --parts reach check scenes trials compare glitches  # ~55 min
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/12_clutter_scaling/run.py              # ~1 h 50 min
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/13_heuristic_vs_random/run.py         # ~16 min
MUJOCO_GL=cgl experiments/sahal/.venv/bin/python experiments/sahal/studies/14_imm4m/run.py                       # ~75 min
experiments/sahal/.venv/bin/python experiments/sahal/tests/test_cbs.py                                           # CBS unit tests, <1 s
```

Every `run.py` takes `--quick` (a subset into `outputs/quick/`, seconds), `--workers N` (default 10) and, where it
has parts, `--parts`. Seeds are fixed and each job carries its own seed, so reruns give the same numbers.

## 3. Folder map

| path | what it is |
|---|---|
| `HANDOFF.md` | this document |
| `README.md` | one line per study and how to run it |
| `CLAUDE.md` | coding rules for this folder, read by Claude Code sessions |
| `.gitignore` | `.venv/`, `__pycache__/`, `*.mp4` except `videos/**/*.mp4` |
| `common/shelf_env.py` | `SingleRedShelf` (the env with only the red, its options) and the shared push run |
| `common/measures.py` | grasp conditions, tilt outcome, contacts, clearance, glitch detection |
| `common/plotting.py` | colours, top-down shelf outline, rate and category maps |
| `common/runner.py` | parallel runs, CSV writing, `config.json` |
| `common/retrieval_check.py` | `can_retrieve(env, mode)`: can the red be picked and pulled out now (hybrid, exact, kinematic) |
| `common/scenes.py` | scenes of the red and grays as JSON: save, load, check, `place_scene`; the graspable zone |
| `common/cylinder_size.py` | other cylinder sizes without repo changes: `use(CylinderSize(r, h))` before building an env |
| `common/random_sweeps.py` | random blocked scenes and random single sweeps, their trials and analysis (studies 10, 11) |
| `common/sweep_videos.py` | demo videos of saved trials: exact replay, front, top-down and wrist views |
| `scenes/` | the ten scene files of study 08; `random4/` (study 10) and `wide4/` (study 11), JSON and a picture each |
| `videos/` | demo videos of studies 10 to 14, with `videos/README.md` |
| `skills/sweep.py` | the sweep skill: `sweep(x, y, direction, duration)`, `sweep_points(x0, y0, x1, y1)`, `sweep_between(start, end)`, `sweep_cylinder(name, direction, distance)`, `execute` |
| `studies/01_grasp_pull/` | grasp and pull-out over the floor, grasp offsets |
| `studies/02_sweep_height/` | lowest push height, slide or topple vs height and friction; `tilted_gripper_proposal.md` |
| `studies/03_sweep_factors/` | tilt vs direction, height, arm friction, speed, board friction |
| `studies/04_sweep_speed/` | tilt vs speed in fine steps, quarter-speed traces |
| `studies/05_sweep_skill/` | the sweep skill on a lone red: 5 spots, 7 directions, 3 lengths; refusals, distance, drift |
| `studies/06_entry_above/` | whether the level gripper fits between the cylinder tops and the top board (kinematic) |
| `studies/07_retrieval_check/` | the retrieval check against pick + pull in physics, red + 2 grays, 3 sets of 300 scenes |
| `studies/08_scenes/` | ten hand-made scenes L0 to L3 with hand-written solutions, run at μ 0.55, 0.4 and 0.7 |
| `studies/10_random_sweeps/` | 10 random blocked scenes (red + 3 grays), 500 random single sweeps each |
| `studies/11_wide_cylinders/` | gripper limit and size choice for wider, shorter cylinders; study 10 again at r 2.25 cm, 5 cm tall |
| `common/ngr.py` | the red's retrieval corridor (measured from the planned pick) and the grays blocking it; difficulty |
| `common/heuristic_sweep.py` | study 13's heuristic sweeps (push each blocker sideways out of the corridor) and random (start, end) sweeps |
| `common/sweep_methods.py` | study 13's random and heuristic single-sweep methods, run from a state (studies 13, 14) |
| `common/cbs.py` | Conflict-Based Search: where each gray goes so the corridor is clear |
| `common/push_from_path.py` | one gray's CBS path as sweeps |
| `common/imm4m.py` | the I-M4M-style planner, the "heuristic + sim check" method, and running a plan |
| `common/ph_groups.py` | 0-dim persistent homology of points by union-find: merge radii, persistent radii, groups |
| `common/ph_sweep.py` | the gripper width that sets h (measured), the group nearest the gripper and its box sweep |
| `common/ph_planner.py` | PHIA (blind, sim-checked) and PHIS, with optional fallback candidates and grouping off |
| `common/comparison.py` | earlier studies' rows on the same scenes, and the shared tables with 95% intervals |
| `common/group_cbs.py` | study 16's group CBS: blockers grouped by distance and CBS exit direction, a goal per group, one sweep per group |
| `common/combined_planner.py` | study 16's planner: group-CBS candidates, then PHIS + fallback's, breadth-first; first found or least robot time |
| `common/search_trials.py` | what studies 15 and 16 share: plans as JSON, a planner family's rows, robot time, group statistics, filming a plan |
| `tests/test_cbs.py` | CBS unit tests on abstract problems (no MuJoCo) |
| `tests/test_ph_groups.py` | persistent-homology unit tests (no MuJoCo) |
| `tests/test_group_cbs.py` | group-CBS unit tests: the grouping rule and the group's goal (no MuJoCo) |
| `studies/12_clutter_scaling/` | outcome rule v2 (studies 10 and 11 recounted); one random sweep against clutter, N = 3 to 10 |
| `studies/13_heuristic_vs_random/` | one heuristic sweep against one random sweep, (start, end), N = 2 to 5 |
| `studies/14_imm4m/` | the I-M4M-style planner (1 and 3 sweeps) against study 13's methods and the heuristic + sim check, N = 2 to 8 |
| `studies/15_ph/` | persistent homology (PHIA, PHIS) against study 14's methods; h options, fallbacks, the relaxed rule, an ablation |
| `studies/16_combined/` | the combined planner (group CBS, then PHIS + fallback) against studies 14 and 15, N = 2 to 8 and 10 |
| `videos/study12/` to `study16/` | demo videos of those studies (`videos/README.md`) |
| `studies/*/outputs/` | CSVs, PNGs, `summary.json` (the numbers quoted here), `config.json` (settings, versions) |

## 4. Definitions

**Grasp success**, checked at the end of `pick`, every condition required (`measures.grasp_conditions`):

1. the pick was not refused;
2. no failure during the pick (no arm-shelf contact, no topple, nothing off the board);
3. both jaws touch the red (`grasp.is_grasped`, the env's `held`);
4. the red's centre is within 1 cm of the jaw midpoint;
5. the red is lifted more than 5 mm above its resting height;
6. the red tilts less than 5°.

**Pull-out success** is the env's own: `info["is_success"]` after `pull`, which needs both jaws on the red, its centre
at least 2 cm in front of the board's front edge, tilt under 20°, all held for 5 consecutive frames, with no failure.
A run counts as a pull-out success only if it gets there, so it includes the grasp.

**Push outcome** (studies 02 to 05): slid (max tilt ≤ 5°), leaned (5° to 20°, stayed up), toppled (> 20°), or glitch
(section 21). Study 05 adds **jammed** against a wall, a failure: the arm touches a side wall, the back wall or the
top board, or pushes with more than 100 N while the red touches one.

## 5. Skills and parameters

Scene (generated `models/shelf_objects.xml`): board top 0.09 m above the base plane, front edge x = 0.30 m, back wall
0.48 m, side walls at y = ±0.16 m, opening 0.15 m. Cylinders r = 1.5 cm, 8 cm tall. The action box (the reset
region): x 0.355 to 0.46 m, y −0.14 to 0.14 m, with 5 mm tolerance.

A level gripper can only point along rays from the pan axis at (0.0388, 0), so every move runs in or out along the
ray through its target. The lines it moves on (jaw midpoint): standoff x = 0.27 (3 cm outside), aisle x = 0.32 (2 cm
inside), grasp height 0.13 (board + 4 cm), carry height 0.14 (board + 5 cm), push height 0.115 (board + 2.5 cm).

| skill | input | what it does |
|---|---|---|
| `pick` | xy | standoff → in along the ray to xy at grasp height, jaws open to 28 (43 mm gap), hold 3 frames → close to 10, hold 8 → rise 1 cm → back out to the aisle line, holding. Pick already draws the cylinder most of the way out. |
| `place` | xy | from the aisle point, sideways along the aisle line at carry height → in to xy → lower to grasp height, hold 3 → open to 28, hold 8 → out to the standoff |
| `push` | xy, heading | jaws closed (10), in along the ray at grasp height, drop to push height at the front edge → to xy → 5 cm along heading (one of 16) → back the same way to the standoff |
| `pull` | (none) | from the aisle point straight out along its ray at carry height to the standoff; the cylinder's centre ends 3 cm past the front edge |
| `look` | xy | go to the standoff on the ray through xy and stop (points the wrist camera) |

How a path is built (`side_primitives._trace`): waypoints joined by straight lines in tool space, level IK solved
every 4 mm along them, each solve seeded by the last; a solve must land within 2 mm and 2° of level, and a fallback
solve that jumps more than 20° on any joint is refused (another IK branch). IK plans against a fixed gripper value
(22 for pick, 19.4 while holding, 10 for push), because the jaw midpoint moves 65 mm over the gripper's range. The
joint path is then retimed so no joint moves more than 2° per 30 Hz frame. There is no path search: if a straight
segment fails IK or the collision check, the primitive is refused. Between primitives `bridge` backs out along the
current ray to the standoff line and slides along it; anything else is a joint-space ramp.

What the env checks:

- Before running (kinematic, every frame of the planned path): arm geoms against the shelf panels, legs and the
  table, with the shelf grown by 6 mm. **Cylinders are not checked, and neither is a held cylinder against the shelf.**
- While running (every physics substep): any arm geom touching the shelf or table ends the episode as a failure.
  Every frame: a cylinder tilted over 20° (toppled) or a cylinder off the board footprint (unless it is the red and
  held by both jaws) ends it too.
- "Holding" (required for `pull` and `place`) is the gripper joint: last command 11 or less and the joint reading
  11 or more. An empty close reads 10.
- After each primitive the last pose is held up to 60 frames to settle, with the checks running.

## 6. The code: `common/` modules and skills

Every study's settings sit at the top of its `run.py`; these are the shared pieces and their key parameters.

**`skills/sweep.py`**: the sweep skill (section 10). `sweep(env, x, y, direction_rad, duration_s)`,
`sweep_points(env, x0, y0, x1, y1)` (kept as is for studies 05 and 08), **`sweep_between(env, start_xy, end_xy)`**
(through `sweep`; duration = length / contact speed), `sweep_cylinder(env, name, direction, distance)` (plans from
the cylinder's pose), `execute(env, plan)`, `toward_robot(direction)`. A `SweepPlan` carries start, end, direction,
length, height, the 30 Hz trajectory, or `refused` with a reason. Constants: `NORMAL_TOOL_SPEED_M_S` 0.060,
`CONTACT_SPEED_FRACTION` 1/3 (`CONTACT_SPEED_M_S` 0.020), `SWEEP_HEIGHTS_M` (0.023 to 0.026, lowest that passes),
`SLOW_LEAD_M` 0.01, `TOWARD_ROBOT_HALF_ANGLE_DEG` 22.5.

**`common/shelf_env.py`**: `SingleRedShelf` (the repo's `ShelfPrimitiveEnv` with only the red in the task, contacts
read every physics substep into a `RunLog`), `RedAndGraysShelf` (stands the red and named grays: `reset_scene`;
since 2026-11-25 it applies the scene's friction and density after the grays join the task, and since 2026-11-29 it
restores stock friction, mass and inertia on every cylinder not in the scene, section 20 items 4 and 7),
`push_start_back_distance` (how far behind a cylinder a push must start so no arm geom comes within
`PUSH_START_GAP_M` 5 mm of it on the way in; bisection over 6 cm), `run_push` (studies 02 to 04).

**`common/measures.py`**: grasp conditions, tilt outcome, contacts, clearance; `is_glitch` (rule v1: arm-cylinder
force over 100 N, 1000 N while the jaws squeeze, or a cylinder over 1 m/s), `is_blowup` (rule v2: any contact over
1000 N or any cylinder over 5 m/s), `is_wall_jam` (the arm on a wall or the top board, or over 100 N while the red
touches one).

**`common/retrieval_check.py`**: `can_retrieve(env, mode)` with modes `exact` (simulate pick + pull, state put back;
what studies 10 to 14 use), `hybrid` and `kinematic` (section 11); `min_gray_clearance`, `pick_approach_poses` (the
planned pick posed frame by frame), `pick_and_pull`, `simulation_copy` (a context manager that restores MjData and
the env's bookkeeping exactly). Margins: `ARM_GRAY_MARGIN_M` 5 mm, `HELD_RED_GRAY_MARGIN_M` 5 mm,
`HELD_RED_SHELF_MARGIN_M` 3 mm; hybrid cutoffs `HYBRID_CLEAR_M` −5 mm, `HYBRID_DEEP_M` −33 mm. `snapshot(env)` / `restore(env, saved)`: the same exact save and
restore as a value (breadth-first search keeps one per state).

**`common/scenes.py`**: scenes as JSON (`scenes/`), `place_scene` (cylinders at least `MIN_SURFACE_GAP_M` 5 mm apart;
settling may move one at most 2 mm and tilt it 2°), study 01's graspable zone.

**`common/cylinder_size.py`**: `use(CylinderSize(r, h))` before building an env changes the cylinders and everything
that depends on their size (grasp and carry heights, side opening, gripper values) without changing repo files.

**`common/random_sweeps.py`**: `Settings`; `draw_candidate` (the red uniform inside the graspable zone, grays
uniform, 5 mm apart); **`draw_blocked_scene(settings, env, scene_index, max_attempts)`** (seed [study_seed, N, scene,
attempt]; kept when it stands and the exact check says no; studies 13 and 14 share scenes through it);
`sample_sweep` and `run_trial` (studies 10 to 12's random sweep), `classify` (rule v1), **`classify_v2`** (rule v2),
`wilson` (95% interval).

**`common/runner.py`**: `run_parallel` (process pool, one env per worker), `write_csv`, `read_csv`, `typed` (a CSV
row back to numbers, booleans and text; a one-number list like "0" comes back as the number 0, so test for None, not
falsiness), `save_config`, `note_rerun` (a re-analysis adds its command to `config.json` instead of replacing it). **`common/plotting.py`**: colours, shelf outline, maps.

**`common/sweep_videos.py`**: `RecordingShelf` (stores qpos every 30 Hz frame; rendered afterwards, so recording
never touches the physics), `Replay` (with `strokes` for several sweeps, drawn during phases "sweep 1", "sweep 2",
...), `compose` (layouts `top+wrist`, `front+wrist`, `board`), `write_mp4`, `side_by_side`.

**`common/ngr.py`**: the red's retrieval corridor. `retrieval_corridor(env)` poses the planned pick frame by frame
(gripper open, moving in) and bounds every part of an arm geom between the board and the cylinder tops, over the
floor, in coordinates along the ray through the red (s) and across it (l), plus `CORRIDOR_MARGIN_M` 5 mm each side.
For r 2.25 cm cylinders it is about 41.5 mm to the right of the ray, 50 mm to its left, and reaches 6.4 mm past the
red's centre. Returns None if the pick's IK fails. `blockers(env, corridor)`: grays whose disc overlaps it, nearest
the front first. `difficulty(n)`: none 0, easy 1, medium 2, hard more than 2 blockers.

**`common/heuristic_sweep.py`**: study 13's heuristic. For each blocker, a push to the left and to the right,
perpendicular to the corridor: start behind the blocker at `push_start_back_distance`, travel so it ends
`EDGE_PAST_M` 3 cm past the corridor's edge; two blockers within `ALIGN_TOLERANCE_RADII` 1 radius along the corridor
also get one sweep through both. Each aimed sweep gives `NOISY_COPIES` 10 candidates with Gaussian noise
`NOISE_SIGMA_M` 2.5 cm per axis on start and end; candidates with a point off the reachable floor (the board inset
`FLOOR_INSET_M` 2 cm from the side and back walls) are dropped; the rest are ranked by a geometric carry prediction
(`rank_key` = pushes the red, pushes a gray off the floor, corridor overlap left; `CARRY_EXTRA_M` 1 cm).
`random_points`: start and end uniform on the reachable floor, `LENGTH_RANGE_M` 2 to 12 cm, not toward the robot.

**`common/sweep_methods.py`**: study 13's two methods as code both studies run: `run_method(env, "random" |
"heuristic", corridor, blockers, rng)` (the first executable stroke, refused ones replaced, `MAX_SWEEP_ATTEMPTS` 200
for random; then rule v2; then pick + pull), `method_rng(study_seed, N, scene, method)` (seed [study_seed, 2, N,
scene, method index]).

**`common/cbs.py`**: Conflict-Based Search. Agents: the grays on the board, discs of their radius, each on its own
`GRID_M` 1 cm lattice anchored at its true centre. Free cells: the disc wholly on the board, `WALL_GAP_M` 5 mm from
side and back walls, `RED_GAP_M` 5 mm from the red (an obstacle). Moves: 4-connected + wait, unit time; I-M4M blocks
the move toward the robot. Goal for every agent: any cell whose disc is clear of the corridor (so grays already out
of the way stay, cost 0, unless they must move). Low level: space-time A*, ties broken by fewest conflicts with the
other agents. High level: constraint tree, cheapest first, split on the earliest overlap (same step or half step)
with exact-cell vertex or edge constraints, and target reasoning when one agent has already stopped (it must not stop
there by t, or the other keeps its disc clear from t on), which cut a test case from 5598 tree nodes to 26. E-M4M:
`failed_goals` adds `FAILED_GOAL_PENALTY_STEPS` 20 per failed goal within `FAILED_GOAL_RADIUS_M` 2 cm. Limits:
`MAX_CT_NODES` 400, `MAX_LOW_LEVEL_EXPANSIONS` 60000, `HORIZON_EXTRA_STEPS` 80. `shelf_problem(env, corridor,
failed_goals, forbid_toward_robot)` builds the problem from the current state; `solve(problem)` returns paths or None.

**`common/push_from_path.py`**: `path_sweeps(env, problem, name, path)` turns one gray's CBS path into sweeps:
waits dropped, corners kept, shortcuts taken where the straight line stays free and `2r` from the other grays
(checked every `SHORTCUT_STEP_M` 5 mm); each straight segment a → b is one sweep starting
`push_start_back_distance` behind a, ending where the cylinder's centre would reach b, plus `OVERSHOOT_M` 3 cm on the
last segment. A sweep off the reachable floor, toward the robot or without a start distance is dropped with all
later ones.

**`common/imm4m.py`**: `plan(env, max_sweeps, max_simulations, time_budget_s=None, start_blocked)`: depth-first
search over states; at each, the exact retrieval check, then CBS, then the first sweep of each mover's path as a
candidate (earliest mover first), each simulated (`simulation_copy`) and kept if valid: rule v2 reports nothing, the
arm never touched the red, the red moved less than `RED_MOVED_LIMIT_M` 5 mm. `REPLANS_PER_STATE` 1 more CBS run with
failed goals penalised; `CANDIDATE_KEY_MM` 1 to skip repeats. Budget: simulations (sweeps plus retrieval checks), so
results don't depend on machine load. `first_valid(env, steps, max_simulations)`: the same validity rules on a given
ranked list ("heuristic + sim check"). `execute_plan(env, steps)`: runs the sweeps, then pick + pull, with rule v2.
Since study 15: `rule` "strict" (the rules above) or "relaxed" (a sweep that touched or moved the red is still valid
if the red stayed upright and the exact check then says it can come out; `Result.relaxed_accepted` counts them);
`plan_budgets(env, budgets, ...)` gives several sweep budgets from one search (a `RootMemo` replays the shared
root-level work with the same budget checks, so each result equals a separate run's); `simulate_step` and
`goal_test` are public for other planners. `sweep_methods.checked_heuristic` runs "heuristic + sim check".

**`common/ph_groups.py`**: 0-dim persistent homology by single linkage with union-find (Ripser's deaths). "Radius" is
the centre-to-centre distance. `merge_radii`, `persistent_radii(points, min_radius_m, persistence_m)` (group count
constant for at least `PERSISTENCE_M` ν = 1.5 cm; intervals clipped to start at h), `groups_at`, `min_radius_m` (h =
`GRIPPER_WIDTH_FACTOR` 1.1 × gripper width + 2r), `singletons` (radius 0, for the ablation).

**`common/ph_sweep.py`**: `gripper_width_m(env, mode)` measured across the ray at cylinder height over a reference
sweep (call it on a placed scene): "jaw tips" (points within `JAW_TIP_DEPTH_M` 1 cm of the frontmost, 35.4 mm, h =
83.9 mm) or "gripper" (jaws plus gripper body, 66.2 mm, h = 117.8 mm). `closest_group`, `group_box` (corridor-frame
box, discs included), `preferred_side` (nearer corridor edge; a tie within `SIDE_TIE_M` 1 mm goes to more free
floor), `box_sweep` (line at the deepest member's s, start behind the trailing edge at the farthest member's push
start distance, end with the trailing member r + `OVERSHOOT_M` 3 cm past the edge; dropped off the reachable floor,
toward the robot, without a start distance or refused).

**`common/ph_planner.py`**: `candidates(env, h, result, fallback, grouping)`: per persistent radius ≥ h, the nearest
group's box sweep; with fallback, then each pushed to the other side, then the nearest group at each radius below h,
both sides; without grouping, the nearest blocker alone, both sides. `phia_blind`, `phia_checked`, `phis` and
`phis_budgets` (breadth-first, each budget's Result taken after its depth). `describe` gives the start's homology.

**`common/comparison.py`**: `scene_seeds`, `earlier_trials` (an earlier study's rows on the same scenes, with seed
mismatches counted), `tables` and `markdown` (by N and difficulty, Wilson 95% intervals).

**`tests/test_cbs.py`**: 4 tests (two blockers leaving to opposite sides at optimal cost, an outside gray moving only
when it must, three agents around an obstacle, the E-M4M penalty choosing another goal); all pass.
**`tests/test_ph_groups.py`**: 7 tests (merge radii, groups, ν, the h clip, single and empty, the triangle and h
rule, singletons); all pass.

**`common/group_cbs.py`**: `candidates(env, result)`: CBS (`cbs.shelf_problem`, nothing toward the robot) on the
single grays gives each corridor blocker an exit heading (start to path end); `group_blockers` joins blockers at most
h = 83.9 mm apart whose headings differ by at most `GROUP_ANGLE_TOLERANCE_DEG` 30°; groups nearest the gripper first.
Each group is planned alone, `group_problem`: one agent for the centroid, free where every member's disc is free,
goal where every member is out of the corridor and `GOAL_GAP_M` 5 mm clear of earlier groups' goals (other grays
don't count). `group_sweep` makes one straight sweep from behind the group to the goal plus 3 cm, as a `CbsGroupStep`.
Counts `cbs_calls`, `cbs_failures` and dropped sweeps (`dropped["group cbs: ..."]`) on the Result.

**`common/combined_planner.py`**: `plan_budgets(env, budgets, max_sims, h, rule, group_cbs_first, first_found)`:
`breadth_first` is `ph_planner.phis_budgets`'s loop with the candidates (group CBS's, then `ph_planner.candidates`
with fallbacks) and the stop as parameters. `first_found=True` (rule B) stops at the first retrievable result;
`False` (rule A) simulates the whole deciding depth and keeps the least robot time.

**`common/search_trials.py`**: moved out of study 15's `run.py` (its tiny test reproduced 180 of 180 rows after the
move). `plan_json` / `steps_from_json` (also `CbsGroupStep`), `result_row`, `run_families` (each planner family once
for all budgets, rows reused where given), `robot_time_s` (the executed sweeps' 30 Hz trajectories, replayed),
`numbers`, `group_stats`, `tally`, `film`.

**`tests/test_group_cbs.py`**: 6 tests (joining, opposite exits, angle wrap and limit, distance limit and no
heading, chains, the group's goal); all pass.

## 7. Grasp and pull-out (study 01)

Outputs: `studies/01_grasp_pull/outputs/` (summary.json, heatmap_runs.csv, offsets_runs.csv, single_record.json).

- **Pick does most of the extraction.** At the centre, pick moves the red from x = 0.4075 to 0.3205 m (87 mm) and
  pull moves it the last 47 mm to 0.2739 m. Pick 163 frames, pull 32, max tilt 1.67°.
- **Where it works.** Over every 1 cm cell where a cylinder fits on the board (480 cells, 5 physics draws each,
  2400 runs), grasp and pull-out succeed in 396 cells (82%) at 100% and fail in the other 84 at 0%. No cell is
  partial: friction and density never changed an outcome. Pull-out works for y from −0.115 to +0.125 m at every
  depth, and only to +0.085 m in the back row (x = 0.465).
- **How it fails.** Every failure is a refusal before the arm moves: path would hit the right wall (225 runs), left
  wall (150), IK (30), back wall (15). The right side needs more room than the left because the moving jaw opens to
  the robot's right.
- **The env's action box contains unreachable cells.** 296 of its 360 cells work; the other 64 are refused (of its
  1800 runs: right wall 165, left wall 110, IK 30, back wall 15). Reset keeps the red only 3 cm from a side wall, so
  a red there needs a push before a pick.
- **Successful grasps are well inside the thresholds**: red centre 0.3 to 3.7 mm from the jaw midpoint (limit 10),
  pick tilt at most 1.87° (limit 5). Lift is the closest: commanded 10 mm, measured 9.9 mm at the front row and
  6.5 mm at the back (lowest single run 6.0 mm; limit 5).
- **Grasp accuracy.** Grasp point offset from the true axis (56 runs): 47 pulled out. Back (away from the robot) never
  failed up to 20 mm; front and right fail from 10 mm; left at 20 mm.
- **The only pull failures follow a bad grasp the env calls "holding".** In 2400 runs no grasp succeeded and then the
  pull failed. At 10 mm front or right the gripper joint reads 14.25 and 15.34 (11 or more counts as holding) without
  both jaws on the red; the env allows the pull and the red is dragged off the board.

**Recommendation: two skills in execution, one check in planning.** Keep `pick` and `pull` as separate skills,
because the grasp is reused on gray cylinders (pick then place) where pulling would be a failure. For the planner,
use one combined test, "graspable and pullable from here": reach, wall clearance and axis accuracy decide both, and
the pull added no failures of its own. Gate `pull` on both jaws touching the red (`grasp.is_grasped`), not on the
gripper reading, which passed the two bad grasps above.

## 8. Push height (study 02)

Outputs: `studies/02_sweep_height/outputs/` (reach.csv, slide_topple_runs.csv, summary.json).

- **How low the level gripper can push.** The env's path check allows 22 to 24 mm above the board at every start and
  heading tested (today's push height is 25 mm). Level IK solves down to 5 mm; the limit is clearance: the gripper
  body (wrist-roll housing) at 6.3 to 6.8 mm near the front and the forearm at 6.3 to 6.5 mm on deep pushes. In the
  dynamic runs the arm touched the board in all 15 runs at 1.75 cm and in none at 2.0 cm.
- **h < r/μ doesn't separate slide from topple here.** 120 pushes (8 heights, 5 frictions, 3 directions; 1 glitch
  excluded): with first contact below r/μ, 20 slid, 43 leaned and 6 toppled; above it, 5 slid, 38 leaned and 7
  toppled.
- **Direction matters.** Away from the robot: 1 slid, 31 leaned, 8 toppled. Left: 9 / 27 / 3. Right: 15 / 23 / 2.
  Away and right pushes hit with the jaw; left pushes hit with the gripper body.
- `studies/02_sweep_height/tilted_gripper_proposal.md`: what tilting the gripper down for a lower sweep would take
  (not built), with the files and functions it touches.

## 9. What reduces tilt (studies 03 and 04)

Outputs: `studies/03_sweep_factors/outputs/summary.json`, `studies/04_sweep_speed/outputs/summary.json` and
sweep_cells.csv. Repeated runs with the push start jittered up to 1 mm; glitches excluded.

| factor (study 03, 750 runs) | mean max tilt, topple rate |
|---|---|
| direction | away 14.2°, 26%; left 7.3°, 8%; right 7.8°, 9% |
| height 2.25 → 3.0 cm | 11.2°, 21% → 9.3°, 16% (2.5 cm 9.9°, 2.75 cm 8.9°) |
| cylinder-board friction 0.4 → 0.7 | 6.8°, 3% → 13.7°, 31% |
| arm friction set to the cylinder's μ (normally 1.0) | away 14.2° → 8.0° and 26% → 3%; left 7.3° → 7.0°; right 7.8° → 7.2° |
| speed at 2.5 cm, full / half / quarter | away 13.9° / 7.4° / 1.0°; left 7.1° / 3.4° / 0.9°; right 8.8° / 3.6° / 0.8° |

Speed in finer steps (study 04, 288 runs at 2.5 cm, μ 0.55 and 0.7):

| speed | toppled runs | worst cell mean tilt | worst single run | robot time per push |
|---|---|---|---|---|
| 0.25 | 0 | 1.67° | 3.11° | 24.5 s |
| 0.33 | 0 | 5.15° | 6.22° | 18.9 s |
| 0.5 | 0 | 9.15° | 13.62° | 12.8 s |
| 0.67 | 6 | 16.71° | 27.53° | 9.3 s |
| 0.75 | 2 | 12.89° | 22.08° | 8.8 s |
| 1.0 | 6 | 16.59° | 29.32° | 6.6 s |

- **Speed matters most.** The push is an impact: the trajectory runs at the 2°/frame joint cap throughout, the
  median non-glitch push touches the cylinder for 30 physics substeps (50 ms) and sends it off at a median 0.23 m/s.
  No topples at half speed or slower; at 1/3 speed every cell's mean tilt is at most 5.15°.
- **Arm friction comes second**, mostly for pushes away; height matters least in the range the gripper allows.
- The robot times slow the whole primitive, so they overstate the cost of slowing only the stroke.

## 10. The sweep skill and its limits (studies 05 and 06)

Outputs: `studies/05_sweep_skill/outputs/` (summary.json, sweep_runs.csv, toward_robot_runs.csv),
`studies/06_entry_above/outputs/summary.json`.

**The skill** (`skills/sweep.py`). The push's route with the jaws closed and the gripper level, slowed to 1/3 speed
(0.020 m/s at the jaws) only over the stroke and the last 1 cm before it; the drop, approach, retrace and exit run at
normal speed. Height: the lowest of 23 to 26 mm that passes the env's path check (23 mm in 246 executed runs, 24 mm in
128). Two forms that give identical trajectories: `sweep(x, y, direction, duration)` (length = 0.020 m/s × duration)
and `sweep_points(x0, y0, x1, y1)`. It reuses the repo's level IK, retiming, bridge and path check, and refuses with
a reason. Robot time: 8.2 s for 3 cm, 9.7 s for 6 cm, 11.9 s for 10 cm.

**Directions.**

- **Supported: 0°, 45°, 90°, 135°, 225°, 270°, 315°** (0° = away from the robot, 90° = robot's left).
- **Not supported: toward the robot (within 22.5° of 180°)**, refused by default. The route enters low at the front
  edge, so it passes through the cylinder to get behind it: of 18 executed 180° sweeps (all from the front spot), 15
  toppled and 3 leaned.
- **Entering above the cylinders is not possible** with the level gripper (study 06). There are 70 mm between the
  cylinder tops (80 mm) and the top board's underside (150 mm), but the level arm is 95.4 to 108.5 mm tall over the
  board, because the wrist camera mount stands 79.7 to 80.6 mm above the jaw midpoint. Level IK is not the limit: it
  solves at 400 to 470 of 480 targets at every height from 80 to 150 mm.

**Outcomes** (630 runs: 5 spots × 7 directions × 3, 6, 10 cm × μ 0.55, 0.7 × 3 repeats): 374 executed, 256 refused.
Executed: 312 slid, 21 leaned, 1 toppled, 29 jammed, 11 glitches.

- **Jams against the back wall are the main failure**: 29, all with the red pinned against the back wall, 101 to
  1404 N; 4 ended with the arm on the top board. Mostly the back spot (0°, 45°, 270°, 315°) and the centre at 45°.
  The skill does not check where the red will end up, so a planner must keep sweeps from ending at the back wall.
- **Topples outside jams: 1** of 333 clean runs (centre, 315°, 10 cm, μ 0.55).

**Refusals** (256): IK 72, end off the board 66, start off the board 36, path check left wall 36, right wall 36, back
wall 10. By spot (of 126 each): centre 6, near left wall 90, near right wall 90, front 0, back 70. Near the side walls
the sweep is refused almost three times in four; it is never refused at the front.

**Distance and drift** (clean runs; ratio = movement along the direction / intended, drift positive to the left of
the direction):

| direction | distance ratio, median | sideways drift, median |
|---|---|---|
| 0° away | 0.938 | 1.4 mm |
| 45° | 0.75 | −9.3 mm |
| 90° left | 0.849 | −8.9 mm |
| 135° | 0.315 | −16.0 mm |
| 225° | 0.538 | 9.4 mm |
| 270° right | 0.821 | 9.9 mm |
| 315° | 0.706 | 13.7 mm |

The drift is always away from the robot (+x), and it grows with length (315°: 7.35, 14.3, 26.65 mm medians at 3, 6,
10 cm). Away sweeps are accurate; sideways ones fall 15 to 18% short; diagonals toward the robot (135°, 225°) barely
move the red toward the robot at all. A planner should model a sweep's result as "mostly along the direction, short,
and bent away from the robot", not as an exact displacement.

## 11. Can the red be retrieved now? (study 07)

Outputs: `studies/07_retrieval_check/outputs/` (margin_table.csv, failed_otherwise.csv), `outputs/hybrid_test/` and
`outputs/exact_test/` (summary.json, scenes.csv). `common/shelf_env.RedAndGraysShelf` stands the red and named grays
where the caller says.

**The check**, `can_retrieve(env, mode) -> (bool, reason)`, from full state, for the repo's pick then pull on the red:

- `"hybrid"` (the default, for search). First the refusals the env itself would make: the red outside the action box,
  level IK failing, the env's 6 mm path check against the shelf and table, the held red within 3 mm of a wall. Then
  the plan's smallest distance from the arm or held red to any gray decides: −5 mm or more (overlap under 5 mm) is
  yes; an overlap over 33 mm is no; in between it runs pick + pull in physics from the current state, puts the state
  back exactly, and returns what happened.
- `"exact"`: always simulates; for verifying scenes.
- `"kinematic"`: no physics; the arm and held red must stay 5 mm from every gray.

**Why not purely kinematic.** On 300 scenes (red + 2 grays; in 45% of draws a gray goes in the gripper's approach
corridor, in 25% right beside the red) the kinematic check never said yes to a failure but refused 86 of the 148 real successes: pick + pull
shove a gray aside and still succeed with planned overlaps down to 27 mm, while every gray that toppled or left the
shelf had an overlap of at least 7.9 mm. No single margin separates the two.

**How the thresholds were set and tested.** The cutoffs (fast yes at −5 mm or more, fast no below −33 mm) came from
a table of false yes and missed successes per threshold on one set of 300 scenes (seed 7; `margin_table.csv`). Each
set below is 300 new scenes drawn the same way; the hybrid runs (each 2×2 is yes succeeded / yes failed / no
succeeded / no failed):

| set | fast-no cutoff | hybrid 2×2 | wrong fast yes | wrong fast no | simulated |
|---|---|---|---|---|---|
| tuning (seed 7) | −25 mm | 147 / 0 / 1 / 152 | 0 of 89 | 1 of 67 | 121 |
| held-out (seed 70) | −25 mm | 132 / 0 / 8 / 160 | 0 of 76 | 8 of 84 | 119 |
| test (seed 700) | −33 mm | 142 / 0 / 0 / 158 | 0 of 78 | 0 of 35 | 164 |

On the held-out set successes had overlaps up to 35.2 mm, so the fast-no cutoff moved from 25 to 33 mm before the
test set, which was used for nothing else. On the test set, hybrid against exact:

| mode | yes, succeeded | yes, failed | no, succeeded | no, failed | time per check, mean (10 workers) | one process, mean |
|---|---|---|---|---|---|---|
| hybrid | 142 | 0 | 0 | 158 | 884.0 ms | 525.4 ms |
| exact | 142 | 0 | 0 | 158 | 1104.3 ms | 839.3 ms |

Hybrid answered 78 fast yes, 35 fast no and 23 exact refusals, all right, and simulated 164. Its fast answers take
about 0.2 s, a simulation about 1.4 s, so it saves only about a fifth of the time while 164 of 300 scenes need one.

**Other failures** (seed 7, 26 of 300): 23 refused by the path check with the red 5.3 to 22.3 mm from a side wall
(study 01's wall band; nothing to do with the grays), and 3 where the shoved gray moved the red 18.7 to 21.3 mm before
the jaws closed, so they closed on nothing and pull was refused.

**Caveats.** One friction (0.55) and density, two grays, 300 scenes per set. The simulated answers are exact here
because the "real" run is the same simulator from the same state; with uncertain friction or poses, or on the real
arm, they are predictions.

## 12. Hand-made scenes (study 08)

Outputs: `studies/08_scenes/outputs/` (table.csv, solutions.csv, gallery.png, images/); scenes in `scenes/`.

Ten scenes of the red and two grays, from easy to hard, each with a hand-written solution: sweeps with
`sweep_cylinder` (planned from the cylinder's pose at the time), then pick + pull. For each, `can_retrieve` in exact
mode must say no at the start (it did, in every scene but L0, as intended), then the solution runs in physics at
μ 0.55, 0.4 and 0.7.

**These solutions are hand-designed and the layouts were tuned at μ 0.55 until the solutions worked there (L2b_order's
layout was picked among three tried at all three frictions). So the table shows that the scenes are solvable with
these skills, not how reliably: one run per scene and friction, at positions chosen to work.**

| scene | needs | μ 0.55 | μ 0.4 | μ 0.7 |
|---|---|---|---|---|
| L0_open | retrieve | works | works | works |
| L1_front | 1 sweep + retrieve | works | works | works |
| L1_front_offset | 1 sweep + retrieve | works | works | works |
| L1b_right_wall | sweep the red off the right wall | refused | refused | refused |
| L2_two_in_line | 2 sweeps + retrieve | works | works | works |
| L2_side_by_side | 1 long sweep + retrieve | works | gray toppled | gray toppled |
| L2b_order | 2 sweeps in order + retrieve | works | works | works |
| L2b_wall_order | 2 sweeps in order + retrieve | works | works | gray toppled (flagged as a glitch) |
| L3_right_wall | 1 sweep + retrieve | works | works | works |
| L3_left_wall_two | 2 sweeps + retrieve | works | works | works |

**Findings.**

- **Order matters only through physics.** The sweep skill checks the shelf, not other cylinders, so it never refuses
  a sweep because of one. In L2b_order (gray B at the front edge, on the gripper's way to gray A) the reversed order
  knocks B over at μ 0.4 and 0.7 but works at 0.55; in L2b_wall_order the reversed order works at all three, because
  the arm shoves B aside.
- **L1b is unsolvable with the current skills.** Where the red is too near the right wall to retrieve (y −0.125 m
  here), no sweep moving it off the wall plans: at 90° the start is off the board, at 45° the path check refuses. Any
  cylinder can be swept away from the right wall only from about y ≥ −0.09 m, and from the left wall only from about
  y ≤ +0.09 m, because the sweep starts between the cylinder and the wall.
- **One long sweep for two grays is fragile.** Pushing both side-by-side grays with one 10 cm sweep worked at μ 0.55
  and toppled a gray at 0.4 and 0.7.

## 13. One random sweep (study 10)

Outputs: `studies/10_random_sweeps/outputs/` (summary.json, scene_table.csv, by_cylinder.csv, trials.csv,
sweeps/*.png); scenes in `scenes/random4/`; videos in `videos/study10/`.

Dhruv's question: in a random scene where the red can't be retrieved, how often does one random but sensible sweep
make it retrievable? 10 scenes, drawn with fixed seeds and not tuned: the red in study 01's graspable zone (inside the
env's action box), 3 grays anywhere on the board, kept only if `can_retrieve(mode="exact")` says no (10 of 24
candidates). 500 trials per scene from the same settled start, friction 0.55: one of the 4 cylinders at random, a
direction within ±157.5° of straight away from the robot, a stroke of 2 to 12 cm (the jaw's travel from the skill's
start, 5 mm short of the cylinder, moved up to ±1 cm sideways and 0 to 1 cm back). A sweep refused before moving is
redrawn and counted; then jammed, glitch, toppled, off the board, or the exact check decides.

- **27.1% of trials made the red retrievable** (1315 of 4860 non-glitch; 95% interval 25.8 to 28.3%). Still blocked
  55.6%, toppled 10.6%, jammed 6.0%, gray off the board 0.7%; 140 glitches excluded (recounted with rule v2 in
  section 15: toppled 11.8%). 45% of
  sampled sweeps were refused before moving.
- **Which cylinder matters most.** In every scene exactly one gray gives 42 to 79% success; the other two give 0 to
  22% (both 0 in 5 scenes). Sweeping the red gives 15 to 58%.
- **Longer strokes help**: 19% at 2 to 5 cm, 28% at 5 to 8 cm, 36% at 8 to 12 cm, with more topples and jams.
- **Progress** (the plan's gap to the nearest gray, after minus before) tracks success: successes +27.9 mm mean, still
  blocked +4.3 mm. **The "after" gap was measured with a bug (section 20, item 6); these numbers are not reliable.**

## 14. Wider, shorter cylinders (study 11)

Outputs: `studies/11_wide_cylinders/outputs/` (gripper_table.csv, size_table.csv, reach.png, check_summary.json,
summary.json, comparison.csv, comparison.png, glitch_summary*.json); scenes in `scenes/wide4/`; videos in
`videos/study11/`.

Dhruv's simplification: make the cylinders wide and short enough that sweeps never topple them, redo the random
sweeps, then raise the difficulty slowly. The size is changed in our code only (`common/cylinder_size.py`): the
model's cylinders, grasp height (half the height), carry height (+1 cm), side opening (diameter + 13 mm) and the
gripper values IK plans with.

- **Gripper limit.** Pick + pull worked in 30 of 30 runs for every radius from 1.5 to 4 cm (5 cm tall; centre, near
  each wall, front; μ 0.4 and 0.7), so the limit is above 4 cm.
- **Size chosen: radius 2.25 cm, 5 cm tall, grasped 2.5 cm up.** On a lone cylinder (126 sweeps: 7 directions, 3, 6
  and 10 cm, μ 0.4 and 0.7, 3 repeats) it had no topple and a largest tilt of 2.9° (jammed runs included). Radius 2 cm
  still toppled or tilted past 5°; 4 cm tall can't be grasped at half its height (the path check refuses picks 2 cm
  above the board); 2.25 cm at 6 cm tall tilted 12.1° while jammed.
- **Regression.** Pick + pull works at 60 of 70 grid points in the action box (64 for the repo's size; the wider
  cylinder also loses the column by the left wall). The hybrid retrieval check agrees with physics in 47 of 50 random
  scenes with no false yes; its 3 misses are fast no's at 33 to 40 mm of planned overlap, a cutoff set on 3 cm
  cylinders.

**Study 10 against study 11** (5000 trials each; rates of non-glitch trials unless marked; 95% intervals):

| outcome | study 10 (r 1.5 cm, 8 cm tall) | study 11 (r 2.25 cm, 5 cm tall) |
|---|---|---|
| success | 27.1% (25.8 to 28.3) | 20.5% (19.3 to 21.6) |
| still blocked | 55.6% | 70.5% |
| toppled, as reported (rule v1) | 10.6% (9.7 to 11.5) | 0.55% (0.4 to 0.8) |
| **toppled, recounted with rule v2 (section 15)** | **11.8% (10.9 to 12.7)** | **4.7% (4.1 to 5.3)** |
| success, rule v2 | 27.0% (25.8 to 28.3) | 19.7% (18.6 to 20.9) |
| glitch, rule v2 (of all 5000) | 2.5% | 0.6% |
| jammed | 6.0% (5.4 to 6.7) | 8.3% (7.5 to 9.1) |
| gray left the board | 0.74% | 0.17% |
| glitch-flagged (of all 5000) | 2.8% | 5.8% |
| refused before moving | 45.0% | 32.1% |
| mean progress (unreliable, section 20 item 6) | 12.0 mm | 7.3 mm |

- **Topples fall to about 40% (11.8% to 4.7% under rule v2), not to zero.** A lone cylinder never toppled, but in clutter a swept cylinder
  pushes or pinches a neighbour, which falls (the fastest cylinder was the swept one in only 88 of the 291 glitch
  replays).
- **Success falls**, because 4.5 cm cylinders crowd the same board: the plan's starting overlap with the nearest gray
  is 31 to 49 mm against 16 to 38 mm in study 10, and 70.5% of sweeps leave the red still blocked.
- The patterns of study 10 hold: one key gray per scene (40 to 75% in 8 of 10 scenes), the red 28.7%, longer strokes
  better (14.5%, 19.3%, 27.6%).

Videos (`videos/README.md`): study 10 front | wrist; study 11 top-down with the sweep drawn | wrist, 3 successes and
3 failures each.

## 15. Success against clutter (study 12)

Outputs: `studies/12_clutter_scaling/outputs/` (reclassify_table.csv, reclassify_summary.json, reclassify_replays.csv,
trials.csv, per_n_table.csv, summary.json, success_vs_n.png, outcomes_vs_n.png, examples/). Details:
`studies/12_clutter_scaling/README.md`. Ran after the friction-order fix.

Dhruv's question: with study 11's wide cylinders, how does the chance that one random sweep frees the red change as
the board fills, from 3 to 10 cylinders (the red included)?

**Step 0, outcome rule v2** (`random_sweeps.classify_v2`), in this order: glitch only for a solver blow-up (any
contact over 1000 N or any cylinder over 5 m/s, `measures.is_blowup`); toppled (any cylinder past 20°); jammed against
a wall; gray off the board; red off, arm hit the shelf; else the exact check says success or still blocked. No
arm-force limit for topples. Every study 10 and 11 trial v2 could move was replayed with its seed (1899 replays) and
reclassified; v2 moved none of 100 sampled successes or still-blocked trials per study. Corrected counts (rates of
non-glitch trials):

| outcome | study 10, v1 | study 10, v2 | study 11, v1 | study 11, v2 |
|---|---|---|---|---|
| success | 27.1% | 27.0% | 20.5% | 19.7% |
| still blocked | 55.6% | 55.5% | 70.5% | 67.7% |
| toppled | 10.6% | 11.8% | 0.5% | 4.7% |
| jammed | 6.0% | 5.0% | 8.3% | 7.2% |
| gray left the board | 0.7% | 0.7% | 0.2% | 0.2% |
| arm hit the shelf | 0 | 0 | 2 trials | 0.6% |
| glitch (of all 5000) | 2.8% | 2.5% | 5.8% | 0.6% |

63 of study 10's 981 replays did not reproduce (its scene random4_0000 ran partly with the friction bug) and keep
their saved outcome.

**Steps 1 and 2.** N = 3 to 10, 500 trials per N, each trial its own random scene (seed [12, N, trial, attempt]): the
red in study 11's graspable zone inside the action box, grays anywhere, kept only if the exact check says the red is
blocked (up to 50 attempts; none hit the limit). Then one random sweep, sampled as in studies 10 and 11, classified by
rule v2. 4000 trials in 6672 s on 10 workers.

| N | already solvable draws | success (95% interval) | swept the red | swept a gray | toppled | jammed | arm hit shelf | glitch | refused |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 79.5% | 27.8% (24.1 to 31.9) | 29.0% | 27.3% | 1.8% | 6.4% | 0 | 0 | 0.34 |
| 4 | 69.5% | 24.0% (20.5 to 28.0) | 28.8% | 22.8% | 4.6% | 7.4% | 0.6% | 0.2% | 0.35 |
| 5 | 59.1% | 23.7% (20.2 to 27.7) | 38.5% | 20.4% | 4.6% | 7.8% | 1.4% | 0.6% | 0.37 |
| 6 | 49.0% | 15.2% (12.3 to 18.6) | 26.7% | 13.1% | 4.9% | 8.5% | 1.2% | 1.2% | 0.36 |
| 7 | 42.9% | 15.3% (12.4 to 18.7) | 31.8% | 11.9% | 5.0% | 13.5% | 0.6% | 0.4% | 0.38 |
| 8 | 27.8% | 10.7% (8.3 to 13.7) | 30.5% | 8.0% | 9.5% | 9.9% | 1.4% | 1.0% | 0.36 |
| 9 | 25.0% | 11.6% (9.1 to 14.7) | 17.4% | 10.7% | 10.8% | 12.6% | 2.9% | 1.8% | 0.39 |
| 10 | 17.6% | 7.8% (5.7 to 10.5) | 18.0% | 6.3% | 15.7% | 9.4% | 3.7% | 2.2% | 0.42 |

Outcome shares are of non-glitch trials, glitches of all 500; "refused" is refused sweep draws / (refused +
executed). Crowding failures (no room, or did not settle) were at most 1.0% of draws per N.

![success against N](studies/12_clutter_scaling/outputs/success_vs_n.png)
![outcomes against N](studies/12_clutter_scaling/outputs/outcomes_vs_n.png)

- **Success falls about 3 points per added cylinder**, 27.8% at N = 3 to 7.8% at N = 10; neighbouring Ns (4 and 5,
  6 and 7, 8 and 9) are within noise of each other.
- **Sweeping the red holds up; sweeping a gray doesn't.** The red: 27 to 39% up to N = 8, about 18% at 9 and 10. A
  gray: 27.3% down to 6.3%, as a random gray is less often the one in the way.
- **Topples come back with crowding**: 1.8% to 15.7%. The size was chosen on a lone cylinder; in a crowd, cylinders
  pushed into each other fall. Arm hits rise to 3.7%.
- At N = 4 success is 24.0% (20.5 to 28.0) against study 11's 19.7% under v2; study 11 reused 10 fixed scenes, this
  draws a new scene per trial.

**After this ran: the parked-cylinder fix (section 20, item 7).** Study 12 ran before it, and its scenes have
different N, so some outcomes depend on what each worker ran before: a fresh rerun of one batch flipped 2 of 10. The
numbers above are as run; whether to rerun study 12 is undecided. Videos (`videos/study12/`, 6 singles at N = 3, 6
and 10 plus a side-by-side of the successes) were made before the fix; 3 of the 6 singles replay the saved outcome
but not the saved arm force.

## 16. A heuristic sweep against a random one (study 13)

Outputs: `studies/13_heuristic_vs_random/outputs/` (tables.md, table_by_n.csv, table_by_difficulty.csv,
summary.json, trials.csv, config.json); videos in `videos/study13/`. Details: its README.

Question: with sweeps given as (start, end), does a simple I-M4M-style heuristic beat a random sweep? N = 2 to 5
cylinders counting the red, 100 blocked scenes each (seed [13, N, scene, attempt]). From the same settled start,
each method runs one sweep, then grasp + pull: **random** (start and end uniform on the reachable floor, 2 to 12 cm)
and **heuristic** (`common/heuristic_sweep.py` with 10 noisy copies per aimed sweep and the blocker aimed 3 cm past
the corridor's edge). Ran after the parked-cylinder fix. 955 s on 10 workers, 400 scenes, 800 trials, no glitches.

| N | random retrieved | heuristic retrieved |
|---|---|---|
| 2 | 17% | 57% |
| 3 | 29% | 71% |
| 4 | 17% | 61% |
| 5 | 12% | 65% |
| all | 19% (15.2 to 22.9) | 64% (58.7 to 68.1) |

By difficulty: easy (256 scenes) 23% against 64%; medium (117) 13% against 62%; hard (27) 4% against 67%.

- The heuristic touched a cylinder in 98% of trials, random in 75%. Topples: random 19 (8 in the sweep, 11 in the
  retrieval), heuristic 20 (16 in the sweep, 4 in the retrieval). Jammed: random 18, heuristic 0.
- The most common failure for both: the pick shoves a gray off the board (heuristic 61, random 173).
- Mean 21.8 heuristic candidates per scene; a two-blocker sweep ran 3 times (1 retrieved).
- **Why the heuristic topples**: in 10 of its 16 sweep topples the red fell, and 14 of the 16 first touches came
  during the stroke. The carry prediction checks the red only against the jaws' band, not the carried gray's 2r path,
  so it pushes a blocker standing just in front of the red into it (section 20, item 8).

Videos (7, all replay their saved trials exactly): heuristic toppled, not retrieved, random toppled, random no
contact, heuristic success easy, medium, hard.

## 17. CBS and an I-M4M-style planner (study 14; stage 1)

Outputs: `studies/14_imm4m/outputs/` (tables.md, table_by_n.csv, table_by_difficulty.csv, summary.json, trials.csv,
config.json; `outputs/quick/` is the tiny test); videos in `videos/study14/`. Details: its README.

Question: on study 13's blocked scenes plus 6 and 8 cylinders (100 scenes per N; same seeds, 0 mismatches), how does
the I-M4M-style planner (`common/imm4m.py`, CBS proposing, physics checking, section 6) with a budget of 1 or 3
sweeps and 30 simulations compare with study 13's random and heuristic (N = 6 and 8 run here with study 13's seeds;
the moved code reproduced 8 of 8 saved study 13 trials) and with **heuristic + sim check** (study 13's ranked
candidates simulated in order, the first valid one run, 30-simulation budget)? Ran after both fixes (section 20,
items 6 and 7). 4505 s on 10 workers. The planner's runs all ended as planned (1200 of 1200).

| Method (all N) | Trials | Full retrievals (95% interval) | Topples | Avg sweeps | Avg sims | Avg planning time |
|---|---|---|---|---|---|---|
| random (study 13) | 598 | 112, 19% (15.8 to 22.1) | 46 | 1.0 | - | - |
| heuristic (study 13) | 597 | 354, 59% (55.3 to 63.2) | 49 | 1.0 | - | - |
| heuristic + sim check | 600 | 396, 66% (62.1 to 69.7) | 12 | 1.0 | 1.32 | 5.94 s |
| I-M4M, 1 sweep | 600 | 462, 77% (73.5 to 80.2) | 7 | 0.85 | 3.21 | 13.04 s |
| I-M4M, 3 sweeps | 600 | 479, 80% (76.4 to 82.8) | 4 | 1.24 | 3.68 | 15.71 s |

Full retrievals by N (random / heuristic / heuristic + sim check / I-M4M 1 / I-M4M 3): N 2: 17 / 57 / 64 / 86 / 86%;
N 3: 29 / 71 / 77 / 88 / 88%; N 4: 17 / 61 / 66 / 81 / 81%; N 5: 12 / 65 / 70 / 78 / 80%; N 6: 19 / 56 / 64 / 74 /
77%; N 8: 18 / 45 / 55 / 55 / 67%. By difficulty: easy 24 / 63 / 71 / 82 / 83%; medium 15 / 62 / 66 / 77 / 80%; hard
13 / 46 / 55 / 64 / 73%.

- **I-M4M beats every single-sweep method**, and its margin grows with difficulty.
- **The sim check buys the heuristic 7 points and cuts topples 49 to 12**; 81% of scenes took its first candidate.
  The topples left happen in the pick that follows, which nothing checks.
- **More sweeps help little**: the 3-sweep budget adds 17 scenes, mostly at N = 8. Depth-first search returns longer
  plans than needed (161 of 479 plans use 2 or 3 sweeps).
- **I-M4M's 121 failures** (3 sweeps): CBS found no solution at the start in 44; every path's first sweep started
  off the reachable floor in 40 (267 dropped paths); in 37 the simulated sweeps never made the red retrievable
  (invalid sweeps: arm touched the red 35, jammed 17, red moved 17, toppled 10). 3 scenes hit the simulation budget.
- **The methods fail on different scenes**: in 48 scenes the checked heuristic retrieves the red and I-M4M (3 sweeps)
  doesn't. Not examined yet.

Videos: `imm4m3_success_most_sweeps.mp4` (N 3 scene 56: 3 sweeps where the 1-sweep budget needed one) and
`imm4m3_failure.mp4` (N 3 scene 80: 3 valid sweeps, then the pick shoves a gray off).

Caveats: the checked methods know everything (exact simulator as model), so their topple counts show filtering, not
gentler sweeps; CBS never moves a gray toward the robot; one run per scene, no jitter.

## 18. Persistent homology: PHIA and PHIS (study 15; stage 2)

Outputs: `studies/15_ph/outputs/<variant>/` (tiny tests in `outputs/quick/<variant>/`); videos in
`videos/study15/main/`. Details, every table and the method: its README.

Question: on study 14's scenes, how do the persistent-homology methods of Vieira et al. (ICRA 2022) do alone (no
CBS)? PH groups the corridor's blockers; one sweep pushes the group nearest the gripper sideways out of the corridor
as a box. PHIA picks the finest persistent grouping, blind or with each sweep simulated first; PHIS searches
breadth-first over every persistent grouping. Budgets: 1 or 3 sweeps, 30 simulations.

What was decided along the way (Sahal, 2026-12-17), all from tiny tests of 30 scenes:
- **The paper's h with the whole gripper's width** (66.2 mm, h = 117.8 mm, option 1) is about the corridor's width,
  so every scene has one persistent radius and the blockers form one box: PHIA blind 63%, checked PHIA and PHIS 57%.
  Tiny test only.
- **h from the closed jaw tips** (35.4 mm measured, h = 83.9 mm, option 2): still mostly one candidate per state;
  checked methods 67%, 1 of 8 hard scenes. Tiny test only.
- **Fallback candidates** (option 3, not in the paper: the same groups to the other side, then finer groupings below
  h): PHIS + fallback 3 sweeps 93%, 8 of 8 hard.
- **The relaxed validity rule** (a sweep may touch or move the red if it stays upright and still comes out): costs
  study 14's methods nothing on these scenes; gives the PH methods with few candidates 3 more scenes in 30.

**Main run** (variant `main`, 50 scenes per N = 300, relaxed rule, 2666 s on 10 workers; the 1- and 3-sweep budgets
from one search, which matched separate runs on 180 of 180 tiny-test rows):

| Method | All 300 | Held-out 270 | Topples | Avg sweeps | Avg sims | Avg planning time | Hard (64) |
|---|---|---|---|---|---|---|---|
| heuristic + sim check | 206 (69%; 63 to 74%) | 185 (68%) | 7 | 1.0 | 1.41 | 5.63 s | 58% |
| I-M4M, 1 sweep | 237 (79%; 74 to 83%) | 213 (79%) | 6 | 0.87 | 3.32 | 12.54 s | 70% |
| I-M4M, 3 sweeps | 245 (82%; 77 to 86%) | 219 (81%) | 4 | 1.25 | 3.8 | 14.97 s | 77% |
| PHIA blind, 1 sweep | 200 of 295 (68%; 62 to 73%) | 177 of 265 (67%) | 40 | 0.84 | 0.0 | 1.32 s | 19% |
| PHIS + fallback, 1 sweep | 263 (88%; 84 to 91%) | 237 (88%) | 3 | 0.94 | 4.86 | 21.96 s | 72% |
| PHIS + fallback, 3 sweeps | 276 (92%; 88 to 95%) | 248 (92%) | 3 | 1.02 | 5.48 | 25.39 s | 91% |

- PHIS + fallback (3 sweeps) beats I-M4M, most on hard scenes (91% against 77%) and at N = 8 (88% against 62%); it
  wins 36 scenes I-M4M loses and loses 5. 263 of its 276 plans use 1 sweep. Cost: about 10 s more planning.
- PHIA blind is the fastest and fine on easy scenes (92%), but topples in clutter (19% hard, 40 topples).
- Under the strict rule on the same scenes, study 14's methods give 200, 237 and 244: the rule changes little.
- PH mostly makes one box (1 group at h in 245 of 300 starts); PHIS + fallback ends up pushing groups of 1.16 on
  average, and 142 of its 306 sweeps are fallbacks.

**Ablation** (variant `no_grouping`: PHIS + fallback with every blocker its own group, h = 0): 1124 s on 10 workers. With 1 sweep, 236 (79%) against
263 (88%) with grouping: all 27 scenes it loses were solved grouped by pushing a group of 2+, and it wins none. With 3
sweeps, 274 (91%) against 276 (92%), with more sweeps, fewer simulations (4.33 against 5.48) and a third less planning
time (17.0 s against 25.4 s). So the gain over I-M4M at 3 sweeps comes from the fallbacks and the simulation check;
the grouping saves sweeps and matters when only 1 sweep is allowed.

Caveats: as study 14, every simulated method plans with the true state and simulator; one run per scene; planning
times measured on 10 busy workers.

## 18b. The combined planner: group CBS, then PHIS + fallback (study 16; stage 3)

Outputs: `studies/16_combined/outputs/` (tiny tests in `outputs/quick*/`); videos in `videos/study16/`. Details,
every table and the method: its README. (Numbered 18b so that the section numbers cited elsewhere stay valid.)

Question: does planning where groups of blockers go with CBS, and pushing each group with one sweep, add to PHIS +
fallback? Study 15's 300 scenes (N = 2 to 8) plus 50 new blocked scenes with 10 cylinders, relaxed rule, 30
simulations, the 1- and 3-sweep budgets from one search.

- **Group CBS** (`common/group_cbs.py`): CBS on the single grays gives each blocker an exit direction; blockers
  within h = 83.9 mm whose directions differ by at most 30° form a group; each group is planned alone as one agent
  (its centroid, the union of its discs), nearest the gripper first, and gets one sweep to its goal plus 3 cm.
- **The combined planner** (`common/combined_planner.py`): group-CBS candidates first, then PHIS + fallback's,
  breadth-first.

What was decided along the way (Sahal, 2026-12-17), from tiny tests of 35 scenes (5 per N):
- **Plan each group alone**: unchanged CBS has one radius for all agents, so it can't plan union footprints among
  other agents. **Breadth-first, as PHIS**, not depth-first.
- **Group goals need not be clear of other grays**, only of earlier groups' goals. With them required clear
  (`outputs/quick_goal_clear_of_grays/`), no group of 2+ was ever pushed.
- **Rule B, first found**: with rule A (the whole deciding depth simulated, least robot time wins, as PHIS;
  `outputs/quick_rule_a/`), the combined planner matched PHIS + fallback (30 and 32 of 35) at 8.2 and 8.7
  simulations, and never pushed a planned group of 2+. Rule B stops at the first retrievable plan in candidate order.

**Full run** (rule B, 350 scenes, 1,854 s on 10 workers, 0 execution mismatches). On the 305 scenes every method
has (the baselines at N = 10 only on scenes 0 to 4; **the baselines use rule A**):

| Method | All 305 | Held-out 270 | Topples | Avg sweeps | Avg sims | Planning | Robot time | Hard (67) |
|---|---|---|---|---|---|---|---|---|
| I-M4M, 1 sweep | 239 (78%; 73 to 83%) | 213 (79%) | 6 | 0.87 | 3.37 | 12.8 s | 7.1 s | 69% |
| I-M4M, 3 sweeps | 248 (81%; 77 to 85%) | 219 (81%) | 4 | 1.27 | 3.90 | 15.5 s | 9.8 s | 75% |
| PHIS + fallback, 1 sweep | 266 (87%; 83 to 90%) | 237 (88%) | 3 | 0.94 | 4.88 | 22.2 s | 7.8 s | 70% |
| PHIS + fallback, 3 sweeps | 280 (92%; 88 to 94%) | 248 (92%) | 3 | 1.02 | 5.53 | 25.9 s | 8.4 s | 90% |
| no grouping, 1 sweep | 238 (78%; 73 to 82%) | 214 (79%) | 4 | 0.93 | 3.46 | 13.1 s | 7.3 s | 54% |
| no grouping, 3 sweeps | 278 (91%; 87 to 94%) | 246 (91%) | 3 | 1.10 | 4.36 | 17.3 s | 8.7 s | 90% |
| combined, 1 sweep | 273 (90%; 86 to 92%) | 243 (90%) | 5 | 0.95 | 2.66 | 14.1 s | 8.1 s | 78% |
| combined, 3 sweeps | 283 (93%; 89 to 95%) | 251 (93%) | 2 | 1.01 | 2.93 | 15.9 s | 8.6 s | 92% |

- The combined planner is level with PHIS + fallback overall (intervals overlap) at about half the simulations and
  36 to 39% less planning time, with 0.2 to 0.3 s more robot time (rule B doesn't minimise it). Its clearest gain is
  hard scenes with 1 sweep: 78% against 70%.
- N = 10 (50 scenes, combined only): 28 (56%; 42 to 69%) with 1 sweep, 43 (86%; 74 to 93%) with 3.
- Executed sweeps pushing a planned group of 2+: combined 60 and 68 (of 333 and 367, over 350 scenes), PHIS +
  fallback 36 and 40 (of 287 and 311, over 305). Group-CBS sweeps are in 78% and 73% of the combined successes, but
  their groups average 1.12 cylinders (28 groups of 2+). CBS found no solution in 13% and 22% of its calls.

Caveats: as studies 14 and 15, planning uses the true state and simulator; one run per scene; the baselines were
chosen by least robot time and the combined planner by first found, so robot times are not like for like; I-M4M's
"moved 2+ blockers" counts lack scenes 0 to 4 at N = 2 to 8 (study 14 didn't record them).

## 19. The 3-stage plan

1. **Stage 1, I-M4M as a baseline: done** (study 14, section 17). CBS on a 1 cm grid decides where each gray goes,
   each mover's path becomes sweeps, physics checks each sweep, depth-first search over states.
2. **Stage 2, persistent homology (PHIA, PHIS): done** (study 15, section 18).
3. **Stage 3, the combined method: done** (study 16, section 18b). Blockers grouped by distance (h) and by the
   direction CBS wants to push them, each group planned with CBS alone and pushed with one sweep; those candidates
   first, then PHIS + fallback's; the first retrievable plan wins.

The same protocol as study 14 should compare them: study 13's scenes plus N = 6 and 8, a tiny test first, then the
table Cylinder count | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time, with
the easy / medium / hard split, against the rows of study 14.

## 20. Known issues

1. **The glitch rule hid real topples in clutter (fixed for random sweeps by rule v2, section 15).** Rule v1 called
   a trial a glitch when an arm-cylinder force passed 100 N or any cylinder passed 1 m/s, before the topple test.
   Rule v2 keeps glitch for solver blow-ups only and recounts studies 10 and 11 from replays: **toppled 11.8% (study
   10) and 4.7% (study 11), against the reported 10.6% and 0.55%.** Studies 10 and 11's own outputs stay on v1 so they
   reproduce. Studies 01 to 08 used v1, mostly on lone cylinders where it was measured; studies 07 and 08 have grays
   and were not checked.
2. **Wall jams over 1000 N are labelled glitches under rule v2**, because the blow-up test comes first. Study 05
   measured real wall pins up to 1404 N, so some are real jams: 26 of study 10's and 5 of study 11's v1 jams became
   glitches. In study 12, glitches are at most 2.2% per N, so the effect is bounded by that; in study 14, random had 2
   glitches and the heuristic 3 of about 600 each. Fix: separate wall pins (a wall in the contact) from blow-ups.
3. **Study 12's topples and glitches were not replayed** to check them, as studies 10 and 11's were.
4. **Friction order in `common/shelf_env.py` (fixed 2026-11-25, the affected studies not rerun).**
   `RedAndGraysShelf.reset_scene` set friction and density before the scene's grays joined the task, so the grays
   kept whatever they last had: in each new env's first scene, the model's stock friction 1.0 and density 1000
   instead of the scene's (0.55, 0.4 or 0.7, and 900). So each worker's first scene ran with grays at μ 1.0. Re-running
   study 10's random4_0000 trials 0 to 24 reproduced all 25 saved outcomes with the bug and changed 9 without it; up
   to 250 of that scene's 500 trials are affected, and the scene search's first candidate per worker. **Studies 07, 08
   and 10 ran with the bug and have not been rerun.** Studies 11 to 14 ran after the fix.
5. **The hybrid check's fast-no cutoff (−33 mm) was tuned on 3 cm cylinders**; at 4.5 cm it missed 3 of 41
   retrievable scenes (section 14). The exact mode, which studies 10 to 14 use, is unaffected.
6. **Plan-based checks after a sweep treated the red as already held (fixed 2026-12-16 in
   `common/retrieval_check._plans`; the affected outputs not recomputed).** The kinematic and hybrid checks,
   `min_gray_clearance` and `pick_approach_poses` take "the red is held from" as the pick plan's first frame with the
   gripper closed. After a sweep the arm starts with the jaws closed (10), so that was frame 0: the red was posed in
   the jaws along the whole approach, and the arm-to-gray clearance was measured for the wrong configuration. Found
   in study 14 (the corridor came out empty after a sweep). Now it is the first closed frame after the jaws open; at a
   scene's start the jaws are open, so nothing measured there changes (checked: frame 127 of 193 before and after the
   fix on the same state; after a sweep, frame 107 of 173 instead of 0). Affected, all from a check made after a
   sweep: the "after" gap and so **"progress" in studies 10, 11 and 12** (`random_sweeps.run_trial`; quoted in
   sections 13 and 14 and in the studies 10 and 11 READMEs), and **study 08's `retrievable_after_sweeps_hybrid`**.
   How far they move is not measured. Not affected: every success, blocked, topple, jam and off-board count (the
   exact check and physics), every "before" gap, study 07 (checks at the scene start), study 13 (corridors at the
   start). Study 14 ran after the fix.
7. **Unused cylinders kept the last scene's mass (fixed 2026-11-29 in `common/shelf_env.py`; study 12 not rerun).**
   `_set_physics` calls `mj_setConst`, which computes model constants (the solver's mean inertia among them) from
   every body, the parked cylinders included, and parked grays kept the density of the last scene that used them. So
   results depended on what a worker ran before whenever scenes had different N. Studies 10 and 11 always used the
   same 4 cylinders and are unaffected (checked by exact replays). **Study 12 is affected**: a fresh rerun of one
   batch flipped 2 of 10 outcomes, and 3 of its 6 single videos replay the outcome but not the saved arm force. Now
   `reset_scene` first restores stock friction, mass and inertia on every cylinder not in the scene; after the fix,
   N = 6 trial 3 came out identical after N = 10 and N = 3 jobs, and 4 study 11 trials still replay exactly. Studies
   13 and 14 ran after the fix. **Whether to rerun study 12 (about 1 h 50 min, then its videos, README and plots) is
   undecided.**
8. **Study 13's heuristic predicts carries too simply** (`heuristic_sweep._predicted`): it checks the red only
   against the jaws' band (r + 1 cm of the stroke line), not against the 2r-wide path of the carried gray, so it can
   rank first a sweep that pushes a blocker into the red (section 16). Proposed, not applied: check the carried
   cylinder's path; for a blocker right in front of the red, push 100 to 110° off the corridor, slightly toward the
   robot. Study 13 and 14's numbers are for the heuristic as it is.
9. **Top-view video framing** includes states after a failure, so a cylinder falling off the shelf zooms the view
   out (study 13's `heuristic_toppled.mp4`). Fix: frame only on cylinders on the board.

## 21. Decisions and deviations

- **Widened action box** (studies 01 heatmap, 02, 03, 04): picks and pushes are accepted anywhere a cylinder fits on
  the board, not only in the env's box, to measure what the arm can do. `in_action_box` records whether the
  unmodified env would have accepted each heatmap cell.
- **Bypassed checks, marked** (studies 02 to 04): the path check runs but does not refuse; its verdict is saved as
  `would_refuse`. The arm touching the shelf is recorded (`arm_touched_shelf`) and does not end the run. Study 01 uses
  the env's checks unchanged.
- **Fixed physics where used**: the single run and the offsets use friction 0.55 and density 900 (the ranges'
  middle); the heatmap draws friction and density as ShelfEnv does for seeds 0 to 4; pushes set friction per cell
  through reset's physics option, density 900.
- **Glitch exclusion**: a run is a glitch when the arm-cylinder force passes 100 N (1000 N while the jaws squeeze the
  cylinder, which normally reaches 147 N) or the cylinder passes 1 m/s. Glitches are excluded from every rate and
  mean. Counts: study 01 0 of 2456, study 02 1 of 120, study 03 8 of 750, study 04 5 of 288, study 05 11 of 374
  executed. The traced one: tilt under 1.5° for most of a quarter-speed push, then 94.86° with a 15,492 N contact
  force.
- **Wall jams are failures, not glitches** (study 05): the 100 N rule was made for pushes in the open. Pinning the
  red against the back wall gave 101 to 1404 N at 0.22 to 1.2 m/s; these runs are now "jammed" and count as
  failures. Studies 01 to 04 were not recounted with this rule.
- **Sweeps toward the robot are refused** by the skill for now (`allow_toward_robot=True` overrides, for studies).
- **Jaw-friction test is a diagnostic only**: study 03 sets the arm geoms' friction for single runs and restores it;
  the env is not changed.
- **Wider cylinders for the random sweeps** (study 11, Dhruv): radius 2.25 cm, 5 cm tall, chosen on a lone
  cylinder; the repo's files are unchanged and every other study keeps the repo's size.
- **Outcome rule v2 for random sweeps** (study 12, Dhruv): glitch only for blow-ups (1000 N, 5 m/s), checked
  first; then toppled, jammed, off the board. Studies 10 and 11 keep v1 in their own outputs; section 15 recounts them.
- **Slower pushes** resample the push trajectory (float64 linear interpolation), the whole primitive, not only the
  stroke.

Other simulator caveats:

- **Chaos.** Slowing the same trajectory with float32 instead of float64 arithmetic changed 78 of 150 runs. Read push
  results as rates over jittered repeats, not single runs.
- **30 Hz tapping.** At quarter speed the jaw touches the cylinder about once per 30 Hz frame (median gap 0.032 to
  0.038 s), sliding on it at the friction limit; the position servos surge toward each new target and stop. A real
  servo may behave differently.
- **Gripper friction.** The gripper geoms have friction 1.0 and MuJoCo uses the larger of a contact's two frictions,
  so the jaw-cylinder friction is 1.0 whatever the episode's friction is.
- **Sweeps as (start, end)** (study 13, Sahal): `sweep_between` through `sweep`, contact speed 2.0 cm/s.
- **Study 13's heuristic settings** (Sahal, after the tiny test): 10 noisy copies per aimed sweep, 3 cm overshoot.
- **Study 14** (Claude, reported to Sahal): CBS never moves a gray toward the robot; grays outside the corridor that
  CBS moves also give candidates; the budget is in simulations (30 per scene), not seconds; "red not pushed" = the
  arm never touched it and it moved less than 5 mm; the overshoot aims the cylinder's centre 3 cm past the path's
  end; a failed plan runs its longest valid chain, then grasp + pull.
- **Study 16** (Sahal, 2026-12-17): each group planned alone with unchanged CBS (one agent, the union footprint), as
  CBS has one radius for all agents; breadth-first as PHIS; group goals clear of earlier groups' goals only; rule B
  (first found) for the combined planner, while the reused baselines keep rule A (least robot time); the full run
  computed only the combined planner, so the N = 10 baselines exist for scenes 0 to 4 only.

## 22. Open questions

For Dhruv:

1. **Sweep parameters.** Both forms are built (`sweep` and `sweep_points`, now also `sweep_between`). Which should
   the planner use?
2. **Tilting the gripper.** Worth building a pitched sweep (`tilted_gripper_proposal.md`), or is ~2.3 cm low enough
   given that speed mattered more than height?
3. **Jaw friction 1.0.** Is it realistic for the real gripper's surface? It decides much of the lean on pushes away.
4. **Sweep and push.** Should the sweep replace the push or join it as another action?
5. **Sweeps toward the robot.** Entering above the cylinders doesn't fit (study 06: the level arm is 95.4 to
   108.5 mm tall over the board, against 70 mm of room, because of the camera mount). Options: leave them out; reach
   round the cylinder from the side; roll the wrist so the camera mount is not on top (not checked); or a taller
   shelf. One of the two CBS failures examined in study 14 was a blocker whose only way out was toward the robot.
6. **Wall jams.** Should the skill refuse sweeps whose end point would put a cylinder against a wall, or leave that
   to the planner?
7. **Shoving grays.** The retrieval check says yes when pick + pull shoves a gray aside without toppling it. Is a gray
   moved a few centimetres acceptable, or should "retrievable" also require the grays to stay put? (The pick shoving
   a gray off the board is the most common failure in studies 13 and 14.)
8. **Simulating inside the planner.** Study 14's planners use the exact simulator on the true state. Fine for full
   state; for a planner on camera data they would need their own model of friction and poses. Which is the target?
9. **Cylinder size.** Keep r 2.25 cm, or try 2.5 cm or a lower, slower sweep first?

For Sahal: rerun study 12 after the parked-cylinder fix (section 20, item 7)? Apply the heuristic fixes (item 8) and
rerun study 13?

## 23. Next steps

1. **Study 16's leftovers** (section 18b): run the baselines on N = 10 scenes 5 to 49 for a full comparison there;
   run PHIS + fallback under rule B (or the combined planner under rule A on the full set) to separate the rule's
   effect from group CBS's; CBS's no-solution rate (22% of calls with 3 sweeps) and the groups' small size (1.12):
   plan groups jointly with a CBS that allows per-agent footprints, or loosen the 30° tolerance.
2. **Study 15's leftovers**: the 5 scenes where I-M4M beats PHIS + fallback; the 248 sweeps PHIS dropped off the
   reachable floor (the same limit as I-M4M's, below); PHIS's planning time at N = 8 (51 s).
3. **I-M4M's failures** (section 17):
   - start off the reachable floor (40 scenes, 267 dropped paths): let CBS know where a push can start (a cylinder
     near the front edge can't be pushed away from the robot from behind), or let the sweep start over the board's
     front edge;
   - CBS failing in crowded scenes (44 scenes, 116 failed calls): raise `MAX_CT_NODES`, add symmetry or corridor
     reasoning, or fall back to prioritised planning;
   - the 48 scenes where the checked heuristic beats I-M4M: examine them; try using the heuristic's candidates as
     extra I-M4M candidates;
   - depth-first search returns longer plans than needed: try iterative deepening (1, then 2, then 3 sweeps).
4. **The exact-simulator assumption**: every planner here plans with the true state and the true simulator. Test
   with jittered poses and friction in planning (plan on one draw, run on another) to see what survives.
5. **Decide on the study 12 rerun** (section 20, item 7); then recompute the "progress" columns of studies 10 to 12
   (item 6).
6. **The known issues** (section 20): separate wall pins from blow-ups; rerun studies 07, 08 and 10 with the
   friction fix and rule v2.
7. **Older ideas still open**: a sweep pre-check against other cylinders (the skill checks only the shelf); robustness
   runs of study 08's solutions with jitter; a brute-force minimum number of sweeps per scene; MCTS over the skills
   and a SPAR-style ranker as its prior.
