# Sahal's shelf studies

The shelf task's board (`so101sim/shelf.py`): the red cylinder alone (studies 01 to 06), then with two grays (07, 08),
then three grays in random scenes (10, 11; 11 with wider, shorter cylinders). Full simulator state, no repo files
changed. **Known issues, not yet fixed: HANDOFF.md section 20.** A new session starts at HANDOFF.md section 1. Demo videos: `videos/` (`videos/README.md`).
`HANDOFF.md` is the summary for Dhruv. Each study's README has its question, method, results and caveats.

| study | question |
|---|---|
| `studies/01_grasp_pull` | where can the red be grasped and pulled out, and how exact must the grasp be |
| `studies/02_sweep_height` | how low can the level gripper push, and does a pushed cylinder slide or topple |
| `studies/03_sweep_factors` | which of direction, height, arm friction, speed and board friction changes tilt most |
| `studies/04_sweep_speed` | what push speed keeps the cylinder upright, and what happens at quarter speed |
| `studies/05_sweep_skill` | does the sweep skill move a lone cylinder as told without toppling it, and where is it refused |
| `studies/06_entry_above` | is there room for the level gripper to enter above the cylinders and drop behind one |
| `studies/07_retrieval_check` | does the kinematic "can the red be retrieved now?" check agree with pick + pull in physics |
| `studies/08_scenes` | ten hand-made scenes from easy to hard: does each hand-written solution (sweeps, then retrieve) work |
| `studies/10_random_sweeps` | in random blocked scenes (red + 3 grays), how often does one random sensible sweep make the red retrievable |
| `studies/11_wide_cylinders` | wider, shorter cylinders (r 2.25 cm, 5 cm tall) that sweeps never topple; study 10 again at that size |
| `studies/12_clutter_scaling` | outcome rule v2 (studies 10 and 11 recounted), then success of one random sweep against clutter, N = 3 to 10 wide cylinders: 27.8% to 7.8% |
| `studies/13_heuristic_vs_random` | one corridor-clearing heuristic sweep against one random sweep, (start, end), N = 2 to 5: 64% against 19% full retrievals |
| `studies/14_imm4m` | an I-M4M-style planner (CBS + simulated sweeps, 1 or 3 sweeps) against study 13's sweeps and the heuristic with a sim check, N = 2 to 8: 77% / 80% against 66%, 59% and 19% |
| `studies/15_ph` | persistent homology (PHIA, PHIS) alone: h options, fallback candidates, a relaxed validity rule; on 300 scenes PHIS + fallback (3 sweeps) 92% against I-M4M 82% |
| `studies/16_combined` | stage 3, the combined planner: group CBS (blockers grouped by distance and CBS exit direction, one sweep per group), then PHIS + fallback, first plan found; N = 2 to 8 and 10: 93% (3 sweeps) against PHIS + fallback 92% on 305 shared scenes, at half the simulations; 86% at N = 10 |

Latest, in brief (details in HANDOFF.md, sections 11 to 19):

- **07, retrieval check.** `can_retrieve(env, mode)`. `"hybrid"` (default, for search): the env's own refusals,
  then the plan's smallest gap to a gray: −5 mm or more is yes, an overlap over 33 mm is no, in between it simulates
  pick + pull and restores the state. `"exact"` always simulates (for verifying scenes); `"kinematic"` never does
  and is too strict (refused 86 of 148 real successes). Hybrid on three sets of 300 scenes: tuning 299 of 300 right
  (fast-no cutoff then −25 mm), held-out 292 of 300 (all 8 errors fast no's, so the cutoff moved to −33 mm), test
  300 of 300, as was exact. Mean time per check on the test set: hybrid 884 ms, exact 1104 ms (10 workers).
- **08, ten hand-made scenes** (L0 to L3, red + 2 grays, in `scenes/`) with hand-written solutions: 24 of 30 runs work
  at μ 0.55, 0.4, 0.7. The layouts were tuned at μ 0.55, so this shows the scenes are solvable, not how reliably.
  Order matters only through physics (the sweep doesn't check other cylinders); L1b (the red too near the right
  wall) can't be solved with the current skills; one long sweep for two grays is fragile (a gray toppled at 0.4 and
  0.7).
- **10, one random sweep** on 10 random blocked scenes (red + 3 grays, `scenes/random4/`), 500 trials each: 27.1% make
  the red retrievable (25.8 to 28.3%). One gray per scene is the one to sweep (42 to 79%); longer strokes help.
- **11, wider, shorter cylinders** (r 2.25 cm, 5 cm tall, chosen as the smallest change with no topple on a lone
  cylinder; the gripper takes up to at least 4 cm): study 10 again (`scenes/wide4/`).

  | outcome | study 10 (r 1.5, h 8 cm) | study 11 (r 2.25, h 5 cm) |
  |---|---|---|
  | success | 27.1% | 20.5% |
  | still blocked | 55.6% | 70.5% |
  | toppled, as reported | 10.6% | 0.55% |
  | toppled, recounted with rule v2 (study 12, HANDOFF section 15) | 11.8% | 4.7% |
  | jammed | 6.0% | 8.3% |
  | glitch-flagged | 2.8% | 5.8% |

  Topples drop to about 40%, not to zero: in clutter a swept cylinder knocks a neighbour over. Success drops
  because wider cylinders crowd the board. Videos: `videos/study10/`, `videos/study11/`.
- **12, success against clutter** (wide cylinders, N = 3 to 10, 500 trials per N, a new random blocked scene per
  trial): one random sweep frees the red in 27.8% of trials at N = 3 down to 7.8% at N = 10; topples rise from 1.8% to
  15.7%. Also outcome rule v2 (glitch only for blow-ups), with studies 10 and 11 recounted.
- **Known issues (not yet fixed):** wall jams over 1000 N count as glitches under rule v2; study 12's topples and
  glitches were not replayed; a friction-order bug in `common/shelf_env.py` (fixed) means studies 07, 08 and 10 need
  rerunning. Details and next steps: HANDOFF.md
  section 15.

`common/`: the env (`shelf_env.py`), what is measured (`measures.py`), plots (`plotting.py`), and running and saving
(`runner.py`), the retrieval check (`retrieval_check.py`), scenes (`scenes.py`, stored in `scenes/`), other cylinder
sizes (`cylinder_size.py`), random sweeps (`random_sweeps.py`), demo videos (`sweep_videos.py`), the red's retrieval corridor and its blockers
(`ngr.py`), heuristic and random (start, end) sweeps (`heuristic_sweep.py`), study 13's single-sweep methods (`sweep_methods.py`), Conflict-Based
Search for where the grays go (`cbs.py`), CBS paths as sweeps (`push_from_path.py`) and the I-M4M-style planner (`imm4m.py`). `skills/`: new skills
built on the repo's primitives (`sweep.py`). `tests/`: unit tests (`test_cbs.py`; run with the venv's Python).

## Run

From the repo root, with the venv in this folder (native arm64 Python 3.11, mujoco 3.8.1, gymnasium, numpy,
imageio[ffmpeg], matplotlib). On macOS `common` sets `MUJOCO_GL=cgl`; no PYTHONPATH is needed.

```bash
experiments/sahal/.venv/bin/python experiments/sahal/studies/01_grasp_pull/run.py --quick   # seconds
experiments/sahal/.venv/bin/python experiments/sahal/studies/01_grasp_pull/run.py            # full, ~4 min
```

Every `run.py` takes `--quick` (a subset into `outputs/quick/`) and `--workers` (default 10), and writes CSVs,
PNGs, `summary.json` and `config.json` to its `outputs/`.
