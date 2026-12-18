# 14 An I-M4M-style planner (CBS + simulated sweeps) against study 13's sweeps

Stage 1 of 3: Conflict-Based Search and an I-M4M-style planner as a baseline, with `skills/sweep.sweep_between` as
the push. Question: on study 13's blocked scenes (plus 6 and 8 cylinders), how often does the planner get the red
out, with how many sweeps, simulations and how much planning time, against study 13's one random or heuristic sweep
and against that heuristic with a simulation check?

## Method

Wide cylinders (r 2.25 cm, 5 cm tall, μ 0.55). N = 2, 3, 4, 5, 6 and 8 cylinders counting the red, 100 blocked
scenes each, drawn exactly as in study 13 (`random_sweeps.draw_blocked_scene`, seed [13, N, scene, attempt]; for
N = 2 to 5 these are study 13's scenes, checked seed by seed: 0 mismatches). Difficulty from the corridor's blockers
(`common/ngr.py`): easy 1, medium 2, hard more than 2. Every method starts from the same settled state.

- **random (study 13)**, **heuristic (study 13)**: one sweep, then grasp + pull (`common/sweep_methods.py`, moved
  out of study 13 unchanged). N = 2 to 5 come from study 13's trials.csv; N = 6 and 8 were run here with study 13's
  seed scheme (the moved code reproduced 8 of 8 saved study 13 trials exactly).
- **heuristic + sim check**: study 13's heuristic candidates (the same ranked list, same seed), simulated one by one
  with I-M4M's validity rules; the first valid one runs, then grasp + pull. At most 30 sweep simulations per scene;
  none valid: no sweep, just grasp + pull (1 scene).
- **I-M4M, 1 sweep / 3 sweeps** (`common/imm4m.py`): depth-first search over scene states, at most 1 or 3 sweeps
  and 30 simulations (sweep simulations plus retrieval checks) per scene. At each state:
  1. goal test: `can_retrieve(mode="exact")` (skipped at the start, known blocked);
  2. CBS (`common/cbs.py`) on a 1 cm lattice per gray: agents are the grays on the board (discs of their radius),
     obstacles the red (+5 mm), the walls (+5 mm) and the board edge; moves 4-connected + wait, but never toward the
     robot (the skill refuses those sweeps); goal for every gray: any cell clear of the corridor, so grays already
     out of the way stay unless they must move. Low level: space-time A*; high level: constraint tree, cheapest first,
     split on the first overlap (same step or half step), with target reasoning when one agent has already stopped;
  3. each gray CBS moves gives a candidate, earliest mover first: the first sweep of its path
     (`common/push_from_path.py`: corners, shortcuts, start = behind the cylinder at the skill's own start distance,
     end = the cylinder aimed 3 cm past the path's end; sweeps with a point off the reachable floor dropped);
  4. each candidate is simulated (state put back after). Valid: rule v2 reports no failure (topple, jam, off the
     board, arm on the shelf, blow-up), the arm never touched the red, the red moved less than 5 mm. Search
     continues from valid results and backtracks on failure;
  5. E-M4M: when all candidates at a state fail, CBS runs once more with goals near the failed ones penalised.

  Then the plan found (or, if none, the longest chain of valid sweeps found) is run from the start, then grasp +
  pull. The planner is deterministic: all 1200 runs ended as planned (`execution_matches_plan`).

Topples count any cylinder past 20° in the executed sweeps or in grasp + pull. Trials leave out scenes where a
method had no executable sweep (random: 2) or a blow-up glitch (random 2, heuristic 3), as study 13 did.

    experiments/sahal/.venv/bin/python experiments/sahal/studies/14_imm4m/run.py            # ~75 min, 10 workers
    experiments/sahal/.venv/bin/python experiments/sahal/studies/14_imm4m/run.py --parts analyse videos
    experiments/sahal/.venv/bin/python experiments/sahal/studies/14_imm4m/run.py --quick    # 5 scenes per N, ~3 min
    experiments/sahal/.venv/bin/python experiments/sahal/tests/test_cbs.py                  # CBS unit tests

## Results (outputs/tables.md, table_by_n.csv, table_by_difficulty.csv, summary.json, trials.csv)

4505 s on 10 workers. Avg sweeps: sweeps run (a failed plan can run none). Avg sims and planning time: per scene,
wall time with 10 workers sharing the machine.

| Cylinder count | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time |
|---|---|---|---|---|---|---|---|
| 2 | random (study 13) | 100 | 17 (17%) | 7 | 1.0 | - | - |
| 2 | heuristic (study 13) | 100 | 57 (57%) | 5 | 1.0 | - | - |
| 2 | heuristic + sim check | 100 | 64 (64%) | 2 | 1.0 | 1.21 | 4.85 s |
| 2 | I-M4M, 1 sweep | 100 | 86 (86%) | 0 | 0.86 | 1.72 | 6.68 s |
| 2 | I-M4M, 3 sweeps | 100 | 86 (86%) | 0 | 0.86 | 1.72 | 6.18 s |
| 3 | random (study 13) | 100 | 29 (29%) | 2 | 1.0 | - | - |
| 3 | heuristic (study 13) | 100 | 71 (71%) | 4 | 1.0 | - | - |
| 3 | heuristic + sim check | 100 | 77 (77%) | 1 | 0.99 | 1.18 | 5.75 s |
| 3 | I-M4M, 1 sweep | 100 | 88 (88%) | 0 | 0.89 | 2.29 | 9.45 s |
| 3 | I-M4M, 3 sweeps | 100 | 88 (88%) | 0 | 1.05 | 2.39 | 10.21 s |
| 4 | random (study 13) | 100 | 17 (17%) | 8 | 1.0 | - | - |
| 4 | heuristic (study 13) | 100 | 61 (61%) | 4 | 1.0 | - | - |
| 4 | heuristic + sim check | 100 | 66 (66%) | 0 | 1.0 | 1.34 | 5.4 s |
| 4 | I-M4M, 1 sweep | 100 | 81 (81%) | 1 | 0.88 | 2.87 | 10.0 s |
| 4 | I-M4M, 3 sweeps | 100 | 81 (81%) | 1 | 1.14 | 2.74 | 9.83 s |
| 5 | random (study 13) | 100 | 12 (12%) | 2 | 1.0 | - | - |
| 5 | heuristic (study 13) | 100 | 65 (65%) | 7 | 1.0 | - | - |
| 5 | heuristic + sim check | 100 | 70 (70%) | 0 | 1.0 | 1.33 | 5.6 s |
| 5 | I-M4M, 1 sweep | 100 | 78 (78%) | 1 | 0.89 | 3.68 | 13.35 s |
| 5 | I-M4M, 3 sweeps | 100 | 80 (80%) | 0 | 1.43 | 4.4 | 16.56 s |
| 6 | random (study 13) | 98 | 19 (19%) | 10 | 1.0 | - | - |
| 6 | heuristic (study 13) | 100 | 56 (56%) | 12 | 1.0 | - | - |
| 6 | heuristic + sim check | 100 | 64 (64%) | 3 | 1.0 | 1.31 | 5.78 s |
| 6 | I-M4M, 1 sweep | 100 | 74 (74%) | 2 | 0.88 | 4.13 | 16.42 s |
| 6 | I-M4M, 3 sweeps | 100 | 77 (77%) | 1 | 1.51 | 5.18 | 21.73 s |
| 8 | random (study 13) | 100 | 18 (18%) | 17 | 1.0 | - | - |
| 8 | heuristic (study 13) | 97 | 44 (45%) | 17 | 1.0 | - | - |
| 8 | heuristic + sim check | 100 | 55 (55%) | 6 | 1.0 | 1.55 | 8.24 s |
| 8 | I-M4M, 1 sweep | 100 | 55 (55%) | 3 | 0.72 | 4.57 | 22.35 s |
| 8 | I-M4M, 3 sweeps | 100 | 67 (67%) | 2 | 1.46 | 5.66 | 29.75 s |
| all | random (study 13) | 598 | 112 (19%) | 46 | 1.0 | - | - |
| all | heuristic (study 13) | 597 | 354 (59%) | 49 | 1.0 | - | - |
| all | heuristic + sim check | 600 | 396 (66%) | 12 | 1.0 | 1.32 | 5.94 s |
| all | I-M4M, 1 sweep | 600 | 462 (77%) | 7 | 0.85 | 3.21 | 13.04 s |
| all | I-M4M, 3 sweeps | 600 | 479 (80%) | 4 | 1.24 | 3.68 | 15.71 s |

95% intervals, all N: random 15.8 to 22.1%, heuristic 55.3 to 63.2%, heuristic + sim check 62.1 to 69.7%, I-M4M 1
sweep 73.5 to 80.2%, 3 sweeps 76.4 to 82.8%.

| Difficulty | Method | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time |
|---|---|---|---|---|---|---|---|
| easy | random (study 13) | 282 | 67 (24%) | 14 | 1.0 | - | - |
| easy | heuristic (study 13) | 283 | 179 (63%) | 15 | 1.0 | - | - |
| easy | heuristic + sim check | 283 | 200 (71%) | 3 | 1.0 | 1.23 | 5.23 s |
| easy | I-M4M, 1 sweep | 283 | 233 (82%) | 1 | 0.86 | 2.08 | 7.95 s |
| easy | I-M4M, 3 sweeps | 283 | 234 (83%) | 1 | 0.97 | 2.09 | 7.98 s |
| medium | random (study 13) | 193 | 29 (15%) | 13 | 1.0 | - | - |
| medium | heuristic (study 13) | 191 | 119 (62%) | 14 | 1.0 | - | - |
| medium | heuristic + sim check | 193 | 128 (66%) | 2 | 1.0 | 1.3 | 5.84 s |
| medium | I-M4M, 1 sweep | 193 | 149 (77%) | 3 | 0.92 | 3.91 | 15.45 s |
| medium | I-M4M, 3 sweeps | 193 | 155 (80%) | 1 | 1.47 | 5.01 | 21.29 s |
| hard | random (study 13) | 123 | 16 (13%) | 19 | 1.0 | - | - |
| hard | heuristic (study 13) | 123 | 56 (46%) | 20 | 1.0 | - | - |
| hard | heuristic + sim check | 124 | 68 (55%) | 7 | 1.0 | 1.55 | 7.69 s |
| hard | I-M4M, 1 sweep | 124 | 80 (64%) | 3 | 0.75 | 4.69 | 20.92 s |
| hard | I-M4M, 3 sweeps | 124 | 90 (73%) | 2 | 1.51 | 5.26 | 24.67 s |

## Findings

- **I-M4M beats every single-sweep method at every N**: 80% (3 sweeps) and 77% (1 sweep) against 66% for the
  checked heuristic and 59% for the plain one, all N together; the intervals don't overlap with the plain heuristic.
  Its margin grows with difficulty: hard scenes 73% against 55% and 46%.
- **Checking the heuristic in simulation buys 7 points and removes most topples** (49 to 12): 81% of scenes took
  its first candidate, 1.32 simulations on average. The 12 topples left all happen in the pick that follows, which
  no method checks (6 of them the red itself).
- **A second and third sweep help little**: the 3-sweep budget adds 17 scenes over 1 sweep, mostly at N = 8 (55% to
  67%). Depth-first search also returns longer plans than needed: 161 of its 479 plans have 2 or 3 sweeps, while the
  1-sweep budget solved all but 17 of those scenes with one (video `imm4m3_success_most_sweeps`: 3 sweeps where 1
  works).
- **Why I-M4M fails** (3-sweep budget, 121 scenes): CBS finds no solution at the start in 44 (116 failed CBS calls in all; the two
  examined in the quick test: a blocker against a side wall whose only way out is toward the robot, and 7 crowded
  grays with no solution within 4000 tree nodes); every path's
  first sweep starts off the reachable floor in 40 (267 dropped paths, e.g. a cylinder near the front edge pushed
  away from the robot); in 37 the sweeps it simulated never made the red retrievable (invalid sweeps: arm touched
  the red 35, jammed 17, red moved 17, toppled 10). 3 of 600 scenes hit the 30-simulation budget.
- **The methods fail on different scenes**: in 48 scenes the checked heuristic gets the red out and I-M4M (3 sweeps)
  doesn't (not examined; the heuristic's pushes are not bound to CBS's goals or its drop rules, which may be why).
- **Planning costs**: I-M4M 13 to 16 s and 3.2 to 3.7 simulations per scene (up to 157 s and 30 simulations), rising
  with N; the checked heuristic about 6 s.

## Videos (`videos/study14/`, `videos/README.md`)

`imm4m3_success_most_sweeps.mp4` (N 3, scene 56, 3 sweeps, retrieved) and `imm4m3_failure.mp4` (N 3, scene 80,
3 sweeps, still blocked), replayed from the stored plans; both match their saved outcomes.

## Caveats

- **The planners know everything.** Both simulation-checked methods use the exact simulator with the true state as
  their model; study 13's methods ran blind. Their topple counts mostly show that simulation filters out toppling
  sweeps (I-M4M rejected 54 such sweeps in planning), not that their sweeps are gentler.
- **Budgets are in simulations, not seconds**, so results don't depend on machine load; planning times are wall
  times with 10 workers sharing the machine, about 2 to 3 s per simulation.
- **CBS moves only away from the robot and sideways**, to match the skill. A blocker that can only leave toward
  the robot has no plan.
- **The overshoot aims the cylinder's centre**, not the jaws, 3 cm past the path's end (as study 13's EDGE_PAST_M).
- **Grays outside the corridor that CBS moves** also give candidates (they may have to go first).
- **The retrieval check's plan bug** (HANDOFF section 20, item 6) was found and fixed during this study; everything
  here ran after the fix.
- One scene per N and method; no jittered repeats.
