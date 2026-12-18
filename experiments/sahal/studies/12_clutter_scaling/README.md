# 12 Success against clutter (Dhruv's request)

**Question.** With the wide cylinders of study 11, how does the chance that one random sweep frees the red change
as the board gets more crowded, from 3 to 10 cylinders?

**Run.** `experiments/sahal/.venv/bin/python experiments/sahal/studies/12_clutter_scaling/run.py [--quick]
[--parts reclassify trials analyse] [--workers 10]`. reclassify 753 s (1899 replays), trials about 2 h on 10 workers
(the quick run timed 14.7 s per trial at N = 3 and 16.6 s at N = 10, all 10 workers busy).

**The friction-order fix applies.** This study ran after the fix in `common/shelf_env.py` (2026-11-25): every
scene's grays get the scene's friction and density, whatever the worker ran before (HANDOFF.md section 20).

## Step 0: outcome rule v2, and studies 10 and 11 under it

Rule v2 (`common/random_sweeps.py`, `classify_v2`), in this order: **glitch** only for a solver blow-up (any contact
in the scene over 1000 N, or any cylinder over 5 m/s; `measures.is_blowup`); **toppled** (any cylinder past 20 deg at
a 30 Hz frame end, the env's own check); **jammed** against a wall (unchanged); **gray off the board**; then red off
the board and arm hit the shelf (both rare); otherwise the exact check decides **success** or **still blocked**.
There is no arm-force limit for topples (normal grasps reach about 147 N). Rule v1 (studies 10 and 11 as they ran)
called anything over 100 N or 1 m/s a glitch and checked it first, which hid real topples (study 11, `--parts
glitches`). The env measures every contact's force only when rule v2 needs it (`SingleRedShelf(measure_all_contacts=True)`);
studies 10 and 11 keep v1 so their saved outputs still reproduce.

**Method** (`--parts reclassify`, outputs/reclassify_replays.csv, reclassify_summary.json, reclassify_table.csv).
Every trial of studies 10 and 11 that v2 could move (saved as glitch, toppled, jammed, off the board or arm hit) was
replayed with its seed, so the same sweep, and classified by v2, the exact check deciding where v2 found no failure.
A saved success or still blocked had no env failure, arm forces of 100 N or less and speeds of 1 m/s or less, so v2
can't move it; a random 100 of them per study were replayed to check, and v2 moved none. A replay whose rule v1
outcome, direction or arm force differs from the saved trial keeps its saved outcome: 63 of study 10's 981 (its scene
random4_0000 ran partly with the friction-order bug) and none of study 11's 718.

| outcome | study 10, v1 as saved | study 10, v2 | study 11, v1 as saved | study 11, v2 |
|---|---|---|---|---|
| success | 1315 (27.1%) | 1316 (27.0%; 25.8 to 28.3) | 964 (20.5%) | 981 (19.7%; 18.6 to 20.9) |
| still blocked | 2704 (55.6%) | 2705 (55.5%) | 3318 (70.5%) | 3367 (67.7%) |
| toppled | 514 (10.6%) | 575 (11.8%; 10.9 to 12.7) | 26 (0.5%) | 232 (4.7%; 4.1 to 5.3) |
| jammed | 291 (6.0%) | 242 (5.0%) | 391 (8.3%) | 356 (7.2%) |
| gray left the board | 36 (0.7%) | 36 (0.7%) | 8 (0.2%) | 8 (0.2%) |
| arm hit the shelf | 0 | 0 | 2 | 28 (0.6%) |
| glitch (of all 5000) | 140 (2.8%) | 126 (2.5%) | 291 (5.8%) | 28 (0.6%) |

(Rates over non-glitch trials, 95% intervals in reclassify_table.csv.)

- **Study 11:** of v1's 291 glitches, 176 are topples, 49 still blocked, 17 successes, 26 the arm hitting the shelf
  and 28 blow-ups; 30 jams were topples (a cylinder past 20 deg while pinned) and 5 jams are now blow-ups.
- **Study 10:** 38 glitches are topples, 1 a success, 1 still blocked, and 99 stay glitches (blow-ups over 1000 N or
  5 m/s; 97 of them also had a cylinder past 20 deg); 1 did not reproduce and keeps its saved glitch. 23 jams were
  topples and 26 jams are now blow-ups.
- **Jams over 1000 N.** Because the glitch test comes first, 26 (study 10) and 5 (study 11) wall pins with a contact
  over 1000 N are now glitches. Study 05 measured real wall pins up to 1404 N, so some of those may be real jams.

## Steps 1 and 2: one random sweep, N = 3 to 10

**Method** (`--parts trials`, then `analyse`). Wide cylinders (r 2.25 cm, 5 cm tall, `common/cylinder_size.py`),
N = 3 to 10 cylinders counting the red, 500 trials per N. Each trial draws its own scene with seed
[12, N, trial, attempt]: the red in study 11's graspable zone inside the action box (`outputs/reach_grid.csv` of
study 11), the grays anywhere on the board. A scene is kept only if the exact check says the red can't be retrieved
yet, up to 50 attempts. Then one random sweep, sampled exactly as in studies 10 and 11 (`random_sweeps.sample_sweep`,
redrawn while the planner refuses it), classified by rule v2, the exact check deciding success. Every trial is a row
of outputs/trials.csv (N, seed, attempts, swept cylinder and whether it was the red, direction, length, outcome,
progress). 4000 trials in 6672 s on 10 workers, 15.3 to 17.5 s per trial on average.

**Scene drawing** (per_n_table.csv). No trial hit the 50-attempt limit. Crowding barely mattered: 3 draws found no
room (all at N = 10) and 1 to 4 per N did not settle, at most 1.0% of draws. Most draws at small N were already
solvable and had to be redrawn:

| N | scenes drawn | already solvable | success (95% interval) | swept the red | swept a gray | refusal rate |
|---|---|---|---|---|---|---|
| 3 | 2436 | 79.5% | 27.8% (24.1 to 31.9) | 29.0% of 138 | 27.3% of 362 | 0.34 |
| 4 | 1640 | 69.5% | 24.0% (20.5 to 28.0) | 28.8% of 104 | 22.8% of 395 | 0.35 |
| 5 | 1222 | 59.1% | 23.7% (20.2 to 27.7) | 38.5% of 91 | 20.4% of 406 | 0.37 |
| 6 | 982 | 49.0% | 15.2% (12.3 to 18.6) | 26.7% of 75 | 13.1% of 419 | 0.36 |
| 7 | 876 | 42.9% | 15.3% (12.4 to 18.7) | 31.8% of 85 | 11.9% of 413 | 0.38 |
| 8 | 695 | 27.8% | 10.7% (8.3 to 13.7) | 30.5% of 59 | 8.0% of 436 | 0.36 |
| 9 | 671 | 25.0% | 11.6% (9.1 to 14.7) | 17.4% of 69 | 10.7% of 422 | 0.39 |
| 10 | 613 | 17.6% | 7.8% (5.7 to 10.5) | 18.0% of 61 | 6.3% of 428 | 0.42 |

Success is over non-glitch trials. Refusal rate = refused sweep draws / (refused + executed).

**Outcomes** (share of non-glitch trials; glitches as a share of all 500):

| N | still blocked | toppled | jammed | gray off | arm hit the shelf | glitch |
|---|---|---|---|---|---|---|
| 3 | 64.0% | 1.8% | 6.4% | 0 | 0 | 0 |
| 4 | 62.9% | 4.6% | 7.4% | 0.4% | 0.6% | 0.2% |
| 5 | 62.2% | 4.6% | 7.8% | 0.2% | 1.4% | 0.6% |
| 6 | 69.6% | 4.9% | 8.5% | 0.6% | 1.2% | 1.2% |
| 7 | 65.3% | 5.0% | 13.5% | 0.4% | 0.6% | 0.4% |
| 8 | 68.1% | 9.5% | 9.9% | 0.4% | 1.4% | 1.0% |
| 9 | 60.9% | 10.8% | 12.6% | 1.2% | 2.9% | 1.8% |
| 10 | 62.4% | 15.7% | 9.4% | 1.0% | 3.7% | 2.2% |

No red left the board in any trial.

![success against N](outputs/success_vs_n.png)
![outcomes against N](outputs/outcomes_vs_n.png)

Example scenes: `outputs/examples/nNN_trialTTT.png`, the first 3 trials of each N (top view of the start and the
front camera).

**Findings.**
- One random sweep frees the red in 27.8% of trials at N = 3 and 7.8% at N = 10, falling about 3 points per added
  cylinder. Neighbouring Ns overlap (4 and 5, 6 and 7, 8 and 9), so the steps between them are within noise.
- Sweeping the red itself stays at 27 to 39% up to N = 8 and drops to about 18% at N = 9 and 10 (wide intervals,
  59 to 138 trials each). Sweeping a gray falls from 27.3% to 6.3%: with more grays, a random one is less often the
  one in the way.
- Topples rise from 1.8% to 15.7%. Study 11 picked this size because a lone cylinder never toppled; in a crowd,
  cylinders pushed into each other do. Arm hits on the shelf rise to 3.7% and glitches to 2.2%.
- At N = 4 the success here, 24.0% (20.5 to 28.0), is above study 11's 19.7% (18.6 to 20.9) under rule v2. Study 11
  used 10 fixed scenes; here every trial has its own scene, so this is the better estimate of the average scene.

**Caveats.** Topples and glitches were not replayed for this study. Rule v2 calls a wall pin over 1000 N a glitch
(see Step 0), so a few glitches may be real jams. Scenes are kept only if exact says the red is blocked, so the
share of solvable draws depends on the exact check.
