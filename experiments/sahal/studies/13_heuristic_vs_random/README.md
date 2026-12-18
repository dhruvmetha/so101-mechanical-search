# 13 Heuristic against random single sweeps, as (start, end)

**Question.** In a blocked scene, does one sweep aimed by a simple corridor-clearing heuristic (I-M4M style) free the
red more often than one random sweep, and how does that change with the number of cylinders and of blockers?

**Run.** `experiments/sahal/.venv/bin/python experiments/sahal/studies/13_heuristic_vs_random/run.py [--quick]
[--parts trials analyse videos] [--workers 10]`. trials 955 s on 10 workers (400 scenes, 800 trials); videos about
2 min. Ran after both env fixes (friction order 2026-11-25, parked cylinders 2026-11-29), so every trial depends
only on its seeds: all 4 video replays matched their saved trial exactly (videos/study13/videos.csv).

## Method

- **Sweep** (`skills/sweep.sweep_between`): a stroke from a start to an end point through the existing `sweep()`:
  direction atan2(end - start), duration distance / 2.0 cm/s (the skill's slow contact speed), the same height
  (lowest of 23 to 26 mm passing the path check) and the same refusal of sweeps toward the robot.
- **Corridor and blockers** (`common/ngr.py`): the strip the open gripper sweeps over the floor during the planned
  pick, measured from the arm's geometry between the board and the cylinder tops: 41.5 mm to the robot's right of
  the ray through the red, 50 mm to its left, to 6.4 mm past the red's centre, plus the retrieval check's 5 mm margin
  on every side. Blockers are grays whose footprint overlaps it. Easy 1, medium 2, hard more than 2 (every blocked
  scene here had at least one).
- **Heuristic** (`common/heuristic_sweep.py`): for each blocker, a push to the robot's left and one to its right,
  perpendicular to the corridor, starting just behind the blocker (the skill's own start distance) and long enough
  to put it 3 cm past the corridor's edge; plus one push through two blockers side by side (along the corridor
  within one radius). Each aimed push gives 10 noisy candidates (Gaussian noise, 2.5 cm per axis, on start and end);
  candidates off the reachable floor (the board inset 2 cm from the side and back walls) are dropped; the rest are
  ranked by a geometric prediction (cylinders in the stroke's path are carried to its end; least corridor overlap
  left first, strokes that would push the red or push a gray off the floor last). The top one runs; if the skill or
  env refuses it, the next. Mean 21.8 candidates per scene.
- **Random**: start and end uniform over the same reachable floor, kept if 2 to 12 cm long and not toward the robot;
  redrawn when refused.
- **Scenes**: wide cylinders (r 2.25 cm, 5 cm tall), N = 2 to 5 counting the red, 100 per N, drawn as in study 12
  (seed [13, N, scene, attempt]; the red in study 11's graspable zone, grays anywhere) and kept only if the exact
  retrieval check says no. Friction 0.55.
- **Trial**: from the scene's settled start (put back exactly between the methods), one sweep, then, unless the
  sweep failed (rule v2: toppled, jammed, off the board, arm hit the shelf), one grasp + pull. **Contact**: the arm
  touched any cylinder during the sweep. **Topple**: any cylinder past 20 deg during the sweep or the grasp + pull.
  **Full retrieval**: the env's own success after pull (the red out and held).

## Results (outputs/tables.md, table_by_n.csv, table_by_difficulty.csv, summary.json, trials.csv)

| Cylinder count | Sampling method | Trials | Contact | Topples | Full retrievals (95% interval) |
|---|---|---|---|---|---|
| 2 | random | 100 | 57 (57%) | 7 (7%) | 17 (17%; 10.9 to 25.5) |
| 2 | heuristic | 100 | 99 (99%) | 5 (5%) | 57 (57%; 47.2 to 66.3) |
| 3 | random | 100 | 74 (74%) | 2 (2%) | 29 (29%; 21.0 to 38.5) |
| 3 | heuristic | 100 | 98 (98%) | 4 (4%) | 71 (71%; 61.5 to 79.0) |
| 4 | random | 100 | 79 (79%) | 8 (8%) | 17 (17%; 10.9 to 25.5) |
| 4 | heuristic | 100 | 98 (98%) | 4 (4%) | 61 (61%; 51.2 to 70.0) |
| 5 | random | 100 | 90 (90%) | 2 (2%) | 12 (12%; 7.0 to 19.8) |
| 5 | heuristic | 100 | 98 (98%) | 7 (7%) | 65 (65%; 55.3 to 73.6) |
| all | random | 400 | 300 (75%) | 19 (5%) | 75 (19%; 15.2 to 22.9) |
| all | heuristic | 400 | 393 (98%) | 20 (5%) | 254 (64%; 58.7 to 68.1) |

| Difficulty | Sampling method | Trials | Contact | Topples | Full retrievals (95% interval) |
|---|---|---|---|---|---|
| easy (1 blocker) | random | 256 | 184 (72%) | 11 (4%) | 59 (23%; 18.3 to 28.6) |
| easy | heuristic | 256 | 250 (98%) | 11 (4%) | 164 (64%; 58.0 to 69.7) |
| medium (2) | random | 117 | 92 (79%) | 5 (4%) | 15 (13%; 7.9 to 20.1) |
| medium | heuristic | 117 | 116 (99%) | 7 (6%) | 72 (62%; 52.5 to 69.9) |
| hard (3 or more) | random | 27 | 24 (89%) | 3 (11%) | 1 (4%; 0.7 to 18.3) |
| hard | heuristic | 27 | 27 (100%) | 2 (7%) | 18 (67%; 47.8 to 81.4) |

No glitches, no scene without an executable sweep; refusals were rare (mean 0.01 per trial).

- **The heuristic frees the red about three times as often**: 64% against 19% over all 400 scenes, and at every N
  and difficulty its interval lies above random's. It doesn't fall with clutter here (57 to 71% from N = 2 to 5),
  while random falls from 29% at N = 3 to 12% at N = 5, and to 4% (1 of 27) at hard.
- **Topples are the same, about 5%, but come at different times.** Random: 8 during the sweep, 11 during grasp +
  pull. Heuristic: 16 during the sweep, 4 during grasp + pull.
- **Contact alone isn't enough.** The heuristic touched a cylinder in 98% of trials, the aimed blocker first in 342
  of 400, yet 130 were still blocked. The commonest reason, for both methods, is the pick shoving a gray off the
  board (heuristic 61, random 173): the blocker moved, but not far enough out of the corridor. Next: pull refused
  because the jaws didn't hold the red (35 and 57).
- Random jammed 18 times against a wall; the heuristic never did (its pushes run across the corridor, not toward
  the back wall).
- Sweeps through two blockers came up 3 times (1 retrieved); with at most 4 blockers, aligned pairs are rare.

**Videos** (`videos/study13/`, top-down view with the stroke as an arrow and the aimed blocker ringed | wrist
camera; 0.5x during contact, 2 s after a failure): the first trial in trials.csv of each kind, and for the
heuristic's successes the first at each difficulty. No heuristic trial jammed, so that video doesn't exist.

| video | trial | what happens | length | size |
|---|---|---|---|---|
| heuristic_toppled.mp4 | N 2, scene 5 | push gray_0 to the left (+72 deg, 10.8 cm); a cylinder topples | 9.6 s | 0.30 MB |
| heuristic_not_retrieved.mp4 | N 2, scene 0 | push gray_0 to the right (-54 deg, 13.8 cm); the pick then shoves gray_0 off the board | 25.8 s | 0.97 MB |
| random_toppled.mp4 | N 2, scene 34 | random stroke +150 deg, 6.3 cm; a cylinder topples | 15.1 s | 0.51 MB |
| random_no_contact.mp4 | N 2, scene 0 | random stroke +106 deg, 3.2 cm, touching nothing; the pick shoves gray_0 off the board | 21.9 s | 0.64 MB |
| heuristic_success_easy.mp4 | N 2, scene 1 (easy, 1 blocker) | push gray_0 to the right (-96 deg, 8.9 cm); then the red comes out | 20.7 s | 0.78 MB |
| heuristic_success_medium.mp4 | N 3, scene 0 (medium, 2 blockers) | push gray_0 to the left (+74 deg, 17.5 cm); then the red comes out | 27.0 s | 1.03 MB |
| heuristic_success_hard.mp4 | N 4, scene 15 (hard, 3 blockers) | push gray_1, right in front of the red, to the left (+91 deg, 13.7 cm); the pick then fits between the other two | 24.8 s | 1.04 MB |

**Caveats.** One friction (0.55); one sweep per scene and method, so each rate is over 100 scenes, not repeats of one
scene. The heuristic uses full state (exact poses) for the corridor, blockers and ranking. Its settings (3 cm past
the edge, 10 noisy copies) were chosen after a 5-scene test per N with 2 cm and one copy, which retrieved 7 of 19;
they were not tuned on these 400 scenes. The geometric prediction ignores friction and the sideways shortfall of real
sweeps (study 05), which is why many touched blockers stay in the corridor.
