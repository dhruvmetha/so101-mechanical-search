# 15 Persistent homology (PHIA, PHIS) on the shelf, alone, against study 14

Stage 2 of 3. Question: on study 14's blocked scenes, how often do the persistent-homology methods of Vieira et al.
("Persistent Homology for Effective Non-Prehensile Manipulation", ICRA 2022) get the red out, pushing groups of
blockers with one sweep each, with 1 or 3 sweeps, against study 14's random, heuristic, checked heuristic and I-M4M?
No CBS here; stage 3 combines the two.

## Method

Wide cylinders (r 2.25 cm, 5 cm tall, μ 0.55). The same 600 scenes as study 14: N = 2, 3, 4, 5, 6, 8 cylinders
counting the red, 100 blocked scenes each, seed [13, N, scene, attempt] (`random_sweeps.draw_blocked_scene`); every
scene's seed is matched against study 14's and study 13's trials.csv. Difficulty from the corridor's blockers
(`common/ngr.py`): easy 1, medium 2, hard more than 2.

- **Groups** (`common/ph_groups.py`, no MuJoCo, tests in `tests/test_ph_groups.py`): 0-dimensional persistent
  homology of the blocker centres by single linkage with union-find (the same deaths as Ripser's 0-dim diagram).
  The radius is the centre-to-centre distance at which two blockers join. Merge radii = the minimum spanning tree's
  edge lengths. A radius is persistent when the number of groups stays the same for at least ν = 1.5 cm from it.
  Only radii ≥ h count, with h = 1.1 × gripper width + 2 × cylinder radius (the paper's rule): two centres closer
  than h leave no room for the gripper between them. An interval that starts below h counts from h and must still
  last ν.
- **Gripper width** (`ph_sweep.gripper_width_m(env, mode)`): measured from the model, not set by hand. It is taken
  across the gripper's ray, at cylinder height, over the frames of a reference sweep across the board's middle with
  the jaws closed. Two modes, one per variant:
  - **jaw tips** (option 2, the main run): what enters the gap between two cylinders at sweep height, the arm's
    points within 1 cm (`JAW_TIP_DEPTH_M`) of its frontmost point along the ray. This gives 35.4 mm, so
    h = 83.9 mm. The jaws flare backward, so the width depends on the depth: 31.1 mm over the front 5 mm, 35.4 over
    10, 39.0 over 15, 43.7 over 20, 48.9 over 30 and 57.6 over 50. That was measured the same way on three strokes
    (2026-12-17). The tip region sits 17 to 29 mm above the board.
  - **gripper** (option 1, the paper's rule as is, tiny test only): the jaws plus the gripper body (bodies
    `gripper` and `moving_jaw_so101_v1`). This gives 66.2 mm, so h = 117.8 mm.
- **One sweep per group** (`common/ph_sweep.py`): the group nearest the gripper (smallest s of a member), its
  axis-aligned bounding box in the corridor frame (discs included), pushed perpendicular to the corridor:
  - side: toward the corridor edge nearer the box centre; a tie (within 1 mm) goes toward the side with more free
    floor;
  - line: the s of the group's deepest member. The closed arm reaches only 4.4 mm past the jaw midpoint and spans
    back toward the front edge at cylinder height, so its side also meets the members in front;
  - start: just behind the box's trailing edge, with the skill's own start distance behind each member, the
    farthest back of these;
  - end: the trailing member's centre aimed r + 3 cm past the corridor edge, so the box clears the edge by 3 cm
    (study 13's EDGE_PAST_M);
  - through `skills/sweep.sweep_between`. Dropped: start or end off the reachable floor, toward the robot, no start
    distance, refused by the skill.
- **Planners** (`common/ph_planner.py`). At a state, the candidates are the persistent radii ≥ h, ascending, each
  giving the nearest group's box sweep. Radii giving the same group give one candidate.
  - **Fallback candidates** (option 3, variant `fallback`, methods labelled "+ fallback"; not in the paper). These
    come after the paper's candidates, in order:
    1. every one of those groups pushed to the other side;
    2. the nearest group at each persistent radius below h (no h limit, coarsest first, so the nearest group split
       up), first toward its nearer edge, then to the other side.

    A (group, side) pair appears once.
  - **PHIA blind**: the smallest valid radius's sweep runs, then again from where things ended, until no blocker
    overlaps the corridor, a sweep fails (rule v2) or the sweep budget is reached. No simulation; planning time is
    the geometry only.
  - **PHIA + sim check**: the same loop, with each candidate simulated first using I-M4M's validity rules
    (`imm4m.simulate_step`). An invalid sweep gives way to the next radius. Goal test after each valid sweep: the
    exact retrieval check.
  - **Validity rules** (`imm4m.RULES`), for every simulated method (heuristic + sim check, I-M4M, PHIA + sim check,
    PHIS):
    - **strict** (study 14's): no rule v2 failure, the arm never touched the red, the red moved < 5 mm;
    - **relaxed** (Sahal, 2026-12-17): a sweep that touched or moved the red is still valid if the red stayed upright
      (< 20°, rule v2) and the exact retrieval check then says it can come out. That check is kept and reused as the
      goal test. Methods under it are labelled "(relaxed)".
  - **PHIS**: breadth-first over states. Every candidate at a depth is simulated and each valid result goal-tested.
    The first depth with a retrievable result ends the search, and among its plans the one with the least planned
    robot time wins.
  - Budgets: 1 or 3 sweeps, at most 30 simulations (sweeps plus retrieval checks) per scene, as study 14. Without a
    plan, the longest valid chain runs (as study 14).
- **Trial**: the plan runs from the settled start (`imm4m.execute_plan`), then grasp + pull. Topples: any cylinder
  past 20° in the executed sweeps or the grasp + pull. Also recorded: the size of each pushed group, and per
  executed sweep which of the blockers before it moved 5 mm or more ("moved 2+ blockers").

Variants (`--variant`, outputs in `outputs/<variant>/`, tiny tests in `outputs/quick/<variant>/`):

| Variant | h from | Fallbacks | Rule | Run |
|---|---|---|---|---|
| `paper_h` (option 1) | whole gripper | no | strict | tiny test |
| `jaw_tips` (option 2) | jaw tips | no | strict | tiny test |
| `fallback` (option 3) | jaw tips | yes | strict | tiny test |
| `jaw_tips_relaxed`, `fallback_relaxed` | jaw tips | no, yes | relaxed | tiny test (checked planners only) |
| `main` | jaw tips | yes | relaxed | 50 scenes per N |
| `no_grouping` (ablation) | none, h = 0 | yes | relaxed | 50 scenes per N |

- **`main`** (Sahal, 2026-12-17): the relaxed rule for every simulated method, and only these methods: heuristic +
  sim check, I-M4M (1 and 3 sweeps), PHIA blind (1 sweep, no fallbacks), PHIS + fallback (1 and 3 sweeps), on scenes
  0 to 49 of each N (300 scenes). A planner's 1- and 3-sweep budgets come from one search (`imm4m.plan_budgets`,
  `ph_planner.phis_budgets`), so the shared first level is done once. Rows of exactly the same method, rule, scene
  and seed are reused from the tiny tests (`REUSE_SOURCES`). `--no-reuse` computes all of them, and then the
  summary's `earlier_match` compares each row with the earlier one on outcome, stop reason, sweeps, simulations and
  the exact strokes. The tables also show study 14's strict rows on the same scenes.
- **`no_grouping`** (the ablation): PHIS + fallback (relaxed) with grouping switched off
  (`ph_planner.candidates(grouping=False)`). Radius 0 (`ph_groups.singletons`, every blocker its own group) replaces
  the persistent radii, and h is 0. So at each state the candidates are the blocker nearest the gripper, pushed
  toward its nearer edge, then the same blocker pushed to the other side. Everything else is as in `main`: the same
  box sweep, breadth-first search, rule and budgets. Its tables also show `main`'s rows on the same scenes.

    experiments/sahal/.venv/bin/python experiments/sahal/studies/15_ph/run.py --variant main --quick --no-reuse  # tiny test
    experiments/sahal/.venv/bin/python experiments/sahal/studies/15_ph/run.py --variant main                     # 300 scenes
    experiments/sahal/.venv/bin/python experiments/sahal/studies/15_ph/run.py --variant main --parts videos
    experiments/sahal/.venv/bin/python experiments/sahal/studies/15_ph/run.py --variant no_grouping [--quick]
    experiments/sahal/.venv/bin/python experiments/sahal/studies/15_ph/run.py --variant jaw_tips --quick --parts trials videos
    experiments/sahal/.venv/bin/python experiments/sahal/tests/test_ph_groups.py                                 # PH unit tests

`--parts analyse` alone rebuilds the tables from `trials.csv` and adds its command to `config.json`'s `reruns`,
keeping the run's settings.

## Results

### Option 1: the paper's rule as is (tiny test only, `outputs/quick/paper_h/`)

5 scenes per N (30 scenes), h from the whole closed gripper (66.2 mm), so h = 117.8 mm. Ran 2026-12-17 before the
variants were added. The `paper_h` variant reproduces it: all 6 methods on N 3, scene 0 gave the same outcome,
plan, group sizes, simulations and stop reason. Its `config.json` and `videos/` predate the variant folders.

| Method (all N) | Trials | Full retrievals | Topples | Avg sweeps | Avg sims | Avg planning time |
|---|---|---|---|---|---|---|
| random (study 13) | 30 | 7 (23%) | 4 | 1.0 | - | - |
| heuristic (study 13) | 30 | 15 (50%) | 7 | 1.0 | - | - |
| heuristic + sim check | 30 | 21 (70%) | 0 | 1.0 | 1.5 | 6.77 s |
| I-M4M, 1 sweep | 30 | 24 (80%) | 0 | 0.9 | 3.47 | 14.23 s |
| I-M4M, 3 sweeps | 30 | 26 (87%) | 0 | 1.33 | 3.5 | 15.14 s |
| PHIA blind, 1 sweep | 30 | 19 (63%) | 5 | 0.87 | 0.0 | 1.19 s |
| PHIA blind, 3 sweeps | 30 | 18 (60%) | 6 | 1.23 | 0.0 | 1.96 s |
| PHIA + sim check, 1 or 3 sweeps | 30 | 17 (57%) | 0 | 0.57 | 1.43 | 6.5 s |
| PHIS, 1 or 3 sweeps | 30 | 17 (57%) | 0 | 0.57 | 1.43 | 6.4 s |

On hard scenes (8): PHIA blind 2, the checked PHIA and PHIS 0. Average group size pushed: 1.88 (blind, 1 sweep) and
1.35 (checked). Sweeps that moved 2+ blockers: 14 of 26 (blind, 1 sweep) and 6 of 17 (checked).

**Why it collapses to one box.** h = 117.8 mm is about the corridor's whole width: 41.5 mm right of the ray plus
50 mm left, plus a 5 mm margin each side, about 10 cm. A blocker's centre can also sit up to r = 22.5 mm outside the
corridor. Two blockers stay apart only if their centres are at least h apart, which is roughly from one corridor edge
to past the other. In the tiny test, 28 of the 30 merge radii (18 scenes with 2 or more blockers) were below h; the
largest was 122.8 mm and the median 66.8 mm. So every scene had exactly one persistent radius, and at h there was 1
group in 28 scenes and 2 in 2. With one candidate per state:

- PHIA and PHIS are the same method;
- 1 and 3 sweeps are the same;
- the checked methods stop when that one sweep is invalid (4 toppled, 3 moved the red, 2 touched the red), or when
  it ends off the reachable floor (4 scenes).

So the checked versions (57%) do worse than blind PHIA (63%), which runs the sweep anyway and topples in 5 or 6
scenes.

Videos (`outputs/quick/paper_h/videos/`, both replay their saved outcome):
- `phis3_success_largest_group.mp4`: N 3, scene 0, gray_0 and gray_1 pushed left as one box, then the red comes out.
- `phia_blind3_failure.mp4`: N 8, scene 0, a 2-cylinder box, then gray_5, then a topple.

### Option 2: h from the jaw tips (tiny test, `outputs/quick/jaw_tips/`)

30 scenes, h = 83.9 mm (jaw tips 35.4 mm). Not run in full (Sahal, 2026-12-17: option 3 under the relaxed rule
replaced it).

| Method (all N) | Trials | Full retrievals (95% interval) | Topples | Avg sweeps | Avg sims | Avg planning time |
|---|---|---|---|---|---|---|
| heuristic + sim check | 30 | 21 (70%; 52 to 83%) | 0 | 1.0 | 1.5 | 6.77 s |
| I-M4M, 1 sweep | 30 | 24 (80%; 63 to 90%) | 0 | 0.9 | 3.47 | 14.23 s |
| I-M4M, 3 sweeps | 30 | 26 (87%; 70 to 95%) | 0 | 1.33 | 3.5 | 15.14 s |
| PHIA blind, 1 sweep | 30 | 23 (77%; 59 to 88%) | 3 | 0.87 | 0.0 | 1.35 s |
| PHIA blind, 3 sweeps | 30 | 22 (73%; 56 to 86%) | 4 | 1.4 | 0.0 | 2.22 s |
| PHIA + sim check, 1 or 3 sweeps | 30 | 20 (67%; 49 to 81%) | 0 | 0.67 | 1.6 | 7.37 s |
| PHIS, 1 or 3 sweeps | 30 | 20 (67%; 49 to 81%) | 0 | 0.67 | 1.7 | 7.84 s |

At h there was 1 group in 22 scenes, 2 in 7 and 3 in 1; 25 scenes had 1 persistent radius and 5 had 2. So most
states still give one candidate, and the checked methods stop when it is invalid: on the 8 hard scenes they retrieve
1, against 4 for PHIA blind and 7 for I-M4M (3 sweeps). The 1- and 3-sweep versions of the checked methods are the
same here.

### Option 3: jaw tips + fallback candidates (tiny test, `outputs/quick/fallback/`)

The same 30 scenes; tables also hold option 2's rows.

| Method (all N) | Full retrievals (95% interval) | Topples | Avg sweeps | Avg sims | Avg planning time | Hard (8) |
|---|---|---|---|---|---|---|
| PHIA blind + fallback, 1 sweep | 23 (77%; 59 to 88%) | 4 | 0.93 | 0.0 | 2.69 s | 4 |
| PHIA blind + fallback, 3 sweeps | 22 (73%; 56 to 86%) | 5 | 1.47 | 0.0 | 3.92 s | 4 |
| PHIA + sim check + fallback, 1 sweep | 23 (77%; 59 to 88%) | 0 | 0.93 | 2.47 | 12.43 s | 3 |
| PHIA + sim check + fallback, 3 sweeps | 27 (90%; 74 to 96%) | 0 | 1.17 | 3.1 | 16.6 s | 7 |
| PHIS + fallback, 1 sweep | 23 (77%; 59 to 88%) | 0 | 0.93 | 4.9 | 21.61 s | 3 |
| PHIS + fallback, 3 sweeps | 28 (93%; 79 to 98%) | 0 | 1.1 | 6.8 | 32.43 s | 8 |

The fallbacks give the checked methods somewhere to go when the paper's one candidate is invalid: PHIS goes from 20
to 28 retrievals with 3 sweeps, and from 1 to 8 of 8 hard scenes. Blind PHIA doesn't change (it never meets an
invalid sweep, so it rarely reaches a fallback: 2 fallback sweeps).

### The relaxed rule (tiny tests, `outputs/quick/jaw_tips_relaxed/`, `fallback_relaxed/`, `../14_imm4m/outputs/quick/relaxed/`)

| Method (all N, 30 scenes) | Strict | Relaxed | Hard (8), strict / relaxed |
|---|---|---|---|
| heuristic + sim check | 21 (70%) | 21 (70%) | 5 / 5 |
| I-M4M, 1 sweep | 24 (80%) | 24 (80%) | 5 / 5 |
| I-M4M, 3 sweeps | 26 (87%) | 26 (87%) | 7 / 7 |
| PHIA + sim check, 1 or 3 sweeps (option 2) | 20 (67%) | 23 (77%) | 1 / 4 |
| PHIS, 1 or 3 sweeps (option 2) | 20 (67%) | 23 (77%) | 1 / 4 |
| PHIA + sim check + fallback, 1 sweep | 23 (77%) | 26 (87%) | 3 / 6 |
| PHIA + sim check + fallback, 3 sweeps | 27 (90%) | 27 (90%) | 7 / 7 |
| PHIS + fallback, 1 sweep | 23 (77%) | 26 (87%) | 3 / 6 |
| PHIS + fallback, 3 sweeps | 28 (93%) | 28 (93%) | 8 / 8 |

The strict rule costs the PH methods with few candidates 3 scenes in 30 (the sweep touched or nudged the red, which
still came out), and costs nothing once 3 sweeps of fallbacks can find another way. Study 14's methods don't change
on these scenes. With the relaxed rule PHIS + fallback (3 sweeps) needs fewer simulations (6.07 against 6.8) and
less planning time (27.6 s against 32.4 s). Every executed plan ended as planned.

### Main run: relaxed rule, 300 scenes (`outputs/main/`)

50 scenes per N (scenes 0 to 49, N = 2, 3, 4, 5, 6, 8), 2666 s on 10 workers (Apple M5 Pro, 2026-12-17). Scenes 0 to
4 of each N were reused from the tiny tests (180 rows). The tiny test of this variant (`outputs/quick/main/`, run
with `--no-reuse`) matched every earlier row: 30 of 30 for each of the 6 methods, on outcome, stop reason, sweeps,
simulations and strokes. So computing the 1- and 3-sweep budgets in one search changes nothing. Scene seeds matched
studies 13 and 14 (0 mismatches). Every executed plan ended as planned (0 mismatches). PHIA blind lost 5 trials to
glitches (excluded, as in every study here).

Full retrievals with 95% intervals, all 300 scenes and the 270 held out from the tiny tests (scenes 5 to 49), from
`tables.md`:

| Method | All 300 | Held-out 270 | Topples | Avg sweeps | Avg sims | Avg planning time |
|---|---|---|---|---|---|---|
| heuristic + sim check (relaxed) | 206 (69%; 63 to 74%) | 185 (68%; 63 to 74%) | 7 | 1.0 | 1.41 | 5.63 s |
| I-M4M (relaxed), 1 sweep | 237 (79%; 74 to 83%) | 213 (79%; 74 to 83%) | 6 | 0.87 | 3.32 | 12.54 s |
| I-M4M (relaxed), 3 sweeps | 245 (82%; 77 to 86%) | 219 (81%; 76 to 85%) | 4 | 1.25 | 3.8 | 14.97 s |
| PHIA blind, 1 sweep | 200 of 295 (68%; 62 to 73%) | 177 of 265 (67%; 61 to 72%) | 40 | 0.84 | 0.0 | 1.32 s |
| PHIS + fallback (relaxed), 1 sweep | 263 (88%; 84 to 91%) | 237 (88%; 83 to 91%) | 3 | 0.94 | 4.86 | 21.96 s |
| PHIS + fallback (relaxed), 3 sweeps | 276 (92%; 88 to 95%) | 248 (92%; 88 to 95%) | 3 | 1.02 | 5.48 | 25.39 s |

Topples, sweeps, simulations and planning time are over all 300. By difficulty (300 scenes; held-out in brackets):

| Method | Easy (138) | Medium (98) | Hard (64) |
|---|---|---|---|
| heuristic + sim check (relaxed) | 72% (73%) | 70% (69%) | 58% (57%) |
| I-M4M (relaxed), 1 sweep | 84% (83%) | 78% (77%) | 70% (71%) |
| I-M4M (relaxed), 3 sweeps | 84% (83%) | 82% (82%) | 77% (75%) |
| PHIA blind, 1 sweep | 92% (92%) | 66% (64%) | 19% (14%), 23 topples |
| PHIS + fallback (relaxed), 1 sweep | 93% (93%) | 91% (91%) | 72% (71%) |
| PHIS + fallback (relaxed), 3 sweeps | 93% (93%) | 92% (92%) | 91% (89%) |

By N, full retrievals (N 2 / 3 / 4 / 5 / 6 / 8, 50 scenes each): heuristic + sim check 60 / 78 / 78 / 76 / 56 / 64%;
I-M4M 3 sweeps 86 / 96 / 80 / 86 / 80 / 62%; PHIA blind 96 / 92 / 69 / 67 / 58 / 23%; PHIS + fallback 1 sweep 96 /
98 / 90 / 90 / 80 / 72%; PHIS + fallback 3 sweeps 96 / 98 / 90 / 94 / 86 / 88%.

- **PHIS + fallback (3 sweeps) retrieves the most**, and its interval (88 to 95%) clears I-M4M's (77 to 86%). The
  held-out 270 give the same numbers within a point, so the tiny test's scenes don't flatter it. The gap grows with
  clutter: hard 91% against 77%, N = 8 88% against 62%. It retrieves the red in 36 scenes where I-M4M (3 sweeps)
  doesn't, and I-M4M in 5 where it doesn't.
- **Its plans are short**: 263 of the 276 retrievals use 1 sweep and 13 use 2. Breadth-first search stops at the
  first depth that works, so the 3-sweep budget only adds plans where no single sweep works (13 scenes, mostly hard).
- **Its cost is planning**: 25.4 s and 5.48 simulations per scene, against 15.0 s and 3.8 for I-M4M (51 s at N = 8).
  Planning times were measured with 10 workers sharing the CPU: compare them with each other, not as single-run
  speeds.
- **PHIA blind is fast and good on easy scenes, and falls apart in clutter**: 92% easy, 19% hard, 23% at N = 8, and
  40 topples (33 in its sweeps). Nothing checks its sweep before it runs.
- **The relaxed rule changes little for study 14's methods** (the same 300 scenes under the strict rule, in
  `tables.md`): heuristic + sim check 200 to 206, I-M4M 1 sweep 237 to 237, 3 sweeps 244 to 245. Its sweeps that were
  valid only under the relaxed rule: heuristic 16, I-M4M 18 and 25, PHIS + fallback 37 and 42.
- **PHIS + fallback's 24 failures** (3 sweeps): 20 searches ran out of candidates and 4 reached the sweep budget; none
  hit the simulation budget. Its simulated sweeps were mostly rejected for toppling (131), then the red moved and not
  retrievable (45), the arm touched the red (22) and glitches (23). 248 candidate sweeps were dropped for starting or
  ending off the reachable floor.

Groups (`group_stats.csv`):

| Method | Sweeps run | Avg group size | Groups of 2+ | Sweeps that moved 2+ blockers | Fallback sweeps |
|---|---|---|---|---|---|
| heuristic + sim check (relaxed) | 270 | 1.05 | 13 | 105 (39%) | 0 |
| I-M4M (relaxed), 1 sweep | 234 | 1.0 | 0 | 78 (33%) | 0 |
| I-M4M (relaxed), 3 sweeps | 336 | 1.0 | 0 | 87 (26%) | 0 |
| PHIA blind, 1 sweep | 249 | 1.59 | 107 | 104 (42%) | 0 |
| PHIS + fallback (relaxed), 1 sweep | 283 | 1.16 | 35 | 84 (30%) | 127 |
| PHIS + fallback (relaxed), 3 sweeps | 306 | 1.16 | 39 | 94 (31%) | 142 |

At the starts (300 scenes), h = 83.9 mm gave 1 group in 245 scenes, 2 in 48 and 3 in 7, and 1 persistent radius in
276. So PH groups the blockers into one box in most scenes. PHIS + fallback ends up pushing single cylinders most of
the time (group size 1.16), and 142 of its 306 sweeps are fallbacks. Every method moves 2 or more blockers in 26 to 42%
of its sweeps, grouped or not (I-M4M's are all single cylinders): a sweep's side carries the cylinders in front along.

### Ablation: PHIS + fallback without grouping (`outputs/no_grouping/`)

The same 300 scenes, PHIS + fallback (relaxed) with grouping switched off: at each state, the blocker nearest the
gripper alone, toward its nearer edge, then to the other side. 1124 s on 10 workers. Tiny test first
(`outputs/quick/no_grouping/`): 22 and 28 of 30 against 26 and 28 with grouping. Scene seeds matched (0
mismatches); every executed plan ended as planned.

| Method | All 300 | Held-out 270 | Topples | Avg sweeps | Avg sims | Avg planning time |
|---|---|---|---|---|---|---|
| PHIS + fallback, 1 sweep | 263 (88%; 84 to 91%) | 237 (88%) | 3 | 0.94 | 4.86 | 21.96 s |
| no grouping, 1 sweep | 236 (79%; 74 to 83%) | 214 (79%) | 4 | 0.93 | 3.46 | 13.06 s |
| PHIS + fallback, 3 sweeps | 276 (92%; 88 to 95%) | 248 (92%) | 3 | 1.02 | 5.48 | 25.39 s |
| no grouping, 3 sweeps | 274 (91%; 88 to 94%) | 246 (91%) | 3 | 1.1 | 4.33 | 16.99 s |

| Method | Easy (138) | Medium (98) | Hard (64) | N = 8 (50) |
|---|---|---|---|---|
| PHIS + fallback, 1 sweep | 93% | 91% | 72% | 72% |
| no grouping, 1 sweep | 93% | 74% | 56% | 54% |
| PHIS + fallback, 3 sweeps | 93% | 92% | 91% | 88% |
| no grouping, 3 sweeps | 93% | 90% | 91% | 86% |

- **With 1 sweep, the grouping is worth 27 scenes** (88% against 79%), all medium or hard. In every one of the 27
  the grouped plan pushed a group of 2 or more (22 of 2, 4 of 3, 1 of 4); without grouping 25 of them ran out of the
  1-sweep budget. Without grouping there is no scene the grouped version loses.
- **With 3 sweeps, it is worth 2 scenes** (92% against 91%, intervals overlapping): pushing the blockers one at a
  time gets there too, with more sweeps (38 of 274 plans use 2 or 3 sweeps, against 13 of 276), fewer simulations
  (4.33 against 5.48) and a third less planning time (17.0 s against 25.4 s).
- So on these scenes the gain of PHIS + fallback over I-M4M with 3 sweeps (92% against 82%) comes from the fallback
  candidates and the simulation check, with the nearest-blocker-first search; the grouping saves sweeps, and only
  pays when the sweep budget is 1.

Groups without grouping: 330 sweeps run (3 sweeps), every group size 1, 76 (23%) moved 2+ blockers anyway (the arm's
side carries cylinders in front), 49 fallbacks.

### Videos (`videos/study15/main/`)

Made by `--variant main --parts videos` from the stored plans (PHIS + fallback, relaxed, 3 sweeps); all three
replays matched their saved outcomes (`videos.csv`):
- `main_phis_fallback3_hard_success.mp4`: N 5, scene 28, hard (3 blockers). gray_0, then gray_2, pushed out; the red
  comes out. 2 sweeps, 1 a fallback.
- `main_phis_fallback3_beats_imm4m.mp4`: N 8, scene 3, hard (4 blockers). gray_3, then gray_6 (both fallbacks); the
  red comes out. I-M4M made no plan here: its one CBS call found no solution.
- `main_phis_fallback3_failure.mp4`: N 5, scene 39, hard. gray_0 pushed three times (all fallbacks), the red still
  blocked when the 3-sweep budget runs out. I-M4M (3 sweeps) retrieves this scene.

## Caveats

- Every simulated method plans with the true state and the exact simulator, so its topple counts show filtering, not
  gentler sweeps (as study 14).
- One run per scene, no jitter. Pushes are chaotic (folder rules), so single outcomes may flip.
- The relaxed rule accepts sweeps that touch the red; on the real arm that contact may matter more than here.
- Planning times were measured on 10 busy workers.
