# 16 The combined planner: group CBS, then PHIS + fallback (stage 3)

Stage 3 of 3. Question: does planning where groups of blockers go with CBS, and pushing each group with one sweep,
add to study 15's PHIS + fallback? It is tested on study 15's 300 scenes and on 50 new scenes with 10 cylinders,
against every study 15 baseline.

## Method

The scenes are study 14's draw, as in study 15: wide cylinders (r 2.25 cm, 5 cm tall, μ 0.55) and seed
[13, N, scene, attempt]. N = 2, 3, 4, 5, 6 and 8 use study 15's scenes 0 to 49. **N = 10** (9 grays) is new: 50
blocked scenes, scenes 0 to 49. Before building it, a probe drew N = 10 scenes 0 to 5, and every one came out blocked
on the first draw, with 2 to 4 blockers.

- **Group CBS** (`common/group_cbs.py`), at each state:
  1. CBS (`common/cbs.py`, unchanged; no move toward the robot, as I-M4M) on the single grays. Each corridor
     blocker's exit direction runs from its start to the end of its CBS path.
  2. Two blockers join when their centres are at most h = 83.9 mm apart (the closed jaw tips' gap, as in study
     15) and their exit directions differ by at most 30°. Groups are the connected components.
  3. Each group's goal: CBS can only give all agents one radius, so it can't plan a group shaped like the union of
     its discs among other agents. Each group is planned alone (Sahal, 2026-12-17). This is unchanged `cbs.solve` on
     a one-agent problem for the group's centroid (space-time A*):
     - a cell is free when every member's disc there is free in `cbs.shelf_problem` (board, walls, red);
     - a cell is a goal when every member's disc is clear of the corridor and 5 mm from the goals already given to
       earlier groups. Other grays don't limit the goal; if the sweep pushes into one, the simulation check judges
       it. (The first tiny test, `outputs/quick_goal_clear_of_grays/`, also kept goals 5 mm from every other gray. No
       group of 2+ was ever pushed there (`group_cbs_use.csv`), and 8 group-CBS candidates of the 3-sweep runs had
       no goal. Sahal dropped that condition, 2026-12-17; those outputs are kept as made by the code before.)

     Groups are planned nearest the gripper first, so goals are prioritised, not negotiated.
  4. One sweep per group, straight from the centroid toward the goal. It runs along a line through the centroid,
     starts behind the group at the farthest back of each member's own start distance, and ends where the trailing
     member has moved the centroid's distance to the goal plus 3 cm. It is dropped if it is off the reachable floor,
     heads toward the robot, has no start distance, is too short, is refused by the skill, or has no goal.

  If step 1's CBS finds no solution, the state has no group-CBS candidates.
- **The combined planner** (`common/combined_planner.py`): at each state, the group-CBS sweeps first (nearest
  group first), then PHIS + fallback's candidates (`ph_planner.candidates`, fallbacks on). The search is
  breadth-first, as PHIS (Sahal, 2026-12-17), with a budget of 30 simulations under the relaxed rule; the 1- and
  3-sweep budgets come from one search. **Rule B, first found** (Sahal, 2026-12-17): candidates are simulated in
  that order, and the first one whose result is retrievable ends the search and is the plan. `breadth_first` is
  PHIS's loop with the candidates and the stopping rule as parameters, because `ph_planner` is not changed.

  Rule A, the first version, simulated every candidate at the deciding depth and kept the plan with the least
  planned robot time, as PHIS does. Its tiny test (`outputs/quick_rule_a/`) is kept for reference: on 35 scenes the
  combined planner retrieved 30 (1 sweep) and 32 (3 sweeps), the same as PHIS + fallback within one scene, with
  8.17 and 8.74 simulations against PHIS + fallback's 5.37 and 6.43. Its executed sweeps never pushed a group of 2+
  that group CBS had planned: the least-robot-time choice always beat the longer group sweeps. Sahal then chose rule
  B.
- **Baselines**, unchanged, under the relaxed rule: heuristic + sim check, I-M4M 1 and 3 sweeps, PHIS + fallback 1
  and 3, PHIS + fallback without grouping 1 and 3. At N = 2 to 8 their rows are study 15's (`main` and
  `no_grouping`, same method, rule, scene and seed; every reused row's scene seed is checked against the scene drawn
  here). At N = 10 they ran in the rule A tiny test, on scenes 0 to 4 only (`outputs/quick_rule_a/`); the full
  run computes only the combined planner (Sahal: "Only run the combined method for now"). **The baselines all use
  the least-robot-time rule (rule A), not rule B.**
- **Search check** (rule A tiny test only): the combined planner's search with group CBS switched off reproduced PHIS
  + fallback on 35 of 35 scenes for each budget (outcome, stop reason, sweeps, simulations and strokes;
  `outputs/quick_rule_a/summary.json`).
- **Robot time**: the executed sweeps replayed from the scene start, summing each sweep's 30 Hz trajectory
  (pick and pull not included), for every row including the reused ones.
- **Held-out**: scenes 5 to 49 at each N. Scenes 0 to 4 were study 15's tiny-test scenes, and at N = 10 this study's.
- Trial, topples, glitches and group statistics are as in study 15 (`common/search_trials.py`).

    experiments/sahal/.venv/bin/python experiments/sahal/studies/16_combined/run.py --quick --parts trials videos  # 5 scenes per N
    experiments/sahal/.venv/bin/python experiments/sahal/studies/16_combined/run.py                                # 50 scenes per N
    experiments/sahal/.venv/bin/python experiments/sahal/studies/16_combined/run.py --parts videos
    experiments/sahal/.venv/bin/python experiments/sahal/tests/test_group_cbs.py                                   # grouping unit tests

Shared code moved for this study: `common/search_trials.py` holds what studies 15 and 16 share (plans as JSON, a
planner family's rows, group statistics, filming a stored plan). It was taken out of study 15's `run.py`, which now
imports it. Rerunning study 15's `main` tiny test after the move gave the same 180 rows, apart from timing (its saved
outputs were kept).

## Results

Full run: 350 scenes (N = 2 to 8 and 10, 50 each), rule B, 10 workers, 1,854 s wall (`outputs/summary.json`). Every
scene was blocked on a draw within 100 attempts; 139 scenes have 1 blocker, 106 have 2, 65 have 3, 33 have 4 and 7
have 5. All 2,530 rows replay to the outcome they were stored with (0 execution mismatches). All tables are in
`outputs/tables.md`.

**The comparison table** is over the 305 scenes every method has: N = 2 to 8, plus N = 10 scenes 0 to 4. The
baselines' rows come from studies 14 and 15 (rule A, least robot time). The combined planner uses rule B (first
found). Percentages carry 95% Wilson intervals. Robot time counts sweeps only.

| Method | Retrieved (95% CI) | Topples | Avg sweeps | Avg sims | Planning | Robot time |
|---|---|---|---|---|---|---|
| I-M4M, 1 sweep | 239 (78%; 73 to 83%) | 6 | 0.87 | 3.37 | 12.8 s | 7.1 s |
| I-M4M, 3 sweeps | 248 (81%; 77 to 85%) | 4 | 1.27 | 3.90 | 15.5 s | 9.8 s |
| PHIS + fallback, 1 sweep | 266 (87%; 83 to 90%) | 3 | 0.94 | 4.88 | 22.2 s | 7.8 s |
| PHIS + fallback, 3 sweeps | 280 (92%; 88 to 94%) | 3 | 1.02 | 5.53 | 25.9 s | 8.4 s |
| PHIS + fallback, no grouping, 1 sweep | 238 (78%; 73 to 82%) | 4 | 0.93 | 3.46 | 13.1 s | 7.3 s |
| PHIS + fallback, no grouping, 3 sweeps | 278 (91%; 87 to 94%) | 3 | 1.10 | 4.36 | 17.3 s | 8.7 s |
| **Combined (rule B), 1 sweep** | **273 (90%; 86 to 92%)** | 5 | 0.95 | **2.66** | **14.1 s** | 8.1 s |
| **Combined (rule B), 3 sweeps** | **283 (93%; 89 to 95%)** | 2 | 1.01 | **2.93** | **15.9 s** | 8.6 s |

Easy, medium and hard (1, 2, and 3 or more blockers), on the same 305 scenes:

| Method | Easy (138) | Medium (100) | Hard (67) |
|---|---|---|---|
| I-M4M, 1 / 3 sweeps | 84% / 84% | 77% / 82% | 69% / 75% |
| PHIS + fallback, 1 / 3 | 93% / 93% | 91% / 92% | 70% / 90% |
| no grouping, 1 / 3 | 93% / 93% | 74% / 90% | 54% / 90% |
| Combined (rule B), 1 / 3 | 94% / 94% | 92% / 92% | **78% / 92%** |

For the combined planner on hard scenes, the intervals are 66 to 86% (1 sweep) and 84 to 97% (3 sweeps).

By N, retrieved with 1 and 3 sweeps (`outputs/table_by_n.csv`; 50 scenes each, except the baselines' 5 at N = 10):

| N | I-M4M | PHIS + fallback | no grouping | Combined (rule B) |
|---|---|---|---|---|
| 2 | 86% / 86% | 96% / 96% | 96% / 96% | 96% / 96% |
| 3 | 96% / 96% | 98% / 98% | 92% / 98% | 98% / 98% |
| 4 | 80% / 80% | 90% / 90% | 86% / 90% | 90% / 90% |
| 5 | 82% / 86% | 90% / 94% | 76% / 92% | 94% / 96% |
| 6 | 76% / 80% | 80% / 86% | 68% / 86% | 84% / 90% |
| 8 | 54% / 62% | 72% / 88% | 54% / 86% | 78% / 88% |
| 10 | 2 / 3 of 5 | 3 / 4 of 5 | 2 / 4 of 5 | 56% / 86% (50 scenes) |

At N = 10, the combined planner retrieved 28 of 50 (56%; 42 to 69%) with 1 sweep and 43 of 50 (86%; 74 to 93%) with 3.
It averaged 4.22 and 5.40 simulations, 32.8 s and 43.2 s of planning, and 7.6 s and 10.6 s of robot time.

**Held-out** (scenes 5 to 49, the 270 scenes every method has; `outputs/table_held_out_by_n.csv`):

| Method | Retrieved, 1 sweep | Retrieved, 3 sweeps |
|---|---|---|
| I-M4M | 213 (79%; 74 to 83%) | 219 (81%; 76 to 85%) |
| PHIS + fallback | 237 (88%; 83 to 91%) | 248 (92%; 88 to 95%) |
| no grouping | 214 (79%; 74 to 84%) | 246 (91%; 87 to 94%) |
| Combined (rule B) | 243 (90%; 86 to 93%) | 251 (93%; 89 to 95%) |

On hard held-out scenes (56), the combined planner retrieved 79% and 93%, PHIS + fallback 71% and 89%. Over all 315
held-out scenes of its own, N = 10 included, the combined planner retrieved 268 (85%; 81 to 89%) and 290 (92%; 88 to
95%); `outputs/table_combined_held_out.csv` has these by N.

**Groups and group CBS** (`outputs/group_stats.csv`, `outputs/group_cbs_use.csv`). The combined rows cover all 350
scenes; the baselines' cover their 305.

| Method | Sweeps run | Avg group size | Sweeps pushing a group of 2+ | Sweeps that moved 2+ blockers |
|---|---|---|---|---|
| I-M4M, 1 / 3 | 238 / 347 | 1.0 | 0 / 0 | 80 (34%) / 91 (26%) |
| PHIS + fallback, 1 / 3 | 287 / 311 | 1.16 | 36 / 40 | 86 (30%) / 96 (31%) |
| no grouping, 1 / 3 | 284 / 336 | 1.0 | 0 / 0 | 60 (21%) / 78 (23%) |
| Combined (rule B), 1 / 3 | 333 / 367 | 1.23 | **60 / 68** | 127 (38%) / 143 (39%) |

- A group-CBS sweep was part of the plan in 231 of 298 successes (78%) with 1 sweep and 235 of 322 (73%) with 3.
  The executed group-CBS sweeps (237 and 240) average 1.12 cylinders per group; 28 of those groups had 2 or more.
  The other sweeps pushing a group of 2+ came from PHIS's groups.
- CBS found no solution in 47 of 350 calls (13%) with 1 sweep and 91 of 409 (22%) with 3. Those states had only
  PHIS + fallback's candidates.
- I-M4M's "moved 2+ blockers" counts lack scenes 0 to 4 at N = 2 to 8. Those rows came from study 14, which did
  not record `blockers_moved`.

**Videos** (`videos/study16/`, all three replays match their stored outcomes):

- `combined3_group_cbs_hard.mp4`: N = 10, scene 30 (hard). One group-CBS sweep pushes gray_5, gray_0 and gray_7
  together, and the red is retrieved.
- `combined3_group_of_2_plus.mp4`: N = 6, scene 22 (hard). Two sweeps: the first pushes gray_3 and gray_2 as a
  group, the second gray_2 again.
- `combined3_failure.mp4`: N = 8, scene 5 (hard). Three sweeps (gray_4, gray_3, then gray_3 and gray_6), and the red
  is still blocked.

**What this says.**

- Over all 305 common scenes, rule B's combined planner retrieves about as often as PHIS + fallback: 90% against
  87% with 1 sweep, and 93% against 92% with 3. The intervals overlap, so neither difference is significant.
- It needs about half the simulations (2.66 and 2.93 against 4.88 and 5.53) and 36 to 39% less planning time.
- Robot time is 0.3 s longer per scene with 1 sweep and 0.2 s with 3. Rule B takes the first plan that works, not
  the shortest.
- The clearest gain is on hard scenes with 1 sweep: 78% against 70% for PHIS + fallback, and 54% without grouping.
  With 3 sweeps the methods are level (92%, 90%, 90%).
- With 10 cylinders, 1 sweep is often not enough (56%), and 3 sweeps recover most of it (86%).
- Group CBS supplies most of the plans that work, but its groups are nearly always single cylinders (1.12 average).
  The share of sweeps that moved 2+ blockers rises only from PHIS + fallback's 30 to 31% to 38 to 39%.
