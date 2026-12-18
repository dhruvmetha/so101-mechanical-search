# Demo videos: one random sweep, then grasp + pull

Replays of saved trials from studies 10 and 11 (MuJoCo, the same seed, so the same sweep). Every replay ended the
same way as its saved trial (`replay_matches` in each folder's videos.csv). Normal speed in free space, 0.5x from 6
frames before to 6 after any arm-cylinder contact. The label gives the scene, trial, swept cylinder, sweep direction
(0 deg = straight away from the robot, positive = toward the robot's left) and stroke length (the jaw's travel from
its start a few cm behind the cylinder, so the cylinder itself moves less), and the outcome.

## study10/: repo cylinders (r 1.5 cm, 8 cm tall), scene random4_0019

Front camera | wrist camera. Made by `studies/10_random_sweeps/run.py --parts videos` and copied here.

| video | trial | what it shows | length | size |
|---|---|---|---|---|
| success_key_gray.mp4 | 38 | sweep gray_0 (this scene's key gray) +68 deg, 5.2 cm; grasp + pull take the red out | 15.5 s | 2.38 MB |
| success_red.mp4 | 12 | sweep the red itself +34 deg, 3.3 cm; then the red comes out | 15.9 s | 2.37 MB |
| success_long.mp4 | 0 | long sweep of gray_0 +60 deg, 10.0 cm; then the red comes out | 18.2 s | 2.91 MB |
| fail_still_blocked.mp4 | 4 | sweep gray_0 -111 deg, 6.0 cm; the pull drags gray_0 off the board | 15.3 s | 2.40 MB |
| fail_toppled.mp4 | 5 | sweep gray_2 +119 deg, 8.1 cm; gray_2 topples | 4.4 s | 0.77 MB |
| fail_jammed.mp4 | 9 | sweep gray_2 +125 deg, 5.4 cm; gray_2 is pinned against the wall | 7.0 s | 1.09 MB |

## study11/: wide cylinders (r 2.25 cm, 5 cm tall), scenes wide4_0007 and wide4_0021

Top-down view of the shelf floor (the shelf's top board hidden and the arm see-through, for the picture only),
framed on the cylinders, with the sweep drawn as a yellow arrow (jaw start to planned end) and a yellow ring under the
swept cylinder while it sweeps | wrist camera. After a failure the physics runs 2 s more (video only; the outcome was
decided before). Made by `studies/11_wide_cylinders/run.py --parts videos`.

| video | scene, trial | what it shows | length | size |
|---|---|---|---|---|
| success_key_gray.mp4 | wide4_0007, 8 | sweep gray_2 (this scene's key gray) +59 deg, 5.9 cm; grasp + pull take the red out | 17.9 s | 0.70 MB |
| success_red.mp4 | wide4_0007, 0 | sweep the red itself +52 deg, 6.2 cm; then the red comes out | 22.3 s | 0.93 MB |
| success_long.mp4 | wide4_0007, 19 | long sweep of the red -56 deg, 11.7 cm; then the red comes out | 24.4 s | 0.99 MB |
| fail_still_blocked.mp4 | wide4_0007, 3 | short sweep of gray_2 +106 deg, 2.8 cm; the retrieve fails, the red leaving the board during the pull without being held | 20.9 s | 0.76 MB |
| fail_toppled.mp4 | wide4_0007, 102 | sweep gray_1 +47 deg, 7.5 cm; a cylinder topples | 13.6 s | 0.50 MB |
| fail_jammed.mp4 | wide4_0021, 3 | sweep gray_2 -111 deg, 8.8 cm; gray_2 is pinned against the wall | 23.5 s | 0.71 MB |

Each trial is the first one in that study's trials.csv with that outcome (and, for the first four, the cylinder and
stroke named), so none was hand-picked for looks.

## study12/: wide cylinders, N = 3, 6 and 10

Top-down view with the sweep drawn | wrist camera, as study11/; the label gives N. Made by
`studies/12_clutter_scaling/run.py --parts videos`. Each is the first trial in study 12's trials.csv with that N and
outcome. **Made before the parked-cylinder fix (2026-11-29)**: every replay ended with the saved outcome, but 3 of the
6 single videos (n03_fail_still_blocked, n06_success, n06_fail_jammed) differ from the saved trial in arm force,
because study 12's trials depended on what each worker had run before (videos.csv, `replay_matches`).

| video | trial | what it shows | length | size |
|---|---|---|---|---|
| n03_success.mp4 | 0 | sweep gray_1 -80 deg, 8.6 cm; then the red comes out | 21.3 s | 0.82 MB |
| n03_fail_still_blocked.mp4 | 4 | sweep gray_0 +8 deg, 4.2 cm; the pick shoves gray_0 off the board | 20.5 s | 0.69 MB |
| n06_success.mp4 | 0 | sweep gray_2 +66 deg, 10.5 cm; then the red comes out | 20.4 s | 0.88 MB |
| n06_fail_jammed.mp4 | 3 | sweep gray_4 -152 deg, 9.5 cm; pinned against a wall | 24.6 s | 0.95 MB |
| n10_success.mp4 | 7 | sweep gray_5 -155 deg, 4.0 cm; then the red comes out | 22.1 s | 1.07 MB |
| n10_fail_toppled.mp4 | 5 | sweep gray_8 +35 deg, 5.7 cm; a cylinder topples | 13.1 s | 0.44 MB |
| successes_n03_n06_n10.mp4 | 0, 0, 7 | the three successes side by side, top-down only, the whole board in each | 22.1 s | 1.02 MB |

## study13/: heuristic against random sweeps

Top-down view with the stroke as an arrow (and, for the heuristic, its aimed blocker ringed) | wrist camera. Made by
`studies/13_heuristic_vs_random/run.py --parts videos`; each is the first trial in study 13's trials.csv of its kind
(the successes: the first heuristic one at each difficulty),
and every replay matched its saved trial exactly (videos.csv). No heuristic trial jammed, so there is no such video.

| video | trial | what it shows | length | size |
|---|---|---|---|---|
| heuristic_toppled.mp4 | N 2, scene 5 | push gray_0 to the left (+72 deg, 10.8 cm); a cylinder topples | 9.6 s | 0.30 MB |
| heuristic_not_retrieved.mp4 | N 2, scene 0 | push gray_0 to the right (-54 deg, 13.8 cm); the pick then shoves gray_0 off the board | 25.8 s | 0.97 MB |
| random_toppled.mp4 | N 2, scene 34 | random stroke +150 deg, 6.3 cm; a cylinder topples | 15.1 s | 0.51 MB |
| random_no_contact.mp4 | N 2, scene 0 | random stroke +106 deg, 3.2 cm, touching nothing; the pick shoves gray_0 off the board | 21.9 s | 0.64 MB |
| heuristic_success_easy.mp4 | N 2, scene 1 (easy, 1 blocker) | push gray_0 to the right (-96 deg, 8.9 cm); then the red comes out | 20.7 s | 0.78 MB |
| heuristic_success_medium.mp4 | N 3, scene 0 (medium, 2 blockers) | push gray_0 to the left (+74 deg, 17.5 cm); then the red comes out | 27.0 s | 1.03 MB |
| heuristic_success_hard.mp4 | N 4, scene 15 (hard, 3 blockers) | push gray_1, right in front of the red, to the left (+91 deg, 13.7 cm); the pick then fits between the other two | 24.8 s | 1.04 MB |

## study14/: the I-M4M-style planner

Top-down view with each sweep's stroke drawn during that sweep | wrist camera. Made by
`studies/14_imm4m/run.py --parts videos` from the stored plans (3-sweep budget); both replays matched their saved
outcomes (videos.csv).

| video | scene | what it shows | length | size |
|---|---|---|---|---|
| imm4m3_success_most_sweeps.mp4 | N 3, scene 56 (medium) | gray_1 pushed left twice (+90 deg, 4.5 cm each), then gray_0 left (+90 deg, 9.5 cm); the red comes out. The 1-sweep budget solved this scene with one sweep: depth-first search found the longer plan first | 33.6 s | 1.36 MB |
| imm4m3_failure.mp4 | N 3, scene 80 (medium) | three valid sweeps (gray_1 +0 deg 1.5 cm, gray_0 -27 deg 8.0 cm, gray_0 +0 deg 4.5 cm), none making the red retrievable within 14 simulations; the pick then shoves gray_1 off the board | 35.2 s | 1.37 MB |

## study15/main/: PHIS + fallback (relaxed rule), 3-sweep budget

Top-down view with each sweep's stroke drawn during that sweep | wrist camera. Made by
`studies/15_ph/run.py --variant main --parts videos` from the stored plans; all three replays matched their saved
outcomes (videos.csv). Picks: `VIDEO_PICKS` in that run.py (the most-sweep trial of each kind, a scene filmed once).

| video | scene | what it shows | length | size |
|---|---|---|---|---|
| main_phis_fallback3_hard_success.mp4 | N 5, scene 28 (hard, 3 blockers) | gray_0 pushed out, then gray_2; the red comes out. 2 sweeps, 1 of them a fallback | 27.2 s | 1.14 MB |
| main_phis_fallback3_beats_imm4m.mp4 | N 8, scene 3 (hard, 4 blockers) | gray_3, then gray_6 (both fallbacks); the red comes out. I-M4M made no plan here: its one CBS call found no solution | 29.9 s | 1.38 MB |
| main_phis_fallback3_failure.mp4 | N 5, scene 39 (hard, 3 blockers) | gray_0 pushed three times (all fallbacks), the red still blocked when the budget runs out. I-M4M (3 sweeps) retrieves this one | 40.0 s | 1.61 MB |

## study16/: the combined planner (rule B, relaxed rule), 3-sweep budget

Top-down view with each sweep's stroke drawn during that sweep | wrist camera. Made by
`studies/16_combined/run.py --parts videos` from the stored plans; all three replays matched their saved outcomes
(videos.csv). Picks: `VIDEO_PICKS` in that run.py (the success with the largest group-CBS group, on a hard scene; the
success with a group-CBS group of 2+, most sweeps; a failure; a scene filmed once).

| video | scene | what it shows | length | size |
|---|---|---|---|---|
| combined3_group_cbs_hard.mp4 | N 10, scene 30 (hard) | one group-CBS sweep pushes gray_5, gray_0 and gray_7 together; the red comes out | 24.8 s | 1.19 MB |
| combined3_group_of_2_plus.mp4 | N 6, scene 22 (hard) | gray_3 and gray_2 pushed as a group, then gray_2 again; the red comes out | 35.8 s | 1.63 MB |
| combined3_failure.mp4 | N 8, scene 5 (hard) | gray_4, then gray_3, then gray_3 and gray_6 together; the red is still blocked after 3 sweeps | 55.6 s | 2.34 MB |
