# SO-101 cylinder model comparison

This experiment changes which bodies MuJoCo compiles. KUKA already instantiates the cylinders listed in each layout. SO-101 used to settle a fixed pool of 14 cylinders even when a scene contained only two to five.

The control uses frozen Study 60 code. The candidate uses the same layouts with unused cylinders removed from both the physical model and its collision probe. Both use the same native library, lazy sweep planning, Aware192, beam width three, at most three straight sweeps and a budget of 32 simulated sweeps. The order of the two runs alternates by panel index. Each pair uses the same CPU core.

1. Run the two held-out pilot layouts and repeat the candidate with the SIMD audit enabled. Check that enabling the audit preserves all recorded decisions and outcomes.
2. Run all 320 layouts, 80 per initial blocker count. Compare each control's recorded evidence and outcome against the frozen reference. Check the candidate's model size, active names, floor contacts at reset, budget and independent replay accounting.
3. If a control success disappears, replay the archived control commands on the candidate model. Check the archive digest before and after replay. Keep this diagnostic outside the planner's time, budget and success count.
4. Run `PYTHONPATH=. python3 experiments/active_profile/report.py <run>/so101/full` on the collected records. The run directory must contain `history.json` and the panel directory must contain the paired JSON records and verification files.

Report mean search and replay times over **all** layouts. Search excludes model setup and final replay. Physics time covers steps during search. Dividing total physics time by total steps separates step cost from changes in how much work search does. Equal step counts alone do not imply identical commands. Differences in grasp or proposal digests can reflect small coordinate changes even with the same ordering.
