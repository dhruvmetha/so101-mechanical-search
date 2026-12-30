# KUKA ranking footprint reuse

Does the cost of projecting low arm and payload geometry justify approximate reuse when the target barely moves? This is an opt-in experiment. Enable both `KUKA_SIMD=1` and `KUKA_RANK_REUSE=1` before creating the robot. The default uses exact keys.

The cache holds one projection per named grasp, per robot and model. It compares the current pose and commands to the original projection. Translation must be within 10 µm and rotation within 10 µrad. Each sample must retain its phase and the sum of absolute command changes must stay within 10 µrad. These limits accommodate the small motion measured after simulated settling. They are experimental choices. Near matches use an extra 50 µm of disc radius once, with no accumulated inflation or drift. This padding is a ranking heuristic and provides no collision certificate.

The optimization only affects predicted positions of displaced gray objects. The planner computes the current nominal path, including any repairs, and checks gray contacts along it on every query. The planner continues to check actual trajectories and replay selected plans independently. A difference in proposal order is possible. Report changes to decisions, plans and verified retrievals even if the total number of successes stays the same.

## Paired run

Use the immutable [Study 51](../kuka_simd/README.md) scratch root and create a fresh sibling of v3. Copy job.sh, check.py, report.py, ../kuka_simd/trial.py and the new shelf_search/robots/kuka/reuse.py into it. Create progress, records and ok directories. Generate a SHA256 manifest covering job.sh, check.py, trial.py, reuse.py, ../reference.tar.gz, ../runtime.tar.gz, ../v3/overlay.tar.gz and ../v3/k51.so. Check the parent files against their original manifests.

Each Slurm task uses a single CPU for strict, near and audited near runs in separate processes. Timed order alternates by groups of four slots. All use configuration 394, Aware192, seed 2311, beam width three, at most three straight sweeps and 32 simulated sweeps. Chain192 does not call this ranker. Submit array index 109 as the pilot. Check ok/1109 and its paired measurements, then calibrate time and run 0–108 and 110–319. Run report.py from the scratch version directory after all 320 scenes finish.

The comparison fails on historical disagreement in strict mode or disagreement between near and its audited repeat. Each committed result includes the selected plan when present, simulation trace and replay status. In paired.csv, projected_hits counts fresh projections, near_footprint_hits counts approximate reuse and footprint_hits counts exact reuse. Timings exclude the audit and separate final replay from search.
