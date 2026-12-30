# KUKA search profile

This measures the optimized Aware192 search with the tolerant ranking cache on the 320 Study 52 scenes. Each single-threaded worker runs a fresh process. Its only changes to the benchmark are timers and counters, installed at runtime. All three approaches to timing below use elapsed wall time.

* The original Study 52 times include no new instrumentation. The original sweep timer surrounds the entire call to execute a simulated stroke and release.
* Study 53 measures the same run again, timing selected Python functions and MuJoCo calls. The search timer starts after environment construction and ends before independent replay. The replay timer includes freezing the plan and rebuilding the model. Scenes without a plan have zero replay cost. The timer around mj_step includes Python binding overhead. The timer around mj_fwdPosition measures position-stage work during nominal retrieval scans, without advancing the simulation clock.
* For the original search, the physics-only estimate applies each scene's measured fraction of time in mj_step to that scene's original sweep timer. The original run did not measure this directly. The repeat and original may use different CPUs. Their difference is not an estimate of instrumentation overhead.

The main table subtracts nested times so the parts sum to one search. Monitor.step is one helper inside the simulation loop. The rest of that loop includes control updates, more contact processing, boundary checks, tracking diagnostics, setup and timing overhead. These residuals contain a mix of Python and native work. They do not directly measure the time a C++ implementation could save.

## Reproduce

In the Study 51 scratch root, retain v3 and the completed rank52 run. Put job.sh and measure.py in a new profile directory with empty records and ok subdirectories. Create a SHA256 manifest for those two scripts, ../rank52/trial.py, ../rank52/reuse.py, ../reference.tar.gz, ../runtime.tar.gz, ../v3/overlay.tar.gz and ../v3/k51.so. The production copy is in outputs/kuka-53/profile53.

Use array index 109 as the pilot, then run 0–108 and 110–319 once on the same partition. The script maps each index to the slot by adding 1000. It checks the untimed record, including decision, command archive and replay hashes, against the original near result before publishing a JSON file. It also reconciles instrumented physics steps with the recorded step counts. After all 320 finish, run report.py in the directory containing records. The analysis uses the Python standard library.

profile.csv has one row per scene. summary.csv averages seconds over all scenes in each group and sums counts. In both files, scan_s is part of bank_s, which is part of proposal_s. physics_s is part of stroke_s. replay_physics_s is part of replay_s. The nested rrt_s and packed_s counters span multiple stages. Only the first table in RESULT.md is a partition of search time.

## Instrumenting the C++ backend

Study 55 measures the three native operations on the same frozen 320 scenes from Study 54. native.sh builds an instrumented copy in a temporary directory, adding linker wrappers from timers.cpp. It changes no production sources. The monotonic clock surrounds only direct calls to mj_step, mj_fwdKinematics and mj_collision from the KUKA library. Internal calls made by MuJoCo itself are outside the linker interception. A step includes the contact and solver work performed inside it. The separate Python replay is timed independently.

The native profiler uses the existing Python phase timers from measure.py and the paired comparison from the frozen native54v1 run. It checks every scene against its original decision and intermediate result hashes, replay and integrator step counts. Counters are thread-local and are for this single-threaded CPU setup. C++ timing includes clock-read overhead. The original run and the repeat may have used different CPUs.

For reproduction use the outputs/kuka-55/profile55 manifest and the same scratch root as Study 54. Create empty records and ok directories. Use native.sh pilot for array index 27 first, then native.sh run for 0–26 and 28–79 after verifying the pilot and setting the time limit. Each allocation runs four consecutive slots, one per blocker count, each in its own process. Run native_report.py with the directory containing records as the argument. Native times in the first table are exclusive. The scan, replay, and packed path subcategories described afterward overlap that table.

## Paired Study 56 profile

The paired harness runs configuration 394 on the frozen Study 50 wide panel with seed 2311. Build the new library in the pilot using the exact flags in paired.sh. Reuse Study 55's instrumented control library and Study 54's Python sources. The overlay adds the current KUKA package, shared environment and proposal registry. Both builds use the same timer wrappers. The control profile and the new profile are both measured again.

Use a sibling of profile55 containing paired.sh, pair.sh, native.py, measure.py, timers.cpp, overlay.tar.gz and a checksum manifest. Pre-create pilot and full directories with control/records, optimized/records and ok subdirectories. Run paired.sh pilot with four tasks on array index 27. Check all four paired outputs and CPU masks and use elapsed time and the historical longest scene to size the full run. Run paired.sh full with five exclusive Sapphire Rapids nodes as array indices 0 through 4, each with 64 single-threaded workers. Slot 1000 plus the global task index determines the scene. Each pair runs in separate interpreter processes on a single pinned core. Control runs first in half the pairs within each blocker stratum. The pilot is excluded.

Check 320 full completion markers and all five job exits. From the repository root, pass the full data directory and the frozen Study 54 pairs directory to paired_report.py. Every recorded layout, path, command, outcome, successor and replay is compared to the original. All generated proposals and their full permutations are hashed after timing and compared across the two concurrent versions. Only a complete verified panel produces a report. The control_* and estimated_control_physics_s fields in per-build CSV files refer to historical Study 54 and are retained for compatibility. Use the measured search_s and physics_s columns of the two fresh profiles for comparisons.
