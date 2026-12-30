# Lazy motion planning comparison

Compare the frozen Study 58 implementation with the shared endpoint generator. Each robot uses its own prior 320 layouts with 80 per blocker count. The SO-101 fixture is `fresh33`. KUKA uses the full archived `kuka_wide` fixture. The held-out pilot slots are 542 and 2059 for SO-101, 13 and 3 for KUKA. The planner is configuration 394, Aware192 with beam width three, at most three straight sweeps, seed 2311 and 32 simulation calls. This experiment changes the SO-101 proposals as well as when paths are checked. It measures their combined effect.

## Checks

Run `python -m pytest -q tests/test_{lazy_bank,lazy_guards,so101_lazy}.py` with both native libraries built. The guard tests use real actions and force refusals at each gate. The [worker](worker.py) also tracks the gates for every simulated sweep in each benchmark cell. Every stroke must have passed the full path and entry checks on that attempt. The number of charged strokes must agree with the number of executions and recorded MuJoCo steps. A candidate rejected before integration costs zero simulation calls. Final plans receive one independent physical replay. Replay failure stays in the denominator.

The [pair verifier](verify.py) checks scene identity, pinned CPU and reference behavior against Study 58. KUKA must also preserve proposals, ordering, decisions, successor states, returned commands and replay outcomes across modes. SO-101 can gain or lose solutions. Report the counts in both directions.

## Reproducing and reading a run

The Amarel run directory holds immutable `before.tgz` and `after.tgz` source snapshots, `probes.tgz` containing the [Study 58 profiler](../native_profile/measure.py), the two original instrumented Study 58 libraries (native source unchanged), the full KUKA fixture and per-index prior outcomes and evidence in `history.json`. The parent supplies `reference.tar.gz` and `runtime.tar.gz`. The manifest pins the worker inputs. Both sides load the same native binary for a robot. Each pair runs sequentially in two fresh processes on one pinned logical CPU. Odd indices run the new implementation first.

Run `paired.sh ROBOT pilot` as one two-task array element, then `paired.sh ROBOT full` as 40 groups of eight tasks. Check `ROBOT/SPLIT/ok` and group completion markers. After checksummed collection run `python experiments/lazy_profile/report.py RUN/ROBOT/full` with the report script directory on Python's default script path. The report validates every pair before writing `RESULT.md` and `summary.csv`.

Search timing includes proposals, validation, instrumentation and search-time physics. The main timing table partitions wall time. The lower table contains nested timers. For example the SO-101 offset search and pre-ranking path checks are already in the proposal cost. The selected path timer on KUKA covers fixture validation. Its path construction is included under other attempt work. Replay and archive handling are reported separately. Times include all scenes, even those that never return a plan.
