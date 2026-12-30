# SO-101 paired search profile

Each task evaluates the same scene and seed on one pinned CPU in two fresh processes, alternating order by scene index. The reference is a source snapshot from before the native port. The candidate enables scan, dense, stroke, ik, sample and rank. The four calibration slots are separate from the 320 main slots. Configuration 394 uses Aware192 with beam width three, at most three straight sweeps and a 32-call limit. Both runs turn off the optional search kernels for independent end-to-end physical replay.

The report compares sampled banks and ordering, grasp status and footprints, commands, successor fingerprints, deterministic attempt logs, final archive hash and replay result. It counts simulated steps separately from collision calls. The Python reference measures step time around the binding. The optimized build uses a linker timer on the native calls. The report includes instrumentation overhead. Grasp planning, blocker scans, sampling and ranking are nested in proposal generation. VAMP timings cross phases.

## Check both robot adapters

Use the same dependency tree as the [shelf build](../../docs/shelf-search.md), with the intended interpreter in `PYTHON`. Both suites share the [allocation counter](../native_checks/allocations.cpp).

```bash
for robot in kuka_checks so101_profile; do
    bash "experiments/$robot/check.sh" "$DEPS" strict
    bash "experiments/$robot/check.sh" "$DEPS" sanitize
done
```

Strict mode links GNU wrappers for ordinary and aligned scalar and array calls to C++ new. A positive control exercises the counter. KUKA checks selected operations and explicitly permits cold workspace initialization. SO-101 checks the calls exercised by the focused differential tests, including repeated geometry queries. The wrappers cannot count Python, NumPy, malloc, or allocations within external libraries. The dynamically growing RRT tree is outside these probes. Clang sanitizer mode instruments the project translation units for address and undefined behavior errors and disables Python exit leak reporting. The allocation-only test is skipped in sanitizer mode.

## Amarel

The submitted directory contains the two source archives `before.tgz` and `after.tgz`, the scripts, and a SHA-256 manifest. Its parent supplies `headers/` with the pinned VAMP dependencies and Eigen, `reference.tar.gz` with models and simulator assets, and `runtime.tar.gz` with the pinned Python 3.12 dependencies under `deps/`. The pilot builds both shared libraries on the requested CPU type. The main run verifies and reuses those exact binaries. Each split has `control/`, `optimized/`, and `ok/` directories. Each array task owns a distinct block of scene indices starting at zero. Use four tasks in array element zero for the pilot and eight tasks in each of 40 elements for the main panel. After copying the paired records back, run `python3 experiments/so101_profile/report.py /path/to/full` to verify them and regenerate the summary.

To count allocations during an actual VAMP request separately, run `bash experiments/native_checks/routes.sh "$DEPS"`. The probe warms up one feasible direct path per robot, checks three subsequent solutions for exact equality, and prints the iteration count, C++ allocation requests and cumulative bytes for each call. These example routes differ between arms. They characterize repeated allocation, without measuring latency or peak memory.
