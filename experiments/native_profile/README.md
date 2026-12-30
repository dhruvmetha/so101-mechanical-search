# Paired search and memory checks

Measure the cost of a complete Aware192 search on each robot. Configuration 394 uses beam width three, at most three straight sweeps, 32 simulation calls and seed 2311. The SO-101 panel is `fresh33`. The KUKA panel uses the archived full `kuka_wide.json`. Each panel has 80 scenes per blocker count from one to four. The two robots have different layouts. Compare each build against its own robot's reference.

## Storage and lifetimes

* One environment owns the search storage. Reset invalidates old state handles. Reserve snapshots for up to 32 calls and action slots for the root and successors. Grow when necessary. A capacity hint must never prune a search. SO-101 stores full simulator data. KUKA retains the compact state required by its adapter.
* The shared numeric buffers belong to their caller. A new request for the same buffer can overwrite its contents. Model-specific scratch must be replaced on a model change. Independent replay and archived commands must outlive temporary buffers.
* The C++ route solver reuses a per-thread tree workspace for the supported single-goal settings. Each query gets fresh tree indices, world data and sampler state. Larger trees can allocate when the nearest-neighbor index splits after 128 entries. Nested queries and unsupported settings use upstream VAMP. Use `SHELF_VAMP_REFERENCE=1` for differential checks.

## Verification

Run the shared checks after building both libraries as described in the [guide](../../docs/shelf-search.md).

```bash
python -m pytest -q tests/test_{storage58,workspace58,routes58}.py
```

For an Amarel comparison, use an empty run directory containing frozen `before.tgz` and `after.tgz` archives of `shelf_search`, the full wide fixture, the two paired shell scripts, `measure.py`, [timers.cpp](../so101_profile/timers.cpp), [allocations.cpp](../native_checks/allocations.cpp) and their SHA-256 manifest. The parent directory holds the pinned headers, model archive and Python runtime used by the earlier profiles. Create `{kuka,so101}/{pilot,full}/{control,optimized,ok}` directories first.

1. Run `paired.sh ROBOT pilot` as one two-task array element at index zero for each robot. This builds the two instrumented libraries. Verify both held-out pairs before starting full arrays.
2. Run `paired.sh ROBOT full` with 40 array elements numbered 0 through 39, eight tasks each. Each pair runs in separate processes on the same core. The order alternates by index. Preserve failed pair logs. Only a matching pair produces an `ok` marker.
3. Collect records with checksums. Run `python experiments/native_profile/report.py RUN/ROBOT/full`. Put the prior KUKA per-slot reference in `RUN/../history.json` and the ordered SO-101 panel in `RUN/../so101_slots.json`. The report verifies pair evidence, panel membership, step accounting and total allocation regressions. Retain both `summary.csv` and `RESULT.md`.
4. Separately run `repeated.sh ROBOT` with `repeated.py` and [probe.py](../native_checks/probe.py) in the run directory. This checks one successful scene per robot twice in the same environment. The second search and independent replay must repeat the solution and issue zero measured C++ heap requests.

## Interpretation

The paired runs include cold search workspace initialization. Report whole-search time across all scenes, including failures. Physical stepping measures MuJoCo integration during search. Geometric queries and replay are separate from that count. Nested timers overlap. Both builds incur the same instrumentation, including evidence collection.

GNU linker wrappers count ordinary, array and aligned C++ `new` calls in the linked translation units. Python, NumPy, external shared libraries and direct C allocation are outside that count. Peak RSS includes the whole process through search. A smaller allocation count can coexist with a larger resident working set or unchanged elapsed time. The warmed regression covers only the exercised paths.
