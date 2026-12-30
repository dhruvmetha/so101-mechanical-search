# Optional SO-101 grasp selection

The existing benchmark remains the default. For SO-101, pass `retrieval="first"` or `retrieval="max_clearance"` to `make_env`. This works with the common traversals, PHIM and I-M4M. KUKA rejects these options.

```python
from shelf_search import make_env, run

problem = make_env(robot="so101", slot=2276, retrieval="max_clearance")
try:
    result = run(problem, "phis_native", budget=1, archive="trial.npz")
    print(result["direct"], result["calls"], result["replays"], result["ok"])
finally:
    problem.close()
```

The CLI accepts `--retrieval first` or `--retrieval max_clearance`. Add `--min-clearance-m` with a nonnegative value in metres, or supply `min_clearance_m` to `make_env`, to require a minimum physical gap. Omission leaves only hard checks. Choose any operating margin independently of evaluation outcomes.

Both policies check nominal first and then the frozen alternative order (up to 35 more). A planner rejection or a failed trajectory check continues the grid, except for an out-of-bounds red. If nominal IK fails, the grid can start from the live arm and use a mount-up seed or reuse the grasp reference for the pull. Only solved, checked routes may be selected. Root planner seeds match Study 33. Subsequent checks use the stroke endpoint seed.

The minimum is an eligibility filter. First stops at the earliest qualifying grasp. Max checks the whole grid and maximizes the smallest measured gap, retaining the earlier grasp on an exact tie. If none qualifies, the original search starts at the root or keeps the valid successor after separation, settling and checked withdrawal. The decision never uses replay outcomes. The gate consumes time and zero sweep calls. Native deadlines are cooperative and include the gate. A result arriving too late cannot trigger replay.

## Geometry and execution

The shared validator checks the start, the open pick including its bridge, changing finger closure, the held portion of pick, the pull bridge and the entire pull at retimed command frames. The original planner certificates, enlarged arm-shelf checks, payload tilt, board tolerance and full rear-extent extraction check still apply. During transport it uses the holding aperture and rigidly attaches red at its actual center and orientation at acquisition. The replay controller still receives the original squeeze commands.

Scores use uninflated MuJoCo collision shapes. Pairs include moving arm links against shelf, table, base and active cylinders, nonadjacent arm self pairs accounting for model exclusions, and held red against grays and fixed obstacles. Jaw-red contact is allowed only from closure onward, including the jaw meshes. The support board is exempt from the payload distance objective throughout transport under the original shallow penetration check. Stationary clutter pairs, parked objects, the ground below the table and visual geometry are excluded. The score excludes extraction depth beyond the required full clearance of the shelf edge.

The distance calculation uses conservative bounding boxes, then convex support points on the actual shapes, including the compiled mesh hull. GJK bounds the gap between a support plane and a point in the convex difference. A cutoff can prune pairs only when they cannot improve the minimum. Unresolved distances fail closed. This avoids spurious zeros observed with MuJoCo 3.8.1 distance queries on separated shapes. The numerical stopping tolerance of 1 nm is separate from any physical acceptance margin.

The samples do not certify continuous collision freedom, force closure, friction, tracking error or post-grasp slip. Pull bridging in geometry starts from the planned pick endpoint. Replay bridges from the achieved state. Geometry never integrates a retrieval. Only clean continuous physics replay from the initial layout counts.

## Records

A selected direct plan has `direct=true`, zero depth, calls, sweep steps and attempts, and one replay even on failure. Its NPZ contains only `pick` and `pull`. Swept archives also store the original push arrays and phase boundaries. The evaluator reads the saved arrays before execution. Abstention has zero depth, zero replays and no new archive. Use a fresh archive path for each trial.

`root_retrieval` and the per-attempt `retrieval_plan` contain candidate reasons, measured minima in metres, limiting geometry IDs and frame indices (zero is the starting configuration). `retrieval_seconds` sums elapsed selector times, including generation, validation and ranking. It is part of search time for serial runs. Parallel worker durations may overlap. Replay time is separate. Use separate evaluation directories for different policy settings.

## Reproduce the paired diagnostic

Use the environment and native libraries described in [shelf-search.md](shelf-search.md), from the repository root. Study 33 archives must be available locally. Use a fresh output directory. Each live trial can take tens of seconds on a CPU.

```bash
export MUJOCO_GL=disable CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
out=outputs/retrieval-check
python scripts/shelf/retrieval_diagnostic.py freeze "$out"
sha256sum "$out/choices.json" > "$out/choices.sha256"
python scripts/shelf/retrieval_diagnostic.py live "$out"
python scripts/shelf/retrieval_diagnostic.py verify "$out"
sha256sum -c "$out/choices.sha256"
python scripts/shelf/retrieval_diagnostic.py join "$out"
```

The freeze step projects each source record to seed-checked scene data and ordered command pairs. It scores the same pairs for both rankings before the join step reads independent labels. The matched CSV reports validation time for the first qualifying prefix and for the whole archived bank. These omit candidate generation, original planning and replay. Archived controls have empty banks. The live step runs ordinary search on three overlapping layouts and three blocked controls. Verify compares selected names, feasible variant lists and actual arrays. Optional `regenerate` recomputes the six root banks without replay, checking archived distances against the live generator. Use plain Python with assertions enabled for these diagnostic checks.
