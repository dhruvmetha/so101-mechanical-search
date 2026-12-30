# Shelf retrieval with SO-101 and KUKA

The goal is to extract the red cylinder from a known arrangement with up to one, two, or three straight sweeps followed by a grasp and pull. The planner knows the poses and geometry. A solution counts only if the selected command sequence also succeeds in an independent MuJoCo replay from the initial scene. This benchmark measures simulation performance. The KUKA iiwa14 model uses a constrained Robotiq 3F configuration and has no hardware validation.

## Run one search

Use a Linux x86-64-v3 machine with Git, a C++17 compiler, Eigen3, and Python. The CPU evaluation used Python 3.12 and MuJoCo 3.8.1. From the project root in a fresh environment run

```bash
python -m pip install -e . pytest
PYTHON=python bash scripts/shelf/build_vamp.sh "$HOME/.cache/shelf-headers"
export MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_shelf_{search,planners,traversals,results}.py
python -m shelf_search kuka_iiwa14_robotiq3f 1604 54 --record trial.json.gz --archive plan.npz
```

The build checks the pinned VAMP, Nigh and pdqsort revisions, compiles both native libraries, and verifies that Python can load them. Set `EIGEN_DIR` if Eigen is outside `/usr/include/eigen3`. Compiled libraries are machine-specific and excluded from Git. After installing a wheel, build the libraries from outside the checkout using the absolute path to the build script so Python resolves the installed package.

The three arguments select a robot, a packaged scene slot and a zero-based configuration index in [design.csv](../shelf_search/data/design.csv). Index 54 selects PHIM with one sweep. Substitute `so101` to use the other environment. The gzip record contains the attempt history, charges, timings and final validation. An archive is created only when search selects a plan. Use new output paths for each trial.

## Model versions

Both robot environments build the physics and collision models with exactly the cylinders in the layout. The SO-101 default (`fresh33`) removes spare bodies before MuJoCo compiles the model. For results through Study 60, use `--fixture fresh33_parked` to reproduce the 14-cylinder SO-101 model on the same layouts. Its unused cylinders could contact the floor outside the shelf and affect solver convergence. A change in model size can change settling, search decisions and replay. Keep the model version with each result and rebuild snapshots when switching versions.

See the [paired cylinder benchmark](../experiments/active_profile/README.md) for the comparison protocol.

## Reproduce the SO-101 baseline

The corrected 320-scene benchmark uses configuration 394, seed 2311, 32 sweep calls and at most three straight sweeps. The following command selects its settings on one main layout. Use a fresh archive path on each invocation.

```bash
SO101_SIMD=1 SO101_STRICT=1 SO101_KERNELS=scan,dense,stroke,ik,sample,rank \
  python -m shelf_search so101 1604 394 --fixture fresh33 --sweep-planning lazy --archive plan.npz
```

The [solvability audit](../experiments/recovery/README.md) deliberately permits many independent searches on each failed scene. Keep that coverage separate from the baseline's success rate.

## Lazy sweep planning

Use `make_env(..., sweep_planning="lazy")` or pass `--sweep-planning lazy` on the command line. Use `legacy` (the default) for historical experiments. Enable the native kernels described below to reproduce the paired comparison. For example, run a single SO-101 pilot from the project root after building the libraries.

```bash
SO101_SIMD=1 SO101_KERNELS=scan,dense,stroke,ik,sample,rank python -m shelf_search so101 542 394 --sweep-planning lazy
```

The [shared generator](../shelf_search/robots/sampling.py) supplies endpoint pairs to the existing ranker. Each of the 192 slots in Aware192 has its own seeded random stream. Uniform, cylinder and blocker draws contribute 64 slots each. A failed endpoint screen retries only that slot. Aware192 considers the top 64 per node. A subsequent motion-planning refusal consumes an attempt with zero simulation charge.

KUKA already defers full path validation. Its native generator uses the shared bank with a fixed hand pose. SO-101 estimates the starting offset using closed-hand geometry in a radial frame, then checks endpoint IK. The estimate targets 5 mm of clearance and may saturate at the search limit. It cannot certify the approach. For every selected sweep the robot adapter builds the full trajectory, validates shelf clearance and checks the path into clutter before physical stepping. Withdrawal, retrieval and independent replay use the existing checks. Different early screens can change SO-101 proposals and outcomes. Planner-specific generators such as PHIS retain their internal rules.

See the [paired benchmark](../experiments/lazy_profile/README.md) for correctness gates and timing definitions.

## Shared operations and SO-101 acceleration

Both robots reuse [search storage](../shelf_search/robots/workspace.py) and the [single-goal VAMP workspace](../shelf_search/robots/routes.hh). Set `SHELF_VAMP_REFERENCE=1` to compare routes with the pinned upstream solver. See the [paired allocation and timing protocol](../experiments/native_profile/README.md) for lifetime rules, measurement limits and verification steps.

Both robots use the same planner and environment interfaces, [native build settings](../shelf_search/robots/build_native.sh), [blocker scan](../shelf_search/robots/obstruction.hh), [footprint projection](../shelf_search/robots/footprint.py), [contact propagation](../shelf_search/robots/ranking.hh), and [ranking utilities](../shelf_search/robots/ranking.py). Robot adapters provide joint mappings, feasible grasps, collision rules and controls.

A nominal grasp is a possible approach, closure and extraction planned with the movable gray cylinders temporarily parked. After restoring the cylinders, the planner checks which grays intersect each path. This information helps rank sweeps. The resulting plan still needs a fresh retrieval check in the post-sweep arrangement and an independent physical replay.

Enable the SO-101 operations in a new process after rebuilding. The reference Python operations remain available by leaving the variable empty.

```bash
SO101_SIMD=1 SO101_KERNELS=scan,dense,stroke,ik,sample,rank python -m shelf_search so101 2905 394 --budget 32
```

The native operations cover obstacle scanning, batched path validation, isolated sweep and release monitoring, side IK steps, start-offset collision queries and geometric ranking. Both adapters use the same AVX2 forward kinematics and collision screening across four configurations. Unresolved cases go to MuJoCo. SO-101 keeps the iterative linear solve in NumPy and uses its own jaw trajectory. The two robots have different grasp geometry, controllers and release conditions. See [validation and profiling](../experiments/so101_profile/README.md) for the paired protocol and allocation checks.

## Shared SIMD collision checks

Rebuild the shared libraries as above before enabling the optimized backend. Set the environment variables before creating an environment. Leave them unset for the scalar reference.

```bash
SO101_SIMD=1 SO101_SIMD_AUDIT=1 SO101_KERNELS=dense,scan python -m shelf_search so101 542 394 --sweep-planning lazy
KUKA_SIMD=1 python -m shelf_search kuka_iiwa14_robotiq3f 31 414 --fixture kuka_wide --budget 32
KUKA_SIMD=1 KUKA_SIMD_AUDIT=1 python -m shelf_search kuka_iiwa14_robotiq3f 31 414 --fixture kuka_wide --budget 32
python -m pytest -q tests/test_kuka*.py
```

On x86-64-v3, four double-precision configurations share forward kinematics and collision tests using AVX2. The checker covers the six SO-101 or 13 KUKA arm and hand hinges, attached cylinder, fixture, self-collision and clutter. It uses bounding volumes and separating axes, including projected mesh vertices near cylinders. Ambiguous cases fall back to MuJoCo. The first and last samples of a dense path are checked exactly, and the 2 ms sampling interval is unchanged. The audit flag adds an exact query for each SIMD clearance decision, so use it separately from performance measurements.

Each thread has separate scratch storage for dense and routing queries. The optimized fixtures use at most 96 geoms. Larger models use exact MuJoCo validation. The VAMP checker can omit stationary pairs and intentional attachment contacts on models with standard masks. SO-101 exempts the held cylinder against the arm, while the KUKA exemption applies only to designated finger pads. Unsupported models retain the original contact filters. Use the [paired audit](../experiments/grasp_profile/README.md) to check behavior and cost.

SO-101 shares identical closed extractions only during a single fixed parked grasp scan. Every opening retains its own approach and closure. Each KUKA environment owns its grasp cache. Grasp commands require identical scene parameters and target XY. Parked trajectory reuse also depends on model and parked poses. By default, footprints require matching target pose and command bytes. The optional [ranking cache](../experiments/kuka_rank_reuse/README.md) permits small changes to both for ranking only. The checker scans the current gray objects again. A cached ranking result cannot approve retrieval. MuJoCo still simulates every charged sweep and independently replays the selected sequence.

See the [paired Amarel benchmark](../experiments/kuka_simd/README.md) for the 320-scene protocol and limitations.

## Native KUKA search operations

After rebuilding, run the same Aware192 configuration as the [native benchmark](../experiments/kuka_native/README.md) on a bundled pilot scene with the following command.

```bash
KUKA_SIMD=1 KUKA_RANK_REUSE=1 KUKA_KERNELS=scan,stroke,trajectory \
  python -m shelf_search kuka_iiwa14_robotiq3f 31 394 --fixture kuka_wide --budget 32
```

The three entries enable geometric blocker scans, isolated stroke execution and batched trajectory generation respectively. Omit any entry to use the corresponding reference path. The independent final replay always uses the Python control loop. The native stroke loop calls MuJoCo directly, so a Python timer around `mj_step` only sees replay when `stroke` is enabled.

## Try the wider KUKA shelf

Use `--fixture kuka_wide` for a 60 cm wide, 25 cm deep bay with a 23 cm opening and cylinders 7 cm in diameter and 12 cm tall. The shelf floor is 32 cm above the robot base plane and its front edge is 91 cm forward. The original `kuka02` fixture remains the default.

```bash
python -m shelf_search kuka_iiwa14_robotiq3f 31 340 --fixture kuka_wide --budget 12 --record wide.json.gz --archive wide.npz
```

In Python pass `fixture="kuka_wide"` to `make_env`. Select slots with `panel(robot, "pilot", fixture="kuka_wide")`. The [wide panel](../shelf_search/data/kuka_wide.json) also includes 320 main layouts with 80 per blocker count. Use `panel(robot, "main", fixture="kuka_wide")` for this split. The 32 pilot layouts use independent coordinates. Match results by fixture and slot together. The pilot has eight layouts per total cylinder count from two to five. Each target was retrieved in isolation. In clutter, all 31 direct geometric grasp candidates failed and replaying the isolated retrieval also failed. Layout selection did not use any sweep outcomes.

## Use the same planner on either robot

```python
from shelf_search import make_env, run
from shelf_search.benchmark import panel

robot = "kuka_iiwa14_robotiq3f"
problem = make_env(robot=robot, slot=panel(robot)[0])
try:
    result = run(problem, "predict192", traversal="uct",
                 depth=3, budget=32, controlled=True)
    print(result["calls"], result["depth"], result["ok"])
finally:
    problem.close()
```

Keep one environment per worker process. The calibrated SO-101 runtime still uses process-local settings. Use `problem.reset(seed=...)` to start a new search on the same layout. Reset invalidates earlier snapshots. Planners can branch from a snapshot and return a candidate plan. Only the evaluator replays it, once. A failed replay ends that trial.

## Where to make changes

| Change | Code |
|---|---|
| Scene fixtures, branch restoration, transition contract | [envs](../shelf_search/envs) |
| Robot geometry, controller, motion validation and simulator state | [robots](../shelf_search/robots) |
| Which straight sweeps to propose and how to rank them | [proposals](../shelf_search/proposals) and the robot's geometry functions |
| Which state to expand next | [search](../shelf_search/search) |
| Methods with their own search loop, PHIM and I-M4M | [planners](../shelf_search/planners) |
| Call budget, selection, independent replay, result checks | [evaluation](../shelf_search/evaluation) |

The SO-101 adapter keeps the calibrated simulator and earlier primitives private under `robots/so101/runtime`. KUKA uses separate motion and gripper geometry. The two adapters share the search and evaluation interfaces. Neither needs an experiment output directory. The benchmark uses CPU MuJoCo. Historical MJX-Warp throughput experiments are separate.

## Benchmark and interpretation

Each default fixture has 320 main scenes and 16 disjoint pilot scenes. The main panels share slot IDs and object counts. Their shelf dimensions, positions and initial grasp obstructions are robot-specific. A blocker is an object obstructing the reference retrieval for that robot. The count does not establish the minimum number of sweeps. Compare methods on identical layouts within a fixture. Cross-robot scores describe two different fixtures.

* The baseline block has 54 generators with width-three beam search, plus PHIM and I-M4M with their own traversal, each at horizons 1, 2 and 3.
* The controlled block crosses the 54 generators with beam, breadth-first, depth-first and UCT at horizons 2 and 3. An internal node closes after four charged attempts or one indivisible batch for batched methods.
* This gives 600 configurations per layout. Each has a maximum of 32 simulated sweep calls across the entire search, seed 2311 and at most one terminal replay. I-M4M has a 120-second search deadline. Geometric rejections consume time and zero simulation calls. Simulated misses consume calls. Failure to solve within budget does not prove infeasibility.
* Report all scenes including no-plan, timeout and failed-replay cases. Count failures by stage per attempt. Search time includes proposal generation, motion planning and sweep simulation. Stroke time is a subset. Setup and final replay are separate. Report any interrupted workers and replacement trials.

Generate a deterministic full manifest without running simulations with

```bash
python scripts/shelf/shards.py full 420 --robot kuka_iiwa14_robotiq3f > items
```

Use `--robot so101` for the matching SO-101 design. Pilot and regression manifests cover both robots without a robot argument. The [Slurm scripts](../scripts/shelf) expect a frozen code archive with built libraries, the manifest, checksum files and an adjacent Python dependency archive. Each zero-based Slurm array task reads one line of the manifest and runs one subprocess per cell. Collect the traces with `python scripts/shelf/collect.py RUN_DIR`, then run `python scripts/shelf/report.py RUN_DIR ROBOT`. Check the missing-cell lists and raw error logs before interpreting results. The full report requires each configuration and scene exactly once.

## Keep the research question testable

Compare a simple generator such as `cylinder` with `predict192` under the same traversal and budget. Hold the generator fixed when comparing traversals in the controlled block. Measure verified retrieval at equal budgets, including search time. An improvement in clearance or success on selected plans alone can hide a drop in how often the planner finds a plan. A simpler sampler that matches verified retrieval and costs less is evidence against adding another model. Any retrospective best-of-many selection uses privileged outcomes and must stay separate from a deployable policy.

## Reproduce a CPU array

The Amarel workers use Python 3.12 and a sibling `runtime.tar.gz` with Python packages under `deps/`, including NumPy's shared libraries. Use a fresh directory per run. With the CPU libraries already built for the worker platform, the following stages a manifest and checksums. Run it from the repository root with `ROOT` set to a directory containing the runtime archive.

```bash
set -euo pipefail
run_dir="${ROOT:?}/kuka"
mkdir "$run_dir"
python scripts/shelf/shards.py full 420 --robot kuka_iiwa14_robotiq3f > "$run_dir/items"
tar czf "$run_dir/code.tar.gz" --exclude='__pycache__' --exclude='.ruff_cache' \
    shelf_search scripts/shelf so101sim models pyproject.toml
cp scripts/shelf/{worker,collect}.sh "$run_dir"
(cd "$ROOT" && sha256sum runtime.tar.gz) > "$run_dir/deps.sha256"
(cd "$run_dir" && sha256sum code.tar.gz deps.sha256 items worker.sh collect.sh > hashes)
```

For an allocated campaign, submit `worker.sh` from that run directory with a zero-based array of 420 tasks, for example 16 CPUs per task. After all tasks terminate, submit `collect.sh` from the same directory as a zero-based array, for example 42 tasks. Collection partitions the 420 input shards by array stride. A partial array, missing traces or worker errors require checking before scoring. Preserve original diagnostics whenever a cell is rerun.
