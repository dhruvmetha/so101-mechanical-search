# KUKA native operations

The KUKA backend keeps the existing policy and controller. Three native operations are available independently through the existing MuJoCo/VAMP shared library. Build that library with shelf_search/robots/kuka/vamp/build.sh and the same VAMP, Nigh, pdqsort, Eigen and MuJoCo 3.8.1 inputs used for the dense checker.

To reproduce the optimized search, set these variables before creating the environment.

```bash
export KUKA_SIMD=1
export KUKA_RANK_REUSE=1
export KUKA_KERNELS=scan,stroke,trajectory
```

Unset KUKA_KERNELS for the previous implementation. A comma-separated subset enables just those operations. The scan acceleration applies to the SIMD dependency path. KUKA_RANK_REUSE independently controls the small-tolerance ranking cache from Study 52. Both sides of this benchmark enable it. The SO-101 backend is unchanged.

## Semantics

* **scan** computes kinematics at each nominal pose, including the rigidly attached target on lift and pull. Bounding spheres and transformed bounding boxes reject distant pairs. MuJoCo collision detection resolves possible contacts. Once a gray is recorded, another contact with the same gray cannot change the set. Explicit contact pairs, extra margins and unsupported bounds disable the spatial filter. Projected footprint sampling is unchanged. This pass informs sweep ranking only. Execution approval still requires the dense planner and independent replay.
* **stroke** takes one command array per phase of an isolated sweep. The native loop advances MuJoCo every 1 ms with the same interpolated commands. It records contact intervals, peaks and settling in one pass. Python applies the event rules, including loss and recontact, and saves the complete successor state. Final replay executes the full plan in a fresh model using the original Python loop.
* **trajectory** batches interpolation, inverse kinematics and joint-limit checks. It retains Python hypot and batched NumPy matrix products to preserve the scalar rounding behavior. The build disables multiply-add contraction for the three new files and sin/cos fusion for the trajectory file. Never enable fast-math for this comparison. The command regression tests check raw bits.

## Paired protocol

Use the same scratch root as Study 52 with rank52, v3, reference.tar.gz, runtime.tar.gz and headers. In a new sibling directory place job.sh, paired.py, an overlay.tar.gz containing shelf_search/robots/kuka without binary or bytecode files, and empty ok, pairs and failures directories. Pin the sources, previous kernel, runtime, reference and overlay inputs in a SHA256 manifest. The exact snapshot used for this study is in outputs/kuka-54/native54v1.

Run the pilot on array index 109 with job.sh pilot. It builds the shared library on a compute node and writes native.sha256. Check the complete pair and measure its runtime before sizing the remaining array. Use job.sh run for 0–108 and 110–319. Each index maps to a unique slot by adding 1000. The original and optimized searches start in separate Python processes on the same CPU. Order alternates every four scenes. The baseline uses the frozen previous package and kernel. Both use configuration 394 and seed 2311.

Each process retains intermediate results and hashes them after the search timer stops. The per-slot comparison checks geometry, trajectories, stroke events, object poses, velocities, warm starts, achieved joints, search decisions, plan bytes and final replay. The base must also reproduce every non-timing outcome in the original Study 52 row. Any disagreement makes the task fail and saves traces under failures. Only rerun infrastructure interruptions after checking the scheduler and logs. Run report.py with the directory containing pairs as its argument after all 320 successful comparisons.

Study 53's Python timer around mj_step cannot measure steps inside the native loop. Use the complete sweep timer for comparisons across these versions. The individual operation timings are inclusive and overlap. The verified speedup is the ratio of mean whole-search times.

## Study 56

The preceding configuration reproduces Study 54 with its frozen library. To use the new kernels with a current rebuild, set the switches before creating the environment.

```bash
export KUKA_SIMD=1 KUKA_DENSE_REUSE=1 KUKA_RANK_REUSE=1
export KUKA_KERNELS=scan,stroke,trajectory,sample,rank
```

The dense workspace belongs to the calling thread. It caches invariant geometry and collision pairs and refreshes scene transforms on each query. Each grasp probe retains its own command and footprint scratch arrays. The obstruction scan adds a separating plane test using cylinder and mesh support. Uncertain cases still use full MuJoCo collision detection.

* **sample** batches the clearance search and construction of cylinder-conditioned sweep endpoints for 64 and 192 candidates. NumPy draws, retries, uniform proposals, IK and the final shuffle preserve the seeded reference behavior.
* **rank** computes the geometric score, propagates cylinder displacement and counts predicted obstructions in C++. Python and NumPy retain input preparation, compensated lengths and stable tie ordering. The optimized dependency pass can supply contiguous footprint arrays directly. This flag covers the geometry and grasp-aware rankers.

The reference paths remain independently selectable. The SO-101 adapter continues to use scalar sampling. See [native checks](../kuka_checks/README.md) and [paired timing](../kuka_profile/README.md).
