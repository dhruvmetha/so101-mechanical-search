# Wide-shelf KUKA SIMD benchmark

The comparison fixes the object layouts, search policy, seeds, time discretization, grasp bank, controller and execution criteria. It measures the combined effect of packed geometry checks, RRT acceleration, vectorized swept footprints and exact reuse. It cannot attribute the speedup to a single component.

## Design

* Use the 320 Study 50 wide-shelf scenes, slots 1000–1319, with 80 per initial blocker count. All 31 direct geometric grasp attempts were blocked.
* Run controlled beam search with Chain192 (414) and Aware192 (394) on every scene. Both use width 3, seed 2311, at most three straight sweeps and at most 32 sweep simulations in total.
* For each planner and scene run the frozen Study 50 code, the optimized code and an additional optimized run with SIMD audit enabled. Each process gets a fresh environment. Alternate the timed order in blocks of four slots. The three runs share one CPU allocation. Exclude the audit run from speedup.
* Keep failures and no-plan outcomes. Search timing includes motion planning and simulated strokes and excludes final replay, process startup and environment construction. A successful outcome requires a fresh full-physics replay of the actual selected commands. Compare reference and optimized versions using the same machine for each pair.
* Compare every attempted action, stage, contacts, charged calls, selected grasps and successor ranks via a deterministic digest. Exclude counters, internal RRT repair logs and timings from this digest. Also compare the plan archive bytes, replay digest and verification flags. The reference must reproduce the archived Study 50 record for the fields enumerated in prepare.py.
* The audit rechecks each accepted SIMD lane against MuJoCo during dense checks and VAMP path queries. Exact queries include unresolved lanes and boundaries. The reported sample counters cover packed dense paths only. A successful comparison establishes agreement on these scenes. It does not guarantee equivalence on arbitrary models.

## Reproduction

Use the project-root build instructions in [the shelf guide](../../docs/shelf-search.md). The full benchmark requires the frozen Study 50 panel, code, cell table and Amarel runtime. The packaged default wide fixture contains the 32 pilot slots only.

1. Create a scratch directory containing reference.tar.gz (Study 50 full/code.tar.gz), runtime.tar.gz, and headers/{vamp,nigh,pdqsort,eigen3}. Record the root path on line one of outputs/kuka-51/cluster and the two archive checksums on the following lines.
2. From the repository root run `python3 experiments/kuka_simd/prepare.py outputs/kuka-51/v3` with a fresh version directory. Transfer this directory to the scratch root. On the cluster create records, progress and ok subdirectories within the version directory.
3. From that version directory run `sbatch --time=00:12:00 --array=109 job.sh smoke`. This builds the kernel on Amarel, checks the full pipeline on slot 1109 and produces the native library and its checksum. Check the slot's ok artifact and the paired outputs before submitting further work.
4. Use the measured smoke time and the historical slow tail to size the rest of the array. Remaining indices are 0–108 and 110–319. The successful smoke counts exactly once. For a new campaign use fresh version directories and retain both source and library manifests.
5. On a compute node inside the version directory run `/usr/bin/python3.12 compare.py` once all results are present. Read RESULT.md, paired.csv and summary.csv. Any disagreement should be investigated before enabling the new backend by default.

The current launcher and collector are in outputs/kuka-51. The collector records the Slurm IDs and verifies the final output checksums. No open laptop connection is needed.
