# How many of the 104 SO-101 failures have a solution?

This is a retrospective search for examples of successful retrieval. Start from the robot code and layout data at commit `08f09e6`. The [cohort](cohort.json) contains precisely the failures from the corrected active-cylinder run of configuration 394 on the 320 main SO-101 scenes. The original search used seed 2311, lazy motion planning, Aware192, controlled beam search of width three and 32 simulated sweeps. Of the 104 failures, 73 returned no plan and 31 failed physical replay. The function `cohort` in [tasks.py](tasks.py) can rederive the list from the active-model comparison CSV.

All new searches retain the same known layouts, sweep height, action limits, controller, contact checks, withdrawal rules and retrieval criteria. Sequences can contain up to three straight sweeps. Every search stops at its first candidate plan. The evaluator freezes those commands, runs a physical MuJoCo replay and rejects any replay failure. For each success the worker reconstructs the saved plan in a fresh active-cylinder environment, replays it again and checks that the archived commands have the same SHA-256 digest. Results are simulator evidence. There is no hardware evaluation.

## Searches

* **prior** regenerates 13 historical plans on the 14-cylinder model. The archive must match the frozen digest and succeed on the corrected model. These serve as controls. Reproducing exact archived commands can require the original compiler, NumPy, MuJoCo and CPU versions.
* **broad** runs 24 fresh seeds for every scene, with up to 64 simulation calls each. The generators use multi-grasp ranking, geometry, diversity, feedback, blocker or cylinder sampling. The traversals are beam search, depth-first search and UCT. Some trials limit nonterminal expansion to four simulated sweeps per node. Others allow the full proposal bank. Misses consume budget. The regular grasp routine is unchanged.
* **extra** runs 64 more seeds on each scene still unresolved after prior and broad. It also includes breadth-first search and mixes the original grasp routine with the first-feasible and maximum-clearance routines.
* **grasps** separately tests both optional grasp routines on every scene. Each new search has its own seed and up to 32 calls. Both routines also check for a direct retrieval. This is a coverage test. It does not isolate the causal effect of grasp choice.

## Reproduction

Follow the [build guide](../../docs/shelf-search.md) first. From the repository root, prepare the job lists and run an individual trial as follows.

```bash
export MUJOCO_GL=disable SO101_SIMD=1 SO101_STRICT=1
export SO101_KERNELS=scan,dense,stroke,ik,sample,rank
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=outputs/recovery
python -m experiments.recovery.tasks "$root"
python -m experiments.recovery.worker "$root/broad" 0
```

Use a separate process for each zero-based index in each phase's `tasks.json`. The optional [Slurm template](array.sh) is specific to Amarel. It expects the frozen worker, source archive, native library, manifest and task directories in the submission directory, with a Python dependency archive in the parent directory. The pilot and testgrasp lists are subsets for smoke tests. Count each matching trial only once.

Once prior and broad are complete, generate the extra list before merging the grasp results. After running extra and grasps, produce the final report.

```bash
python -m experiments.recovery.report "$root" prior broad
python -m experiments.recovery.tasks "$root" "$root/scenes.csv"
# Run the extra and grasps lists here.
python -m experiments.recovery.report "$root" prior broad extra grasps
```

The report checks completeness, identity, replay results and archive digests. Its scene ledger links to one of the shortest verified plans for each recovered layout. The union of all successful trials gives a lower bound on solvability. Failure to find a plan leaves that layout unresolved.
