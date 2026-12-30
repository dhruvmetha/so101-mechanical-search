#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -C sapphirerapids
#SBATCH -N1
#SBATCH -c1
#SBATCH -J shelf59
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
export OUT=$PWD
sha256sum --quiet -c manifest
export WORK=$(mktemp -d /tmp/s59-XXXXXXXX)
trap 'rm -rf -- "$WORK"' EXIT
export HOME="$WORK" XDG_CACHE_HOME="$WORK/cache" TMPDIR="$WORK" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE
cd "$WORK"
export ROBOT=$1
stage=$2
export EIGEN_DIR="$OUT/../headers/eigen3" KUKA_STRICT=1 SO101_STRICT=1
export KUKA_SIMD=1 KUKA_RANK_REUSE=1 KUKA_DENSE_REUSE=1 KUKA_KERNELS=scan,stroke,trajectory,sample,rank SO101_KERNELS=scan,dense,stroke,ik,sample,rank
unset SHELF_VAMP_REFERENCE KUKA_SIMD_AUDIT
tar xf "$OUT/../reference.tar.gz" ./models ./so101sim
tar xf "$OUT/../runtime.tar.gz" deps
mkdir control
tar xf "$OUT/before.tgz" -C control
tar xf "$OUT/after.tgz"
for src in control/shelf_search shelf_search; do cp "$OUT/kuka_wide.json" "$src/data/"; done
tar xf "$OUT/probes.tgz"
export LIB="$OUT/$ROBOT.so"
start=$SECONDS
srun --chdir="$OUT" --ntasks="$SLURM_NTASKS" --cpu-bind=cores --kill-on-bad-exit=0 bash "$OUT/pair.sh" "$stage"
echo $((SECONDS-start)) > "$OUT/$ROBOT/$stage.$SLURM_ARRAY_TASK_ID.ok"
