#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -C sapphirerapids
#SBATCH -N1
#SBATCH -c1
#SBATCH -o %A_%a.log
#SBATCH -J shelf62
set -euo pipefail
umask 077
ulimit -c 0
export OUT=$PWD
sha256sum --quiet -c manifest
export WORK=$(mktemp -d /tmp/s62-XXXXXXXX)
trap 'rm -rf -- "$WORK"' EXIT
export HOME="$WORK" XDG_CACHE_HOME="$WORK/cache" TMPDIR="$WORK" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SHELF_VAMP_REFERENCE SO101_SIMD_AUDIT PYTHONOPTIMIZE
export SO101_STRICT=1 SO101_KERNELS=scan,dense,stroke,ik,sample,rank SO101_SIMD=1 SO101_VAMP_LIB="$OUT/so101.so"
cd "$WORK"
tar xf "$OUT/../runtime.tar.gz" deps
tar xf "$OUT/source.tgz"
export PYTHONPATH="$WORK:$WORK/deps"
export FOLDER="$OUT/$1"
srun --chdir="$OUT" --cpu-bind=cores --kill-on-bad-exit=0 bash -c '
index=$((SLURM_ARRAY_TASK_ID * SLURM_NTASKS + SLURM_PROCID))
exec /usr/bin/python3.12 -P -u "$OUT/worker.py" "$FOLDER" "$index"'
