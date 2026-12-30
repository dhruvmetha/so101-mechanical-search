#!/bin/bash
#SBATCH -p main
#SBATCH -A general
#SBATCH -N1
#SBATCH -n1
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
out=$PWD
sha256sum --quiet -c hashes
work=$(mktemp -d /tmp/shelf-XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export PYTHONFAULTHANDLER=1
export HOME="$work" XDG_CACHE_HOME="$work/cache" TMPDIR="$work" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE
cd "$work"
tar xzf "$out/code.tar.gz"
cp "$out/../runtime.tar.gz" .
sha256sum --quiet -c "$out/deps.sha256"
tar xf runtime.tar.gz deps
export PYTHONPATH="$work:$work/deps"
/usr/bin/python3.12 -P -u scripts/shelf/batch.py "$out"
