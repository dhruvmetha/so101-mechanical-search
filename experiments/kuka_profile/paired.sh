#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -C sapphirerapids
#SBATCH -N1
#SBATCH -c1
#SBATCH -J kuka56
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
export OUT=$PWD
sha256sum --quiet -c manifest
export WORK=$(mktemp -d /tmp/k56-XXXXXXXX)
trap 'rm -rf -- "$WORK"' EXIT
export HOME="$WORK" XDG_CACHE_HOME="$WORK/cache" TMPDIR="$WORK" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE
export KUKA_SIMD=1 KUKA_RANK_REUSE=1 KUKA_SIMD_AUDIT=0
cd "$WORK"
tar xf "$OUT/../reference.tar.gz"
tar xf "$OUT/../runtime.tar.gz" deps
tar xf "$OUT/../v3/overlay.tar.gz"
tar xf "$OUT/../native54v1/overlay.tar.gz"
cp "$OUT/../rank52/trial.py" "$OUT/../native54v1/paired.py" "$OUT/measure.py" .
mkdir control
cp -r shelf_search control/
tar xf "$OUT/overlay.tar.gz"
if [[ "$1" == pilot ]]; then
    EIGEN_DIR="$OUT/../headers/eigen3" KUKA_STRICT=1 bash shelf_search/robots/kuka/vamp/build.sh \
        "$OUT/../headers" "$WORK/deps/mujoco" "$OUT/profile.so" \
        "$OUT/timers.cpp" -Wl,--wrap=mj_step,--wrap=mj_fwdKinematics,--wrap=mj_collision
    (cd "$OUT"; sha256sum profile.so > profile.sha256)
fi
(cd "$OUT"; sha256sum --quiet -c profile.sha256)
start=$SECONDS
srun --chdir="$OUT" --ntasks="$SLURM_NTASKS" --cpu-bind=cores --kill-on-bad-exit=0 bash "$OUT/pair.sh" "$1"
echo $((SECONDS-start)) > "$OUT/$1.$SLURM_ARRAY_TASK_ID.ok"
