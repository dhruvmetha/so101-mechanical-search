#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -C sapphirerapids
#SBATCH -N1
#SBATCH -c1
#SBATCH -J shelf57
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
export OUT=$PWD
sha256sum --quiet -c manifest
export WORK=$(mktemp -d /tmp/so57-XXXXXXXX)
trap 'rm -rf -- "$WORK"' EXIT
export HOME="$WORK" XDG_CACHE_HOME="$WORK/cache" TMPDIR="$WORK" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE
cd "$WORK"
tar xf "$OUT/../reference.tar.gz" ./models ./so101sim
tar xf "$OUT/../runtime.tar.gz" deps
mkdir control
tar xf "$OUT/before.tgz" -C control
tar xf "$OUT/after.tgz"
export EIGEN_DIR="$OUT/../headers/eigen3"
src=shelf_search/robots/so101/runtime/so101_vamp
if [[ "$1" == pilot ]]; then
    bash "control/$src/build.sh" "$OUT/../headers" "$WORK/deps/mujoco" "$OUT/control.so"
    SO101_STRICT=1 bash "$src/build.sh" "$OUT/../headers" "$WORK/deps/mujoco" "$OUT/profile.so" \
        "$OUT/timers.cpp" -Wl,--wrap=mj_step,--wrap=mj_fwdKinematics,--wrap=mj_collision
    (cd "$OUT"; sha256sum control.so profile.so > profile.sha256)
fi
(cd "$OUT"; sha256sum --quiet -c profile.sha256)
start=$SECONDS
srun --chdir="$OUT" --ntasks="$SLURM_NTASKS" --cpu-bind=cores --kill-on-bad-exit=0 bash "$OUT/pair.sh" "$1"
echo $((SECONDS-start)) > "$OUT/$1.$SLURM_ARRAY_TASK_ID.ok"
