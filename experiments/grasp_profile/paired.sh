#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -C sapphirerapids
#SBATCH -N1
#SBATCH -c1
#SBATCH -J shelf60
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
export OUT=$PWD
sha256sum --quiet -c manifest
export WORK=$(mktemp -d /tmp/s60-XXXXXXXX)
trap 'rm -rf -- "$WORK"' EXIT
export HOME="$WORK" XDG_CACHE_HOME="$WORK/cache" TMPDIR="$WORK" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE
cd "$WORK"
export ROBOT=$1
stage=$2
export EIGEN_DIR="$OUT/../headers/eigen3" KUKA_STRICT=1 SO101_STRICT=1
export KUKA_SIMD=1 KUKA_RANK_REUSE=1 KUKA_DENSE_REUSE=1 KUKA_KERNELS=scan,stroke,trajectory,sample,rank SO101_KERNELS=scan,dense,stroke,ik,sample,rank
unset SHELF_VAMP_REFERENCE KUKA_SIMD_AUDIT SO101_SIMD_AUDIT SO101_SIMD
tar xf "$OUT/../reference.tar.gz" ./models ./so101sim
tar xf "$OUT/../runtime.tar.gz" deps
mkdir control
tar xf "$OUT/before.tgz" -C control
tar xf "$OUT/after.tgz"
tar xf "$OUT/probes.tgz"
for src in control/shelf_search shelf_search; do cp "$OUT/kuka_wide.json" "$src/data/"; done
if [[ "$ROBOT" == kuka ]]; then
    src=shelf_search/robots/kuka/vamp
else
    src=shelf_search/robots/so101/runtime/so101_vamp
fi
if [[ "$stage" == pilot ]]; then
    for mode in control optimized; do
        root=.
        if [[ $mode == control ]]; then root=control; fi
        bash "$root/$src/build.sh" "$OUT/../headers" "$WORK/deps/mujoco" "$OUT/$ROBOT/$mode.so" \
            "$OUT/timers.cpp" "$OUT/allocations.cpp" \
            -Wl,--wrap=mj_step,--wrap=mj_fwdKinematics,--wrap=mj_collision \
            -Wl,--wrap=_Znwm,--wrap=_Znam,--wrap=_ZnwmSt11align_val_t,--wrap=_ZnamSt11align_val_t
    done
    (cd "$OUT/$ROBOT"; sha256sum control.so optimized.so > libs.sha256)
fi
(cd "$OUT/$ROBOT"; sha256sum --quiet -c libs.sha256)
start=$SECONDS
srun --chdir="$OUT" --ntasks="$SLURM_NTASKS" --cpu-bind=cores --kill-on-bad-exit=0 bash "$OUT/pair.sh" "$stage"
echo $((SECONDS-start)) > "$OUT/$ROBOT/$stage.$SLURM_ARRAY_TASK_ID.ok"
