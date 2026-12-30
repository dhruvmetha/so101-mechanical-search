#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -N1
#SBATCH -n1
#SBATCH -c1
#SBATCH --mem=3G
#SBATCH -J k55
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
out=$PWD
start=$SECONDS
sha256sum --quiet -c manifest
work=$(mktemp -d /tmp/k55-XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export HOME="$work" XDG_CACHE_HOME="$work/cache" TMPDIR="$work" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE KUKA_SIMD KUKA_SIMD_AUDIT
cd "$work"
mkdir result
tar xf "$out/../reference.tar.gz"
tar xf "$out/../runtime.tar.gz" deps
tar xf "$out/../v3/overlay.tar.gz"
prev="$out/../native54v1"
tar xf "$prev/overlay.tar.gz"
cp "$out/../rank52/trial.py" "$prev/paired.py" "$out/measure.py" .
if [[ "$1" == pilot ]]; then
    # Inject wrappers into the final link in this private temporary build only.
    cd shelf_search/robots/kuka/vamp
    cp "$out/timers.cpp" .
    sed -i '/^g++ .* -shared /a\ "$src/timers.cpp" -Wl,--wrap=mj_step,--wrap=mj_fwdKinematics,--wrap=mj_collision \\' build.sh
    EIGEN_DIR="$out/../headers/eigen3" bash build.sh "$out/../headers" "$work/deps/mujoco" "$out/profile.so"
    (cd "$out"; sha256sum profile.so > profile.sha256)
    cd "$work"
fi
(cd "$out"; sha256sum --quiet -c profile.sha256)
export KUKA_SIMD=1 IIWA_VAMP_LIB="$out/profile.so" PYTHONPATH="$work:$work/deps"
export KUKA_RANK_REUSE=1 KUKA_KERNELS=scan,stroke,trajectory KUKA_SIMD_AUDIT=0
start=$SECONDS
for b in 0 1 2 3; do
    slot=$((1000+4*SLURM_ARRAY_TASK_ID+b))
    /usr/bin/python3.12 -P -u "$out/native.py" "$slot" "$out"
done
echo $((SECONDS-start)) > "$out/ok/$SLURM_ARRAY_TASK_ID"
