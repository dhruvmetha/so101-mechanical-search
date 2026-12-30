#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -N1
#SBATCH -n1
#SBATCH -c1
#SBATCH --mem=3G
#SBATCH -J k54
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
out=$PWD
start=$SECONDS
sha256sum --quiet -c manifest
work=$(mktemp -d /tmp/k54-XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export HOME="$work" XDG_CACHE_HOME="$work/cache" TMPDIR="$work" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE KUKA_SIMD KUKA_SIMD_AUDIT
cd "$work"
mkdir result
tar xf "$out/../reference.tar.gz"
tar xf "$out/../runtime.tar.gz" deps
tar xf "$out/../v3/overlay.tar.gz"
cp "$out/../rank52/reuse.py" shelf_search/robots/kuka/reuse.py
cp "$out/../rank52/trial.py" .
mkdir -p base
cp -r shelf_search base/
tar xf "$out/overlay.tar.gz"
export KUKA_SIMD=1 KUKA_RANK_REUSE=1 KUKA_SIMD_AUDIT=0
if [[ "$1" == pilot ]]; then
    EIGEN_DIR="$out/../headers/eigen3" bash shelf_search/robots/kuka/vamp/build.sh "$out/../headers" "$work/deps/mujoco" "$out/native.so"
    (cd "$out"; sha256sum native.so > native.sha256)
fi
(cd "$out"; sha256sum --quiet -c native.sha256)
slot=$((1000 + SLURM_ARRAY_TASK_ID))
if (( (slot/4)%2 )); then modes="base native"; else modes="native base"; fi
export PYTHONPATH="$work:$work/deps"
py=(/usr/bin/python3.12 -P -u "$out/paired.py" "$slot")
start=$SECONDS
for mode in $modes; do
    if [[ "$mode" == base ]]; then
        PYTHONPATH="$work/base:$PYTHONPATH" IIWA_VAMP_LIB="$out/../v3/k51.so" KUKA_KERNELS="" "${py[@]}" base
    else
        IIWA_VAMP_LIB="$out/native.so" KUKA_KERNELS="scan,stroke,trajectory" "${py[@]}" native
    fi
done
if ! "${py[@]}" check "$out"; then
    cp -r result "$out/failures/$slot"
    exit 1
fi
echo $((SECONDS-start)) > "$out/ok/$slot"
