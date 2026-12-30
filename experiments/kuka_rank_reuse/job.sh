#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -N1
#SBATCH -n1
#SBATCH -c1
#SBATCH --mem=3G
#SBATCH -J k52
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
out=$PWD
start=$SECONDS
sha256sum --quiet -c manifest
work=$(mktemp -d /tmp/k52-XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export HOME="$work" XDG_CACHE_HOME="$work/cache" TMPDIR="$work" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE KUKA_SIMD KUKA_SIMD_AUDIT
cd "$work"
mkdir result
tar xf "$out/../reference.tar.gz"
tar xf "$out/../runtime.tar.gz" deps
tar xf "$out/../v3/overlay.tar.gz"
cp "$out/reuse.py" shelf_search/robots/kuka/reuse.py
cp "$out/../v3/k51.so" .
export KUKA_SIMD=1 IIWA_VAMP_LIB="$work/k51.so" PYTHONPATH="$work:$work/deps"
slot=$((1000+SLURM_ARRAY_TASK_ID))
if (( (slot/4) % 2 )); then modes="strict near audit"; else modes="near strict audit"; fi
for mode in $modes; do
    export KUKA_RANK_REUSE=1 KUKA_SIMD_AUDIT=0
    if [[ $mode == strict ]]; then export KUKA_RANK_REUSE=0; fi
    if [[ $mode == audit ]]; then export KUKA_SIMD_AUDIT=1; fi
    /usr/bin/python3.12 -P -u "$out/trial.py" "$slot" 394 "$mode" result
    cp "result/$slot-394-$mode.json" "$out/progress/"
done
dir="$out/records/.$slot-$SLURM_JOB_ID"
cp -r result "$dir"
mv -T "$dir" "$out/records/$slot"
cd "$out"
/usr/bin/python3.12 -P check.py "$slot"
echo $((SECONDS-start)) > "ok/$slot"
