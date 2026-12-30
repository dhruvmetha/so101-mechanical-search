#!/bin/bash
#SBATCH -A general
#SBATCH -p main
#SBATCH -N1
#SBATCH -n1
#SBATCH -c1
#SBATCH --mem=3G
#SBATCH -J k51
#SBATCH -o %A_%a.log
set -euo pipefail
umask 077
ulimit -c 0
out=$PWD
start=$SECONDS
sha256sum --quiet -c manifest
work=$(mktemp -d /tmp/k51-XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export HOME="$work" XDG_CACHE_HOME="$work/cache" TMPDIR="$work" PYTHONNOUSERSITE=1 MUJOCO_GL=disable MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
unset SO101_VAMP_LIB IIWA_VAMP_LIB PYTHONPATH PYTHONOPTIMIZE KUKA_SIMD KUKA_SIMD_AUDIT
cd "$work"
mkdir ref fast result
cp "$out"/{trial.py,compare.py,expected.json} .
tar xf "$out/../reference.tar.gz" -C ref
cp -r ref/. fast/
tar xzf "$out/overlay.tar.gz" -C fast
tar xf "$out/../runtime.tar.gz" deps
py=(/usr/bin/python3.12 -P -u)
if [[ "$1" == smoke ]]; then
  EIGEN_DIR="$out/../headers/eigen3" bash fast/shelf_search/robots/kuka/vamp/build.sh "$out/../headers" "$work/deps/mujoco" "$work/k51.so"
  cp k51.so "$out/k51.so"
  (cd "$out"; sha256sum k51.so > kernel.sha256)
else
  (cd "$out"; sha256sum --quiet -c kernel.sha256)
  cp "$out/k51.so" .
fi
slot=$((1000+SLURM_ARRAY_TASK_ID))
echo "ready slot=$slot time=$SECONDS"
for idx in 414 394; do
    if (( (slot/4 + idx/4) % 2 )); then modes="ref fast audit"; else modes="fast ref audit"; fi
    for mode in $modes; do
        if [[ $mode == ref ]]; then
            PYTHONPATH="$work/ref:$work/deps" "${py[@]}" trial.py "$slot" "$idx" "$mode" result
        else
            audit=0
            if [[ $mode == audit ]];then audit=1;fi
            PYTHONPATH="$work/fast:$work/deps" IIWA_VAMP_LIB="$work/k51.so" KUKA_SIMD=1 KUKA_SIMD_AUDIT=$audit "${py[@]}" trial.py "$slot" "$idx" "$mode" result
        fi
        cp "result/$slot-$idx-$mode.json" "$out/progress/"
    done
done
dir="$out/records/.$slot-$SLURM_JOB_ID"
cp -r result "$dir"
mv -T "$dir" "$out/records/$slot"
"${py[@]}" compare.py "$slot" result
echo $((SECONDS-start)) > "$out/ok/$slot"
