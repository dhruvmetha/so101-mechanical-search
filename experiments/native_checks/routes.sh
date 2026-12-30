#!/bin/bash
# Build both instrumented libraries in a temporary directory.
set -euo pipefail
deps=${1:?dependency checkout}
py=${PYTHON:-python3}
mj=$("$py" -c 'from pathlib import Path;import mujoco;print(Path(mujoco.__file__).parent)')
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD" SO101_STRICT=1 KUKA_STRICT=1 KUKA_SIMD=1 MUJOCO_GL=disable
export SO101_VAMP_LIB="$dir/so.so" IIWA_VAMP_LIB="$dir/kuka.so"
link=(experiments/native_checks/allocations.cpp -Wl,--wrap=_Znwm,--wrap=_Znam,--wrap=_ZnwmSt11align_val_t,--wrap=_ZnamSt11align_val_t)
bash shelf_search/robots/kuka/vamp/build.sh "$deps" "$mj" "$IIWA_VAMP_LIB" "${link[@]}"
bash shelf_search/robots/so101/runtime/so101_vamp/build.sh "$deps" "$mj" "$SO101_VAMP_LIB" "${link[@]}"
"$py" -m experiments.native_checks.routes
