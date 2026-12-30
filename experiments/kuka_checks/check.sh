#!/bin/bash
# Run from the repo root. Use the same toolchain as vamp/build.sh.
set -euo pipefail
deps=${1:?path to dependency checkout directory}
py=${PYTHON:-python3}
mj=$("$py" -c 'from pathlib import Path;import mujoco;print(Path(mujoco.__file__).parent)')
dir=$(mktemp -d)
trap 'unset LD_PRELOAD; rm -rf -- "$dir"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MUJOCO_GL=disable PYTHONPATH="$PWD" KUKA_STRICT=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export IIWA_VAMP_LIB="$dir/check.so"
unset KUKA_KERNELS KUKA_SIMD KUKA_SIMD_AUDIT KUKA_RANK_REUSE KUKA_DENSE_REUSE
build=(bash shelf_search/robots/kuka/vamp/build.sh "$deps" "$mj" "$IIWA_VAMP_LIB")
case ${2:-strict} in
    strict)
        "${build[@]}" experiments/native_checks/allocations.cpp \
            -Wl,--wrap=_Znwm,--wrap=_Znam,--wrap=_ZnwmSt11align_val_t,--wrap=_ZnamSt11align_val_t
        KUKA_SIMD=1 KUKA_DENSE_REUSE=1 KUKA_KERNELS=scan,stroke,trajectory,sample,rank \
            "$py" experiments/kuka_checks/allocations.py
        ;;
    sanitize)
        # Clang accepts the inline ASan attributes in MuJoCo 3.8.1's mjsan.h.
        export CXX=${SANITIZER_CXX:-clang++}
        KUKA_SANITIZE=1 "${build[@]}"
        export LD_PRELOAD="$("${CXX:-g++}" -print-file-name=libclang_rt.asan-x86_64.so):$("${CXX:-g++}" -print-file-name=libstdc++.so)"
        # The interpreter and loaded Python extensions retain objects at exit.
        export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1
        export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
        ;;
    *) exit 2 ;;
esac
"$py" -m pytest -q -rs tests/test_kuka*.py
unset LD_PRELOAD
