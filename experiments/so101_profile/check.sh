#!/bin/bash
# Run the same differential suite on the allocation-instrumented and sanitizer builds.
set -euo pipefail
deps=${1:?dependency checkout}
py=${PYTHON:-python3}
mj=$("$py" -c 'from pathlib import Path;import mujoco;print(Path(mujoco.__file__).parent)')
dir=$(mktemp -d)
trap 'unset LD_PRELOAD; rm -rf -- "$dir"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=disable PYTHONPATH="$PWD" SO101_STRICT=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SO101_VAMP_LIB="$dir/check.so" SO101_KERNELS="scan,dense,stroke,ik,sample,rank"
build=(bash shelf_search/robots/so101/runtime/so101_vamp/build.sh "$deps" "$mj" "$SO101_VAMP_LIB")
extra=()
case ${2:-strict} in
    strict)
        extra=(-p experiments.native_checks.so101)
        "${build[@]}" experiments/native_checks/allocations.cpp \
            -Wl,--wrap=_Znwm,--wrap=_Znam,--wrap=_ZnwmSt11align_val_t,--wrap=_ZnamSt11align_val_t
        ;;
    sanitize)
        export CXX=${SANITIZER_CXX:-clang++}
        SO101_SANITIZE=1 "${build[@]}"
        export LD_PRELOAD="$("$CXX" -print-file-name=libclang_rt.asan-x86_64.so):$("$CXX" -print-file-name=libstdc++.so)"
        export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1
        export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
        ;;
    *) exit 2 ;;
esac
"$py" -m pytest -q -rs "${extra[@]}" tests/test_so101_*native.py
