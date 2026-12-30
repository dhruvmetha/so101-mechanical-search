#!/bin/bash
# Common strict, sanitizer, and release flags for robot-specific native kernels.
# Each adapter sets its own translation units and forwards extra link arguments.
set -euo pipefail
deps=${1:?path to dependency checkout directory}
mj=${2:-$(python3 -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))')}
target=${3:-$src/_rrtc.so}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

common=(-std=c++17 -march=x86-64-v3 -fPIC -isystem "$mj/include"
        -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
if [[ ${strict:-0} == 1 ]]; then common+=(-Werror); fi
if [[ ${sanitize:-0} == 1 ]]; then
    common+=(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
else
    common+=(-O3)
fi
# Preserve the reference's multiply/add rounding and separate sin/cos calls.
for unit in "${units[@]}"; do
    case "$unit" in
        rrtc) flags=(-isystem "$deps/vamp/src/impl" -isystem "$deps/nigh/src"
                     -isystem "$deps/pdqsort" -isystem "${EIGEN_DIR:-/usr/include/eigen3}") ;;
        simd|dense) flags=() ;;
        *) flags=(-ffp-contract=off -fno-builtin-sin -fno-builtin-cos -fno-builtin-pow) ;;
    esac
    source_file="$src/$unit.cpp"
    if [[ $unit == simd ]]; then source_file="$(dirname "${BASH_SOURCE[0]}")/simd.cpp"; fi
    "${CXX:-g++}" "${common[@]}" "${flags[@]}" -c "$source_file" -o "$work/$unit.o"
done
"${CXX:-g++}" "${common[@]}" -shared "$work"/*.o "${@:4}" "$mj/libmujoco.so.3.8.1" -o "$target"
