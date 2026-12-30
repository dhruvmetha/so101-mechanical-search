#!/bin/bash
set -euo pipefail
index=$((SLURM_ARRAY_TASK_ID * SLURM_NTASKS + SLURM_PROCID))
dest="$OUT/$ROBOT/$1"
if test -s "$dest/ok/$index"; then exit 0; fi
modes=(control optimized)
if (( index%2 )); then modes=(optimized control); fi
if [[ $1 == pilot ]]; then modes+=(audit); fi
for mode in "${modes[@]}"; do
    mkdir -p "$WORK/$index/$mode"
    cd "$WORK/$index/$mode"
    export PYTHONPATH="$WORK:$WORK/deps"
    if [[ "$mode" == control ]]; then export PYTHONPATH="$WORK/control:$PYTHONPATH"; fi
    LIB="$OUT/so101.so"
    export SO101_SIMD=1
    if [[ $mode == audit ]]; then
        export SO101_SIMD=1 SO101_SIMD_AUDIT=1 KUKA_SIMD_AUDIT=1
    fi
    export SO101_VAMP_LIB="$LIB"
    /usr/bin/python3.12 -P -u "$OUT/worker.py" "$index" "$dest" "$mode" "$ROBOT"
done
cd "$OUT"
PYTHONPATH="$WORK:$WORK/deps" /usr/bin/python3.12 -P "$OUT/verify.py" "$dest" "$index"
