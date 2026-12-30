#!/bin/bash
set -euo pipefail
index=$((SLURM_ARRAY_TASK_ID * SLURM_NTASKS + SLURM_PROCID))
modes=(control optimized)
if (( index%2 )); then modes=(optimized control); fi
for mode in "${modes[@]}"; do
    mkdir -p "$WORK/$index/$mode"
    cd "$WORK/$index/$mode"
    export PYTHONPATH="$WORK:$WORK/deps"
    if [[ "$mode" == control ]]; then
        export PYTHONPATH="$WORK/control:$PYTHONPATH" SO101_VAMP_LIB="$OUT/control.so" SO101_KERNELS=""
    else
        export SO101_VAMP_LIB="$OUT/profile.so" SO101_KERNELS="scan,dense,stroke,ik,sample,rank"
    fi
    /usr/bin/python3.12 -P -u "$OUT/measure.py" "$index" "$OUT/$1" "$mode"
done
/usr/bin/python3.12 -P - "$OUT/$1" "$index" <<'PY'
import json,sys
from pathlib import Path
root, index = Path(sys.argv[1]), sys.argv[2]
a,b = (json.loads((root/mode/f"{index}.json").read_text()) for mode in ("control","optimized"))
for key in ("evidence","cpu","node","outcome"):
    assert a[key] == b[key], (index, key, a[key], b[key])
(root/"ok"/index).write_text(str(a["cpu"])+"\n")
PY
