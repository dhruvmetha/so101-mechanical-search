#!/bin/bash
set -euo pipefail
index=$((SLURM_ARRAY_TASK_ID * SLURM_NTASKS + SLURM_PROCID))
dest="$OUT/$ROBOT/$1"
if test -s "$dest/ok/$index"; then exit 0; fi
modes=(control optimized)
if (( index%2 )); then modes=(optimized control); fi
for mode in "${modes[@]}"; do
    mkdir -p "$WORK/$index/$mode"
    cd "$WORK/$index/$mode"
    export PYTHONPATH="$WORK:$WORK/deps"
    if [[ "$mode" == control ]]; then export PYTHONPATH="$WORK/control:$PYTHONPATH"; fi
    if [[ "$ROBOT" == kuka ]]; then
        export IIWA_VAMP_LIB="$OUT/$ROBOT/$mode.so"
    else
        export SO101_VAMP_LIB="$OUT/$ROBOT/$mode.so"
    fi
    /usr/bin/python3.12 -P -u "$OUT/measure.py" "$index" "$dest" "$mode" "$ROBOT"
done
/usr/bin/python3.12 -P - "$dest" "$index" <<'PY'
import json,sys
from pathlib import Path
root, index = Path(sys.argv[1]), sys.argv[2]
a,b = (json.loads((root/mode/f"{index}.json").read_text()) for mode in ("control","optimized"))
for key in ("evidence","cpu","node","outcome"):
    assert a[key] == b[key], (index, key, a[key], b[key])
(root/"ok"/index).write_text(str(a["cpu"])+"\n")
PY
