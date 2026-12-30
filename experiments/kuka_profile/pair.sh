#!/bin/bash
set -euo pipefail
slot=$((1000 + SLURM_ARRAY_TASK_ID * SLURM_NTASKS + SLURM_PROCID))
# Control and optimized run back to back on one physical core in fresh processes.
modes=(control optimized)
if (( (slot/4)%2 )); then modes=(optimized control); fi
for mode in "${modes[@]}"; do
    mkdir -p "$WORK/$slot/$mode/result"
    cd "$WORK/$slot/$mode"
    export PYTHONPATH="$WORK:$WORK/deps"
    if [[ "$mode" == control ]]; then
        export PYTHONPATH="$WORK/control:$PYTHONPATH" IIWA_VAMP_LIB="$OUT/../profile55/profile.so"
        export KUKA_DENSE_REUSE=0 KUKA_KERNELS="scan,stroke,trajectory"
    else
        export IIWA_VAMP_LIB="$OUT/profile.so" KUKA_DENSE_REUSE=1 KUKA_KERNELS="scan,stroke,trajectory,sample,rank"
    fi
    /usr/bin/python3.12 -P -u "$OUT/native.py" "$slot" "$OUT" "$1/$mode"
done
/usr/bin/python3.12 -P - "$OUT/$1" "$slot" <<'PY'
import json,sys
from pathlib import Path
root, slot = Path(sys.argv[1]), sys.argv[2]
a,b = (json.loads((root/mode/"records"/f"{slot}.json").read_text()) for mode in ("control","optimized"))
for key in ("banks","evidence","cpu","node"):
    assert a[key] == b[key], (slot, key)
(root/"ok"/slot).write_text(str(a["cpu"])+"\n")
PY
