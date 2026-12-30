#!/bin/bash
# Build both CPU planners for the current Python and MuJoCo installation.
set -euo pipefail
headers=${1:?pass a directory for the pinned VAMP, Nigh and pdqsort checkouts}
python=${PYTHON:-python3}
robot_dir=$("$python" -c 'from pathlib import Path; import shelf_search; print(Path(shelf_search.__file__).parent/"robots")')
mj=$("$python" -c 'import mujoco,os; assert mujoco.mj_versionString()=="3.8.1"; print(os.path.dirname(mujoco.__file__))')
so="$robot_dir/so101/runtime/so101_vamp"
bash "$so/fetch.sh" "$headers"
for src in "$so" "$robot_dir/kuka/vamp"; do
    tmp=$(mktemp "$src/.native-XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    bash "$src/build.sh" "$headers" "$mj" "$tmp"
    mv "$tmp" "$src/_rrtc.so"
done
"$python" - <<'PY'
from shelf_search.robots.kuka import vamp
from shelf_search.robots.so101.runtime import so101_vamp
for module in (so101_vamp, vamp):
    module._load()
    print("Loaded", module.__name__)
PY
