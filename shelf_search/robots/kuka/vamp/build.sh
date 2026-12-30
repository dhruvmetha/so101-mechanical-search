#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
units=(scan stroke trajectory sampling ranking simd dense rrtc)
strict=${KUKA_STRICT:-0}
sanitize=${KUKA_SANITIZE:-0}
source "$src/../../build_native.sh"
