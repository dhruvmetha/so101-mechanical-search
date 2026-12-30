#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
units=(geometry stroke sampling ranking ik simd rrtc)
strict=${SO101_STRICT:-0}
sanitize=${SO101_SANITIZE:-0}
source "$src/../../../build_native.sh"
