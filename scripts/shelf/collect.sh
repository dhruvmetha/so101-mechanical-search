#!/bin/bash
#SBATCH -p main
#SBATCH -A general
#SBATCH -N1
#SBATCH -n1
#SBATCH -c1
#SBATCH --mem=2G
#SBATCH -t 00:25:00
#SBATCH -o compact-%A_%a.log
set -euo pipefail
umask 077
out=$PWD
sha256sum --quiet -c hashes
work=$(mktemp -d /tmp/shelf-audit-XXXXXXXX)
trap 'rm -rf "$work"' EXIT
cd "$work"
tar xzf "$out/code.tar.gz" shelf_search scripts/shelf/collect.py
tar xzf "$out/../runtime.tar.gz" deps/numpy deps/numpy.libs
export OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONPATH="$work:$work/deps"
/usr/bin/python3.12 -P scripts/shelf/collect.py "$out"
