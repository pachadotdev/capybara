#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/r.csv" "$tmp/python.csv" "$tmp/weights.csv"; rmdir -- "$tmp"' EXIT

Rscript "$here/tests/parity.R" "$here/datasets/rose2004.csv" "$tmp/r.csv" "$tmp/weights.csv"
python "$here/tests/parity.py" "$here/datasets/rose2004.csv" "$tmp/python.csv" "$tmp/r.csv" "$tmp/weights.csv"
