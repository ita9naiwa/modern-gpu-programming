#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
bash labs/ch17/run_ch17_exp.sh 4 --with-ncu
bash labs/ch17/run_ch17_exp.sh 5 --with-ncu
echo "CH17_PART_B_ALL_COMPLETE"
