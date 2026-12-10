#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
bash labs/ch17/run_ch17_exp.sh 1 --with-ncu
bash labs/ch17/run_ch17_exp.sh 2 --with-ncu
bash labs/ch17/run_ch17_exp.sh 3
echo "CH17_PART_A_ALL_COMPLETE"
