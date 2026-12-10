#!/usr/bin/env bash
# Self-contained B300 benchmark & Nsight Compute runner for Chapter 15 (Part B: Exp 4 + ncu + Exp 3 + Exp 5).
# Usage from repo root: PYTHON=/path/to/venv/bin/python bash labs/ch15/run_ch15_b300_part_b.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
bash "$ROOT/labs/ch15/run_ch15_exp.sh" 4 --with-ncu
bash "$ROOT/labs/ch15/run_ch15_exp.sh" 3
bash "$ROOT/labs/ch15/run_ch15_exp.sh" 5
echo "PART_B_COMPLETE"
