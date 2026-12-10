#!/usr/bin/env bash
# Self-contained B300 benchmark & Nsight Compute runner for Chapter 16 (Part B: Exp 4 + Exp 5).
# Usage from repo root: PYTHON=/path/to/venv/bin/python bash labs/ch16/run_ch16_b300_part_b.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
bash "$ROOT/labs/ch16/run_ch16_exp.sh" 4
bash "$ROOT/labs/ch16/run_ch16_exp.sh" 5 --with-ncu
echo "CH16_PART_B_COMPLETE"
