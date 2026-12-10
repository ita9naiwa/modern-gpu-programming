#!/usr/bin/env bash
# Self-contained B300 benchmark & Nsight Compute runner for Chapter 16 (Part A: Exp 1 + Exp 2 + Exp 3).
# Usage from repo root: PYTHON=/path/to/venv/bin/python bash labs/ch16/run_ch16_b300_part_a.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
bash "$ROOT/labs/ch16/run_ch16_exp.sh" 1
bash "$ROOT/labs/ch16/run_ch16_exp.sh" 2 --with-ncu
bash "$ROOT/labs/ch16/run_ch16_exp.sh" 3 --with-ncu
echo "CH16_PART_A_COMPLETE"
