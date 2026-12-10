#!/usr/bin/env bash
# Self-contained B300 benchmark & Nsight Compute runner for Chapter 15 (Part A: Exp 1 + Exp 2).
# Usage from repo root: PYTHON=/path/to/venv/bin/python bash labs/ch15/run_ch15_b300_part_a.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
bash "$ROOT/labs/ch15/run_ch15_exp.sh" 1 --with-ncu
bash "$ROOT/labs/ch15/run_ch15_exp.sh" 2
echo "PART_A_COMPLETE"
