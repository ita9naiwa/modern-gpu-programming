#!/usr/bin/env bash
# Self-contained single-experiment B300 runner for Chapter 17 (Exp 1..5).
# Usage from repo root: PYTHON=/path/to/venv/bin/python bash labs/ch17/run_ch17_exp.sh <1|2|3|4|5> [--with-ncu]
set -euo pipefail

EXP_ID="${1:?usage: run_ch17_exp.sh <1|2|3|4|5> [--with-ncu]}"
WITH_NCU="${2:-}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

DEFAULT_VENV="$HOME/.local/envs/carbon-b300"
if [[ -z "${PYTHON:-}" && -x "$DEFAULT_VENV/bin/python" ]]; then
  PY="$DEFAULT_VENV/bin/python"
else
  PY="${PYTHON:-python3}"
fi
PY_BIN_DIR="$(cd "$(dirname "$PY")" && pwd)"
PY_PREFIX="$(cd "$PY_BIN_DIR/.." && pwd)"
CU13_DIR="$(ls -d "$PY_PREFIX"/lib/python*/site-packages/nvidia/cu13 2>/dev/null | head -n 1 || true)"
if [[ -n "$CU13_DIR" && -d "$CU13_DIR/bin" ]]; then
  export PATH="$CU13_DIR/bin:$PATH"
  export LD_LIBRARY_PATH="$CU13_DIR/lib:${LD_LIBRARY_PATH:-}"
fi
LLVM23_DIR="${LLVM23_PREFIX:-$HOME/.local/envs/llvm23}"
if [[ -d "$LLVM23_DIR/bin" ]]; then
  export PATH="$LLVM23_DIR/bin:$PATH"
fi
if [[ -d "/opt/nvidia/nsight-compute/2025.3.1" ]]; then
  export PATH="/opt/nvidia/nsight-compute/2025.3.1:$PATH"
fi
export PATH="$PY_BIN_DIR:$PATH:/usr/local/cuda/bin"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONWARNINGS="ignore"
export CUDA_DEVICE_MAX_CONNECTIONS=32

LOG_DIR="$ROOT/labs/ch17/logs"
mkdir -p "$LOG_DIR"

ENV_FILE="$LOG_DIR/env_ch17.log"
{
  echo "# B300 Benchmark Environment (Chapter 17)"
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  nvidia-smi --query-gpu=name,compute_cap,driver_version,vbios_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv 2>/dev/null || echo "nvidia-smi: n/a"
  echo "nvcc: $(nvcc --version 2>/dev/null | tr '\n' ' ' | sed 's/  */ /g' || echo 'n/a')"
  echo "ptxas: $(ptxas --version 2>/dev/null | tail -n 1 || echo 'n/a')"
  echo "nvdisasm: $(nvdisasm --version 2>/dev/null | tail -n 1 || echo 'n/a')"
  echo "cuobjdump: $(cuobjdump --version 2>/dev/null | tail -n 1 || echo 'n/a')"
  echo "mlir-opt: $(mlir-opt --version 2>/dev/null | grep -i 'LLVM version' | xargs || echo 'n/a')"
  echo "llc: $(llc --version 2>/dev/null | grep -i 'LLVM version' | xargs || echo 'n/a')"
  echo "ncu: $(ncu --version 2>/dev/null | tail -n 1 || echo 'n/a')"
  echo "gcc: $(gcc --version | head -n 1)"
  "$PY" -W ignore -c '
import importlib.metadata as md
import sys, torch, triton, cutlass
import cuda.tile as ct
import cuda.core as cc
print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cudnn:", torch.backends.cudnn.version())
print("triton:", triton.__version__)
print("nvidia-cutlass-dsl:", cutlass.__version__)
print("cuda-tile:", ct.__version__, "tileiras:", md.version("nvidia-cuda-tileiras"))
print("cuda-core:", cc.__version__, "cuda-bindings:", md.version("cuda-bindings"))
print("nvidia-nvvm:", md.version("nvidia-nvvm"))
'
} > "$ENV_FILE"

run_py_logged() {
  local script="$1"
  local log_out="$2"
  {
    cat "$ENV_FILE"
    echo "================================================================================"
    echo "\$ $PY -W ignore $script"
    echo "================================================================================"
    set +e
    "$PY" -W ignore "$script" 2>&1
    rc=$?
    set -e
    echo "[exit_code=$rc]"
    exit "$rc"
  } > "$log_out"
}

run_ncu() {
  local metrics="$1"
  local script="$2"
  local mode="$3"
  local out="$4"
  if [[ "$WITH_NCU" == "--with-ncu" ]] && command -v ncu >/dev/null 2>&1; then
    {
      cat "$ENV_FILE"
      echo "================================================================================"
      echo "\$ ncu --nvtx --nvtx-include ncu_target/ --clock-control none --metrics $metrics $PY -W ignore $script --ncu-only $mode"
      echo "================================================================================"
      ncu --nvtx --nvtx-include "ncu_target/" --clock-control none \
          --metrics "$metrics" \
          "$PY" -W ignore "$script" --ncu-only "$mode" 2>&1
      echo "[exit_code=$?]"
    } > "$out"
  fi
}

case "$EXP_ID" in
  1)
    echo "[Exp 1] Three-Stack IR/SASS Census (Triton, CuTe DSL, cuTile)..."
    run_py_logged "labs/ch17/exp1_three_stacks_ir_census_b300.py" "$LOG_DIR/exp1_three_stacks.log"
    for m in triton_rmsnorm cutile_rmsnorm_def cutile_rmsnorm_occ4; do
      run_ncu "sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,gpu__time_duration.sum" \
        "labs/ch17/exp1_three_stacks_ir_census_b300.py" "$m" "$LOG_DIR/ncu_exp1_${m}.txt"
    done
    ;;
  2)
    echo "[Exp 2] 4 Cost Tiers of ttg.convert_layout & Surgical TTGIR Override..."
    run_py_logged "labs/ch17/exp2_convert_layout_tiers_ir_override_b300.py" "$LOG_DIR/exp2_convert_layout_tiers.log"
    for m in tier2 tier3 softmax_unfused softmax_fused; do
      run_ncu "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,gpu__time_duration.sum" \
        "labs/ch17/exp2_convert_layout_tiers_ir_override_b300.py" "$m" "$LOG_DIR/ncu_exp2_${m}.txt"
    done
    ;;
  3)
    echo "[Exp 3] Standalone CLI Pipeline (mlir-opt -> mlir-translate -> opt -> llc -> ptxas -> B300)..."
    run_py_logged "labs/ch17/exp3_mlir_opt_llc_cli_pipeline_b300.py" "$LOG_DIR/exp3_cli_pipeline.log"
    ;;
  4)
    echo "[Exp 4] LLVM NVPTX addrspacecast Hazard & Alignment Vectorization..."
    run_py_logged "labs/ch17/exp4_llvm_addrspace_align_vectorize_b300.py" "$LOG_DIR/exp4_llvm_nvptx.log"
    for m in generic disjoint align16 align4; do
      run_ncu "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,smsp__sass_inst_executed_op_global_ld.sum,smsp__sass_inst_executed_op_generic_st.sum,gpu__time_duration.sum" \
        "labs/ch17/exp4_llvm_addrspace_align_vectorize_b300.py" "$m" "$LOG_DIR/ncu_exp4_${m}.txt"
    done
    ;;
  5)
    echo "[Exp 5] ptxas Register-Pressure Sweep (.maxnreg vs -maxrregcount), Spills & SASS Scoreboards..."
    run_py_logged "labs/ch17/exp5_ptxas_maxnreg_spills_scoreboards_b300.py" "$LOG_DIR/exp5_spills_scoreboards.log"
    for m in rmsnorm8k_mr80 rmsnorm8k_mr24 gemm_mr255 gemm_mr64; do
      run_ncu "sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,gpu__time_duration.sum" \
        "labs/ch17/exp5_ptxas_maxnreg_spills_scoreboards_b300.py" "$m" "$LOG_DIR/ncu_exp5_${m}.txt"
    done
    ;;
  *)
    echo "Unknown EXP_ID=$EXP_ID (expected 1..5)" >&2
    exit 2
    ;;
esac
echo "EXP_${EXP_ID}_COMPLETE"
