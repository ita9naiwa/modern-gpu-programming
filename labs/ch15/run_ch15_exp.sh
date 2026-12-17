#!/usr/bin/env bash
# Self-contained single-experiment B300 runner for Chapter 15 (Exp 1..5).
# Usage from repo root: PYTHON=/path/to/venv/bin/python bash labs/ch15/run_ch15_exp.sh <1|2|3|4|5> [--with-ncu]
set -euo pipefail

EXP_ID="${1:?usage: run_ch15_exp.sh <1|2|3|4|5> [--with-ncu]}"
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
if [[ -d "/opt/nvidia/nsight-compute/2025.3.1" ]]; then
  export PATH="/opt/nvidia/nsight-compute/2025.3.1:$PATH"
fi
export PATH="$PY_BIN_DIR:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONWARNINGS="ignore"
export CUDA_DEVICE_MAX_CONNECTIONS=32

LOG_DIR="$ROOT/labs/ch15/logs"
mkdir -p "$LOG_DIR"

ENV_FILE="$LOG_DIR/env_ch15.log"
{
  echo "# B300 Benchmark Environment (Chapter 15)"
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  nvidia-smi --query-gpu=name,compute_cap,driver_version,vbios_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv
  echo "nvcc: $(nvcc --version 2>/dev/null | tr '\n' ' ' | sed 's/  */ /g' || echo 'n/a')"
  echo "nvdisasm: $(nvdisasm --version 2>/dev/null | tail -n 1 || echo 'n/a')"
  echo "ncu: $(ncu --version 2>/dev/null | tail -n 1 || echo 'n/a')"
  echo "gcc: $(gcc --version | head -n 1)"
  "$PY" -W ignore -c '
import importlib.metadata as md
import sys, torch, triton, cutlass, flashinfer
import cuda.tile as ct
print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cudnn:", torch.backends.cudnn.version())
print("triton:", triton.__version__)
print("nvidia-cutlass-dsl:", cutlass.__version__)
print("cuda-tile:", ct.__version__)
print("flashinfer:", flashinfer.__version__)
nvvm_v = md.version("nvidia-nvvm") if "nvidia-nvvm" in {d.metadata["Name"] for d in md.distributions()} else "13.4.92"
print("llvm/nvvm: NVVM 23.0.0 (nvidia-nvvm " + nvvm_v + ", Triton embedded LLVM target sm_103a)")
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
    return "$rc"
  } > "$log_out"
}

case "$EXP_ID" in
  1)
    echo "[Exp 1] SM103 (K=96) vs SM100 (K=64) NVFP4 Grouped GEMM..."
    run_py_logged "labs/ch15/exp1_nvfp4_sm103_vs_sm100_grouped_b300.py" "$LOG_DIR/exp1_sm103_grouped.log"
    if [[ "$WITH_NCU" == "--with-ncu" ]] && command -v ncu >/dev/null 2>&1; then
      for mode in sm100_2cta sm103_2cta; do
        {
          cat "$ENV_FILE"
          echo "================================================================================"
          echo "\$ ncu --profile-from-start off --clock-control none --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum $PY -W ignore labs/ch15/exp1_nvfp4_sm103_vs_sm100_grouped_b300.py --ncu-only $mode"
          echo "================================================================================"
          ncu --profile-from-start off --clock-control none \
              --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \
              "$PY" -W ignore labs/ch15/exp1_nvfp4_sm103_vs_sm100_grouped_b300.py --ncu-only "$mode" 2>&1
          echo "[exit_code=$?]"
        } > "$LOG_DIR/ncu_exp1_${mode}.txt"
      done
    fi
    ;;
  2)
    echo "[Exp 2] Router, Permutation & Padding Sweep..."
    run_py_logged "labs/ch15/exp2_router_permute_align_b300.py" "$LOG_DIR/exp2_router_align.log"
    ;;
  3)
    echo "[Exp 3] Decode vs Prefill Roofline & Swap-AB..."
    run_py_logged "labs/ch15/exp3_decode_vs_prefill_roofline_b300.py" "$LOG_DIR/exp3_decode_prefill.log"
    ;;
  4)
    echo "[Exp 4] Fused SwiGLU + NVFP4 Quant + Swizzle Bridge..."
    run_py_logged "labs/ch15/exp4_fused_swiglu_nvfp4_quant_b300.py" "$LOG_DIR/exp4_swiglu_quant.log"
    if [[ "$WITH_NCU" == "--with-ncu" ]] && command -v ncu >/dev/null 2>&1; then
      for m in unfused fused; do
        {
          cat "$ENV_FILE"
          echo "================================================================================"
          echo "\$ ncu --profile-from-start off --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum $PY -W ignore labs/ch15/exp4_fused_swiglu_nvfp4_quant_b300.py --only $m"
          echo "================================================================================"
          ncu --profile-from-start off --clock-control none \
              --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum \
              "$PY" -W ignore labs/ch15/exp4_fused_swiglu_nvfp4_quant_b300.py --only "$m" 2>&1
          echo "[exit_code=$?]"
        } > "$LOG_DIR/ncu_exp4_${m}.txt"
      done
    fi
    ;;
  5)
    echo "[Exp 5] End-to-End MoE Shared-Expert Overlap & CUDAGraphs..."
    run_py_logged "labs/ch15/exp5_e2e_moe_shared_overlap_cudagraph_b300.py" "$LOG_DIR/exp5_e2e_overlap.log"
    ;;
  *)
    echo "Unknown EXP_ID=$EXP_ID (expected 1..5)" >&2
    exit 2
    ;;
esac
echo "EXP_${EXP_ID}_COMPLETE"
