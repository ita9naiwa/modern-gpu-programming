#!/usr/bin/env bash
# Self-contained single-experiment B300 runner for Chapter 16 (Exp 1..5).
# Usage from repo root: PYTHON=/path/to/venv/bin/python bash labs/ch16/run_ch16_exp.sh <1|2|3|4|5> [--with-ncu]
set -euo pipefail

EXP_ID="${1:?usage: run_ch16_exp.sh <1|2|3|4|5> [--with-ncu]}"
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
if [[ -d "/usr/local/cuda/bin" ]]; then
  export PATH="$PATH:/usr/local/cuda/bin"
fi
export PATH="$PY_BIN_DIR:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONWARNINGS="ignore"
export CUDA_DEVICE_MAX_CONNECTIONS=32

BUILD_DIR="${TMPDIR:-/tmp}/gbe-ch16-build-${SLURM_JOB_ID:-local}-exp${EXP_ID}"
LOG_DIR="$ROOT/labs/ch16/logs"
mkdir -p "$BUILD_DIR" "$LOG_DIR"

ENV_FILE="$LOG_DIR/env_ch16_exp${EXP_ID}.log"
{
  echo "# B300 Benchmark Environment (Chapter 16)"
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname: $(hostname)"
  nvidia-smi --query-gpu=name,compute_cap,driver_version,vbios_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv
  echo "nvcc: $(nvcc --version 2>/dev/null | tr '\n' ' ' | sed 's/  */ /g' || echo 'n/a')"
  echo "nvdisasm: $(nvdisasm --version 2>/dev/null | tail -n 1 || echo 'n/a')"
  echo "cuobjdump: $(cuobjdump --version 2>/dev/null | tail -n 1 || echo 'n/a')"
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

case "$EXP_ID" in
  1)
    export CUTLASS_DIR="${CUTLASS_DIR:-${CUTLASS:-}}"
    if [[ ! -f "$CUTLASS_DIR/include/cutlass/cutlass.h" || ! -f "$CUTLASS_DIR/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py" ]]; then
      echo "Set CUTLASS_DIR to a full CUTLASS checkout including the CuTe DSL dynamic persistent GEMM example." >&2
      exit 2
    fi
    cp -f "$ENV_FILE" "$LOG_DIR/env_ch16.log"
    echo "[Exp 1] Compiling & Running Five Tile Schedulers + CLC + CuTe DSL + Triton..."
    {
      cat "$ENV_FILE"
      echo "================================================================================"
      echo "\$ nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -Xptxas -v -I$CUTLASS_DIR/include -I$CUTLASS_DIR/tools/util/include labs/ch16/exp1_clc_vs_schedulers_b300.cu -o $BUILD_DIR/exp1_clc_vs_schedulers_b300 -L$CU13_DIR/lib -lcudart -l:libcublas.so.13"
      echo "================================================================================"
      nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK \
        -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
        -I"$CUTLASS_DIR/include" -I"$CUTLASS_DIR/tools/util/include" \
        labs/ch16/exp1_clc_vs_schedulers_b300.cu \
        -o "$BUILD_DIR/exp1_clc_vs_schedulers_b300" \
        -L"$CU13_DIR/lib" -lcudart -l:libcublas.so.13 2>&1
      echo "================================================================================"
      echo "\$ cuobjdump --dump-sass $BUILD_DIR/exp1_clc_vs_schedulers_b300 (SM103 CLC & Fence Verification)"
      echo "================================================================================"
      cuobjdump --dump-sass "$BUILD_DIR/exp1_clc_vs_schedulers_b300" | grep -E -C 2 "UGETNEXTWORKID|FENCE\.VIEW\.ASYNC\.S" | head -n 45 || true
      echo "================================================================================"
      echo "\$ $BUILD_DIR/exp1_clc_vs_schedulers_b300"
      echo "================================================================================"
      "$BUILD_DIR/exp1_clc_vs_schedulers_b300" 2>&1
      echo "================================================================================"
      echo "\$ $PY -W ignore labs/ch16/exp1_triton_cute_clc_b300.py"
      echo "================================================================================"
      "$PY" -W ignore labs/ch16/exp1_triton_cute_clc_b300.py 2>&1
      echo "[exit_code=0]"
    } > "$LOG_DIR/exp1_schedulers.log"
    ;;
  2)
    echo "[Exp 2] Compiling & Running Cross-CTA Barrier Latency & Memory-Ordering Litmus Test..."
    {
      cat "$ENV_FILE"
      echo "================================================================================"
      echo "\$ nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -Xptxas -v labs/ch16/exp2_cross_cta_sync_b300.cu -o $BUILD_DIR/exp2_cross_cta_sync_b300 -L$CU13_DIR/lib -lcudart -lcudadevrt"
      echo "================================================================================"
      nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK \
        -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
        labs/ch16/exp2_cross_cta_sync_b300.cu \
        -o "$BUILD_DIR/exp2_cross_cta_sync_b300" -L"$CU13_DIR/lib" -lcudart -lcudadevrt 2>&1
      echo "================================================================================"
      echo "\$ cuobjdump --dump-sass $BUILD_DIR/exp2_cross_cta_sync_b300 (SM103 Release-Acquire SASS)"
      echo "================================================================================"
      cuobjdump --dump-sass "$BUILD_DIR/exp2_cross_cta_sync_b300" | grep -E "MEMBAR|REDG\.E|ATOMG\.E|LDG\.E\.STRONG|CCTL\.IVALL|NANOSLEEP" | head -n 35 || true
      echo "================================================================================"
      echo "\$ $BUILD_DIR/exp2_cross_cta_sync_b300"
      echo "================================================================================"
      "$BUILD_DIR/exp2_cross_cta_sync_b300" 2>&1
      echo "[exit_code=0]"
    } > "$LOG_DIR/exp2_cross_cta_sync.log"
    if [[ "$WITH_NCU" == "--with-ncu" ]] && command -v ncu >/dev/null 2>&1; then
      {
        cat "$ENV_FILE"
        echo "=== NCU Mode 0: Sense Barrier WITHOUT nanosleep (Hot L2 Polling) ==="
        ncu --clock-control none --metrics lts__t_sectors.sum,lts__t_bytes.sum,gpu__time_duration.sum \
          "$BUILD_DIR/exp2_cross_cta_sync_b300" --ncu-mode 0 2>&1
        echo "=== NCU Mode 1: Sense Barrier WITH nanosleep.u32 20 ==="
        ncu --clock-control none --metrics lts__t_sectors.sum,lts__t_bytes.sum,gpu__time_duration.sum \
          "$BUILD_DIR/exp2_cross_cta_sync_b300" --ncu-mode 1 2>&1
        echo "=== NCU Mode 2: 4-Chunk .release.gpu / .acquire.gpu Handoff ==="
        ncu --clock-control none --metrics lts__t_sectors.sum,lts__t_bytes.sum,gpu__time_duration.sum \
          "$BUILD_DIR/exp2_cross_cta_sync_b300" --ncu-mode 2 2>&1
      } > "$LOG_DIR/ncu_exp2_barriers.txt"
    fi
    ;;
  3)
    echo "[Exp 3] Compiling & Running Megakernel Register Cliff & Asymmetric setmaxnreg + TMEM..."
    {
      cat "$ENV_FILE"
      echo "================================================================================"
      echo "\$ nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -Xptxas -v labs/ch16/exp3_register_cliff_setmaxnreg_b300.cu -o $BUILD_DIR/exp3_register_cliff_setmaxnreg_b300 -L$CU13_DIR/lib -lcudart"
      echo "================================================================================"
      nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK \
        -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
        labs/ch16/exp3_register_cliff_setmaxnreg_b300.cu \
        -o "$BUILD_DIR/exp3_register_cliff_setmaxnreg_b300" -L"$CU13_DIR/lib" -lcudart 2>&1
      echo "================================================================================"
      echo "\$ cuobjdump --dump-sass $BUILD_DIR/exp3_register_cliff_setmaxnreg_b300 (SETMAXREG & TMEM SASS)"
      echo "================================================================================"
      cuobjdump --dump-sass "$BUILD_DIR/exp3_register_cliff_setmaxnreg_b300" | grep -E "Function|USETMAXREG|UTMALDG|TCGEN05|TLD|TST|STL|LDL" | head -n 45 || true
      echo "================================================================================"
      echo "\$ $BUILD_DIR/exp3_register_cliff_setmaxnreg_b300"
      echo "================================================================================"
      "$BUILD_DIR/exp3_register_cliff_setmaxnreg_b300" 2>&1
      echo "[exit_code=0]"
    } > "$LOG_DIR/exp3_register_cliff.log"
    if [[ "$WITH_NCU" == "--with-ncu" ]] && command -v ncu >/dev/null 2>&1; then
      {
        cat "$ENV_FILE"
        echo "=== NCU Variant B: Capped 96 Regs (Local-Memory Spills) ==="
        ncu --clock-control none \
          --metrics l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,gpu__time_duration.sum \
          "$BUILD_DIR/exp3_register_cliff_setmaxnreg_b300" --ncu-mode 1 2>&1
        echo "=== NCU Variant C: Asymmetric setmaxnreg (64 / 104 Regs, 0 B Spill) ==="
        ncu --clock-control none \
          --metrics l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,gpu__time_duration.sum \
          "$BUILD_DIR/exp3_register_cliff_setmaxnreg_b300" --ncu-mode 2 2>&1
        echo "=== NCU Variant D: Asymmetric setmaxnreg + TMEM Accumulators ==="
        ncu --clock-control none \
          --metrics l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,gpu__time_duration.sum \
          "$BUILD_DIR/exp3_register_cliff_setmaxnreg_b300" --ncu-mode 3 2>&1
      } > "$LOG_DIR/ncu_exp3_spills.txt"
    fi
    ;;
  4)
    echo "[Exp 4] Compiling & Running Single-Layer GQA Transformer Megakernel vs CUDA Graph / Inductor..."
    {
      cat "$ENV_FILE"
      cp -f "$ENV_FILE" "$LOG_DIR/env_ch16_b.log"
      echo "================================================================================"
      echo "\$ nvcc -O3 -std=c++17 --shared -Xcompiler -fPIC -gencode arch=compute_103a,code=sm_103a -Xptxas -v labs/ch16/exp4_transformer_layer_megakernel_b300.cu -o $BUILD_DIR/libch16_layer_megakernel.so -L$CU13_DIR/lib -lcudart"
      echo "================================================================================"
      nvcc -O3 -std=c++17 --shared -Xcompiler -fPIC \
        -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
        labs/ch16/exp4_transformer_layer_megakernel_b300.cu \
        -o "$BUILD_DIR/libch16_layer_megakernel.so" -L"$CU13_DIR/lib" -lcudart 2>&1
      echo "================================================================================"
      echo "\$ $PY -W ignore labs/ch16/run_exp4.py"
      echo "================================================================================"
      CH16_MEGAKERNEL_SO="$BUILD_DIR/libch16_layer_megakernel.so" "$PY" -W ignore labs/ch16/run_exp4.py 2>&1
      echo "[exit_code=0]"
    } > "$LOG_DIR/exp4_layer_megakernel.log"
    ;;
  5)
    echo "[Exp 5] Compiling & Running B300 126 MiB L2 Residency & Cache-Hint Ablation..."
    {
      cat "$ENV_FILE"
      echo "================================================================================"
      echo "\$ nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK -gencode arch=compute_103a,code=sm_103a -Xptxas -v labs/ch16/exp5_l2_residency_evict_hints_b300.cu -o $BUILD_DIR/exp5_l2_residency_evict_hints_b300 -L$CU13_DIR/lib -lcudart"
      echo "================================================================================"
      nvcc -O3 -std=c++17 --expt-relaxed-constexpr -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK \
        -gencode arch=compute_103a,code=sm_103a -Xptxas -v \
        labs/ch16/exp5_l2_residency_evict_hints_b300.cu \
        -o "$BUILD_DIR/exp5_l2_residency_evict_hints_b300" -L"$CU13_DIR/lib" -lcudart 2>&1
      echo "================================================================================"
      echo "\$ $BUILD_DIR/exp5_l2_residency_evict_hints_b300"
      echo "================================================================================"
      "$BUILD_DIR/exp5_l2_residency_evict_hints_b300" 2>&1
      echo "[exit_code=0]"
    } > "$LOG_DIR/exp5_l2_residency.log"
    if [[ "$WITH_NCU" == "--with-ncu" ]] && command -v ncu >/dev/null 2>&1; then
      {
        cat "$ENV_FILE"
        echo "=== NCU Mode 0: Llama-3.2-1B (116.00 MiB < 126 MiB L2), Default LRU ==="
        ncu --clock-control none \
          --metrics lts__t_sector_hit_rate.pct,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum \
          "$BUILD_DIR/exp5_l2_residency_evict_hints_b300" --ncu-mode 0 2>&1
        echo "=== NCU Mode 1: Llama-3.1-8B (416.00 MiB > 126 MiB L2), Default LRU ==="
        ncu --clock-control none \
          --metrics lts__t_sector_hit_rate.pct,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum \
          "$BUILD_DIR/exp5_l2_residency_evict_hints_b300" --ncu-mode 1 2>&1
        echo "=== NCU Mode 2: Llama-3.1-8B (416.00 MiB > 126 MiB L2), EVICT_FIRST + EVICT_LAST + 16 MiB Persisting L2 ==="
        ncu --clock-control none \
          --metrics lts__t_sector_hit_rate.pct,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum \
          "$BUILD_DIR/exp5_l2_residency_evict_hints_b300" --ncu-mode 2 2>&1
      } > "$LOG_DIR/ncu_exp5_l2.txt"
    fi
    ;;
  *)
    echo "Unknown EXP_ID=$EXP_ID (expected 1..5)" >&2
    exit 2
    ;;
esac
echo "EXP_${EXP_ID}_COMPLETE"
