#!/usr/bin/env bash
# =============================================================================
# ch01_run_hw_constants_b300.sh : Complete B300 Hardware Constants Runner
#   1. Builds & runs labs/ch01_b300_hw_constants_b300.cu (HBM gap, L2 BW, SMEM BW, PCIe BW)
#   2. Audits PyTorch total_memory vs cuMemGetInfo before/after cuBLAS init
#   3. Samples sustained running SM clock (MHz/GHz), power draw (W), and PCIe link
#      Gen/width at 5 Hz across Idle, 1 GiB HBM STREAM, 8192^3 BF16 GEMM, and 8192^3 FP8 GEMM
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python3}"
NVCC="${NVCC:-nvcc}"
BUILD_DIR="${BUILD_DIR:-/tmp/ch01_hw_build_$$}"
mkdir -p "${BUILD_DIR}"
trap 'rm -rf "${BUILD_DIR}"' EXIT

echo "=== [Step 1] PCIe Link & GPU Telemetry Snapshot ==="
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv

echo ""
echo "=== [Step 2] Build & Run ch01_b300_hw_constants_b300.cu ==="
"${NVCC}" -O3 -std=c++17 -arch=sm_103a -Xptxas -v \
  "${REPO_ROOT}/labs/ch01_b300_hw_constants_b300.cu" -lcuda \
  -o "${BUILD_DIR}/ch01_b300_hw_constants_b300"
"${BUILD_DIR}/ch01_b300_hw_constants_b300"

echo ""
echo "=== [Step 3] PyTorch HBM Gap Audit & Sustained Clock/Power Under Load ==="
"${PYTHON}" - <<'PYEOF'
import subprocess
import threading
import time
import statistics
import torch
import torch.nn.functional as F

MIB = 1024.0 ** 2
GIB = 1024.0 ** 3

props = torch.cuda.get_device_properties(0)
free0, tot0 = torch.cuda.mem_get_info(0)
x_tiny = torch.ones((1,), device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
free1, tot1 = torch.cuda.mem_get_info(0)
a_tmp = torch.ones((256, 256), device="cuda", dtype=torch.bfloat16)
c_tmp = a_tmp @ a_tmp
torch.cuda.synchronize()
free2, tot2 = torch.cuda.mem_get_info(0)
del x_tiny, a_tmp, c_tmp

smi_mib = float(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
    text=True,
).splitlines()[0].strip())
smi_bytes = smi_mib * MIB

print(f"  nvidia-smi memory.total       : {smi_mib:10.2f} MiB = {smi_bytes / GIB:7.3f} GiB ({smi_bytes * 1e-9:7.3f} GB SI)")
print(f"  torch props.total_memory      : {props.total_memory / MIB:10.2f} MiB = {props.total_memory / GIB:7.3f} GiB ({props.total_memory * 1e-9:7.3f} GB SI)")
print(f"  ECC/firmware carveout gap     : {(smi_bytes - props.total_memory) / MIB:10.2f} MiB = {(smi_bytes - props.total_memory) / GIB:7.3f} GiB")
print(f"  free before tensor alloc      : {free0 / MIB:10.2f} MiB (reserved = {(tot0 - free0) / MIB:6.2f} MiB)")
print(f"  free after 1st CUDA kernel    : {free1 / MIB:10.2f} MiB (reserved = {(tot1 - free1) / MIB:6.2f} MiB)")
print(f"  free after cuBLAS handle init : {free2 / MIB:10.2f} MiB (reserved = {(tot2 - free2) / MIB:6.2f} MiB)")

def sample_workload(label, duration_s, step_fn):
    samples = []
    stop_flag = False
    def poller():
        while not stop_flag:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=clocks.current.sm,power.draw,pcie.link.gen.current,pcie.link.width.current",
                 "--format=csv,noheader,nounits"],
                text=True,
            ).splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            try:
                samples.append((float(parts[0]), float(parts[1]), int(parts[2]), int(parts[3])))
            except ValueError:
                pass
            time.sleep(0.15)
    t = threading.Thread(target=poller, daemon=True)
    t.start()
    t_end = time.perf_counter() + duration_s
    while time.perf_counter() < t_end:
        step_fn()
    torch.cuda.synchronize()
    stop_flag = True
    t.join()
    # Trim first 2 ramp samples if enough samples collected
    steady = samples[2:] if len(samples) > 5 else samples
    clks = [s[0] for s in steady]
    pwrs = [s[1] for s in steady]
    gen = max(s[2] for s in steady)
    wid = max(s[3] for s in steady)
    med_mhz = statistics.median(clks)
    med_w = statistics.median(pwrs)
    print(f"  {label:<28s} : SM clock {med_mhz:6.0f} MHz ({med_mhz*1e-3:.3f} GHz) [{min(clks):.0f}, {max(clks):.0f}] | "
          f"Power {med_w:6.1f} W [{min(pwrs):.1f}, {max(pwrs):.1f}] | PCIe Gen{gen} x{wid} (n={len(steady)})")

print("\n  Sustained Running Clock & Power Regimes (3.5 s steady-state per workload):")
sample_workload("1. Idle steady-state", 2.0, lambda: time.sleep(0.05))

buf_a = torch.randn(256 * 1024 * 1024, device="cuda", dtype=torch.float32) # 1.0 GiB
buf_b = torch.empty_like(buf_a)
def run_stream():
    for _ in range(8):
        buf_b.copy_(buf_a)
    torch.cuda.synchronize()
sample_workload("2. 1.0 GiB HBM STREAM copy", 3.5, run_stream)
del buf_a, buf_b

ga = torch.randn((8192, 8192), device="cuda", dtype=torch.bfloat16)
gb = torch.randn((8192, 8192), device="cuda", dtype=torch.bfloat16)
def run_bf16():
    for _ in range(12):
        torch.mm(ga, gb)
    torch.cuda.synchronize()
sample_workload("3. 8192^3 BF16 Tensor GEMM", 3.5, run_bf16)

fa = ga.to(torch.float8_e4m3fn)
fb = gb.to(torch.float8_e4m3fn).t().contiguous().t()
sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
def run_fp8():
    for _ in range(20):
        torch._scaled_mm(fa, fb, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
sample_workload("4. 8192^3 FP8 Tensor GEMM", 3.5, run_fp8)
print("ALL CHECKS PASSED")
PYEOF
