#!/usr/bin/env python3
"""
===============================================================================
[Chapter 01 Lab] Roofline Model Microbenchmark & Empirical Ridge Point Analyzer
===============================================================================

Learning objectives:
1. Measure the two physical limits of GPU performance with microbenchmarks:
   - Memory bandwidth ceiling (HBM bandwidth, TB/s)
   - Compute ceiling (Tensor Core throughput, TFLOP/s)
2. See how a kernel falls into the memory-bound or the compute-bound region, based on its arithmetic intensity (AI = FLOPs / bytes).
3. Compute the ridge point (= peak TFLOP/s / peak bandwidth), the boundary between the two regions. Then find where real LLM operations (vector add, RMSNorm, decode GEMV, prefill GEMM) sit on the Roofline.

4. (Also runs on CPU) Run the A100/H100/B200/B300 spec table, the ridge point per precision, an occupancy calculator, and a latency-hiding calculator based on Little's law.
   Check on the Roofline table where vector add, RMSNorm, GEMV, and GEMM sit for each GPU and precision.

Notes on the source of the numbers:
- Each value in GPU_SPECS has its source in a comment (NVIDIA datasheet or tuning guide). Values marked "ESTIMATE" come from public data or were estimated from generation ratios.
  Specs differ by power limit and SKU, so check the SKU datasheet before real analysis.
  The B300 values are MEASURED (device query, the B300 runs) or VENDOR (NVIDIA pages, see the B300 entry of GPU_SPECS).
- The measured path (run_cuda_roofline_bench) works only when a CUDA GPU is present. Its logic ran and was verified on B300 (sm_103, torch 2.13+cu130) (the B300 run record of the chapter).

How to run:
- NVIDIA GPU host (PyTorch with CUDA installed):
    python3 ch01_roofline_bench.py
- Host without a GPU (CPU only):
    python3 ch01_roofline_bench.py
    -> Falls back to the analytical Roofline simulation mode automatically.
    (Exits 0 without torch. The last line is `ALL CHECKS PASSED`.)

Reading the output:
- "Roofline Summary" table: AI (FLOP/Byte), the Roofline ceiling min(Peak, AI*BW), and the region (Memory-Bound or Compute-Bound).
- "[Spec table]": dense TFLOP/s per GPU and precision, and the ridge point (= TFLOP/s*1e3 / GB/s, FLOP/B).
- "[Occupancy]": from the resource use per block, the share of active warps per SM and the limiting resource.
- "[Latency hiding]": how many bytes per SM must be in flight to saturate HBM bandwidth.
- "[Placement table]": which GPU and precision make each workload memory-bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# torch is optional. If it is missing or broken (any error, not only ImportError), the CPU analytical path still runs.
try:
    import torch  # type: ignore
except Exception:
    torch = None  # type: ignore


# -----------------------------------------------------------------------------
# 1. Data structures and the Roofline formula
# -----------------------------------------------------------------------------
@dataclass
class GPUHardwareSpec:
    """Reference GPU hardware spec (dense BF16/FP16 Tensor Core)."""
    name: str
    peak_bf16_tflops: float   # TFLOP/s (10^12 FLOP/s)
    peak_hbm_bw_gbs: float    # GB/s (10^9 Bytes/s)

    @property
    def ridge_point(self) -> float:
        """
        Ridge Point (FLOP/Byte) = Peak Compute (GFLOP/s) / Peak BW (GB/s).
        A kernel whose arithmetic intensity (AI) is below this value is memory-bound.
        A kernel above this value is compute-bound.
        """
        return (self.peak_bf16_tflops * 1000.0) / self.peak_hbm_bw_gbs


@dataclass
class BenchmarkRecord:
    """Roofline measurement (or simulation) result for one workload."""
    name: str
    flops: float
    bytes_moved: float
    achieved_tflops: float
    achieved_bw_gbs: float
    regime: str  # "Memory-Bound" or "Compute-Bound"

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / max(self.bytes_moved, 1.0)


def roofline_attainable_tflops(
    ai_flop_per_byte: float,
    peak_tflops: float,
    peak_bw_gbs: float,
) -> Tuple[float, str]:
    """
    Roofline ceiling formula:
        Attainable Perf = min(Peak_Compute, AI * Peak_Bandwidth)
    """
    mem_ceiling_tflops = (ai_flop_per_byte * peak_bw_gbs) / 1000.0
    if mem_ceiling_tflops < peak_tflops:
        return mem_ceiling_tflops, "Memory-Bound"
    return peak_tflops, "Compute-Bound"


# -----------------------------------------------------------------------------
# 2. Real CUDA GPU microbenchmarks (when PyTorch and CUDA are available)
# -----------------------------------------------------------------------------
def _cuda_time_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    """Measures kernel time with CUDA events (ms)."""
    assert torch is not None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run_cuda_roofline_bench() -> Tuple[GPUHardwareSpec, List[BenchmarkRecord]]:
    """
    On a real CUDA device:
      1) Measure the empirical HBM bandwidth (peak empirical BW) with vector copy and vector add
      2) Measure the empirical Tensor Core throughput (peak empirical TFLOP/s) with large BF16/FP16 GEMMs
      3) Sweep matrix multiplies of many (M, N, K) sizes and watch the change from memory-bound to compute-bound
    """
    assert torch is not None and torch.cuda.is_available()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    major, _ = torch.cuda.get_device_capability(device)
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    elem_bytes = 2  # FP16 / BF16

    print(f"[CUDA MODE] Detected GPU: {gpu_name} (Compute Capability sm_{major}x, dtype={dtype})")
    records: List[BenchmarkRecord] = []

    # (A) HBM bandwidth test 1: vector copy (1 read + 1 write = 2 tensors)
    # Use 128 Mi elements (256 MiB x2 = 512 MiB). That is larger than the L2 cache (H100 50 MiB, B200 126 MiB).
    n_elems = 128 * 1024 * 1024
    x = torch.randn(n_elems, device=device, dtype=dtype)
    y = torch.empty_like(x)
    ms_copy = _cuda_time_ms(lambda: y.copy_(x), warmup=5, iters=30)
    bytes_copy = 2.0 * n_elems * elem_bytes
    bw_copy_gbs = (bytes_copy / (ms_copy * 1e-3)) / 1e9
    records.append(BenchmarkRecord(
        name="Vector Copy (2 x 256 MiB)",
        flops=0.0,
        bytes_moved=bytes_copy,
        achieved_tflops=0.0,
        achieved_bw_gbs=bw_copy_gbs,
        regime="Memory-Bound",
    ))

    # (B) HBM bandwidth test 2: vector add (2 reads + 1 write = 3 tensors, 1 FLOP per element)
    z = torch.empty_like(x)
    ms_add = _cuda_time_ms(lambda: torch.add(x, y, out=z), warmup=5, iters=30)
    bytes_add = 3.0 * n_elems * elem_bytes
    flops_add = float(n_elems)
    bw_add_gbs = (bytes_add / (ms_add * 1e-3)) / 1e9
    tflops_add = (flops_add / (ms_add * 1e-3)) / 1e12
    records.append(BenchmarkRecord(
        name="Vector Add (STREAM Add, c=a+b)",
        flops=flops_add,
        bytes_moved=bytes_add,
        achieved_tflops=tflops_add,
        achieved_bw_gbs=bw_add_gbs,
        regime="Memory-Bound",
    ))
    del x, y, z
    torch.cuda.empty_cache()

    empirical_peak_bw = max(bw_copy_gbs, bw_add_gbs)

    # (C) GEMM sweep: decode GEMV (M=1) -> small batch -> large prefill GEMM
    gemm_shapes: List[Tuple[str, int, int, int]] = [
        ("Decode GEMV (M=1, K=8192, N=8192)",      1, 8192, 8192),
        ("Small Batch (M=16, K=8192, N=8192)",    16, 8192, 8192),
        ("Mid Batch   (M=128, K=8192, N=8192)",  128, 8192, 8192),
        ("Near Ridge  (M=256, K=8192, N=8192)",  256, 8192, 8192),
        ("Prefill     (M=2048, K=8192, N=8192)", 2048, 8192, 8192),
        ("Large GEMM  (M=8192, K=8192, N=8192)", 8192, 8192, 8192),
    ]

    empirical_peak_tflops = 0.0
    temp_gemm_records: List[BenchmarkRecord] = []

    for label, M, K, N in gemm_shapes:
        a = torch.randn((M, K), device=device, dtype=dtype)
        b = torch.randn((K, N), device=device, dtype=dtype)
        ms = _cuda_time_ms(lambda: torch.matmul(a, b), warmup=10, iters=40)
        # Matrix multiply FLOPs = 2 * M * N * K (1 multiply + 1 add)
        flops = 2.0 * M * N * K
        # Minimum theoretical HBM traffic = read A + read B + write C
        bytes_moved = float(M * K + K * N + M * N) * elem_bytes
        tflops = (flops / (ms * 1e-3)) / 1e12
        bw_gbs = (bytes_moved / (ms * 1e-3)) / 1e9
        empirical_peak_tflops = max(empirical_peak_tflops, tflops)
        temp_gemm_records.append(BenchmarkRecord(
            name=label,
            flops=flops,
            bytes_moved=bytes_moved,
            achieved_tflops=tflops,
            achieved_bw_gbs=bw_gbs,
            regime="",
        ))
        del a, b

    spec = GPUHardwareSpec(
        name=f"{gpu_name} (Empirical)",
        peak_bf16_tflops=empirical_peak_tflops,
        peak_hbm_bw_gbs=empirical_peak_bw,
    )

    for rec in temp_gemm_records:
        rec.regime = (
            "Compute-Bound"
            if rec.arithmetic_intensity >= spec.ridge_point
            else "Memory-Bound"
        )
        records.append(rec)

    return spec, records


# -----------------------------------------------------------------------------
# 3. CPU fallback: analytical Roofline simulation (H100 / B200 / B300; main() runs it for REFERENCE_GPUS[1:])
# -----------------------------------------------------------------------------
# Precision keys: tf32 / bf16 (= fp16) / fp8 / fp4 / int8 (all *dense*, 2:4 sparsity not applied). fp64 is the Tensor Core value.
# Values are TFLOP/s (int8 is TOPS). None = no trusted value in this table: the path does not exist, or (as for B300 INT8)
# the path is reported as reduced but the number is not confirmed. None does not claim that the hardware lacks the path.
# Source tags: [DS] = NVIDIA datasheet sparse value divided by 2 (dense), [TG] = tuning guide or architecture whitepaper,
#           [EST] = ESTIMATE (derived from public data or estimated from generation ratios; can differ by +-10% or more with SKU and power settings).
GPU_SPECS: Dict[str, dict] = {
    "A100": {
        "full_name": "NVIDIA A100 SXM4 (80 GB = 74.5 GiB)",
        # HBM2e 2039 GB/s: [DS] A100 80GB datasheet (5120-bit @ ~3.2 Gbps)
        "hbm_bw_gbs": 2039.0,
        # TF32 156, FP16/BF16 312, INT8 624 (dense): [DS] A100 datasheet (sparse values are 2x each)
        # FP64 Tensor 19.5: [DS]. FP8 and FP4 do not exist on Ampere.
        "tflops": {"tf32": 156.0, "bf16": 312.0, "fp8": None, "fp4": None, "int8": 624.0, "fp64": 19.5},
        # SM and resource limits: [TG] Ampere Tuning Guide (cc 8.0): 108 SM, 64K reg/SM, 2048 thr/SM, 32 block/SM, 164 KiB smem/SM
        "sms": 108, "regs_per_sm": 65536, "max_threads_per_sm": 2048, "max_blocks_per_sm": 32,
        "smem_per_sm_kb": 164, "l2_mb": 40,
        # boost clock 1.41 GHz [DS] (used to convert latency cycles to ns)
        "clock_ghz": 1.41,
        "source": "NVIDIA A100 datasheet [DS]; Ampere Tuning Guide [TG]",
    },
    "H100": {
        "full_name": "NVIDIA H100 SXM5 (80 GB = 74.5 GiB)",
        # HBM3 3350 GB/s: [DS] H100 SXM datasheet (3.35 TB/s)
        "hbm_bw_gbs": 3350.0,
        # TF32 494, BF16/FP16 989, FP8 1979, INT8 1979 TOPS (dense): [DS] H100 datasheet sparse values (989/1979/3958/3958) / 2
        # FP64 Tensor 67: [DS]
        "tflops": {"tf32": 494.0, "bf16": 989.0, "fp8": 1979.0, "fp4": None, "int8": 1979.0, "fp64": 67.0},
        # [TG] Hopper Tuning Guide (cc 9.0): 132 SM, 64K reg/SM, 2048 thr/SM, 32 block/SM, 228 KiB smem/SM, L2 50 MiB
        "sms": 132, "regs_per_sm": 65536, "max_threads_per_sm": 2048, "max_blocks_per_sm": 32,
        "smem_per_sm_kb": 228, "l2_mb": 50,
        # boost clock 1.98 GHz [EST] (used to convert latency cycles to ns)
        "clock_ghz": 1.98,
        "source": "NVIDIA H100 datasheet [DS]; Hopper Tuning Guide [TG]",
    },
    "B200": {
        "full_name": "NVIDIA B200 SXM (192 GB = 178.8 GiB)",
        # HBM3e 8 TB/s: [DS] HGX/DGX B200 datasheet (8 TB/s per GPU)
        "hbm_bw_gbs": 8000.0,
        # DGX B200 datasheet: the 8-GPU sparse total is converted to per GPU and divided by 2: TF32 1125, BF16/FP16 2250, FP8 4500,
        # INT8 4500 (dense), FP64 Tensor 40. The values depend on the power setting (1000 W class), so they are treated as [EST].
        # FP4 10000 = NVFP4 dense 10 PFLOP/s (cited from the NVIDIA blog 'Inside NVIDIA Blackwell Ultra'; the source differs from the sparse/2 conversion above, so [EST]).
        "tflops": {"tf32": 1125.0, "bf16": 2250.0, "fp8": 4500.0, "fp4": 10000.0, "int8": 4500.0, "fp64": 40.0},
        # [EST] cc 10.0: 148 SM, 64K reg/SM, 2048 thr/SM, 228 KiB smem/SM (227 KiB per block), 256 KiB TMEM/SM, L2 ~126 MiB
        "sms": 148, "regs_per_sm": 65536, "max_threads_per_sm": 2048, "max_blocks_per_sm": 32,
        "smem_per_sm_kb": 228, "l2_mb": 126,
        # boost clock [EST] (used to convert latency cycles to ns)
        "clock_ghz": 1.9,
        "source": "NVIDIA DGX/HGX B200 datasheet (per-GPU, sparse/2) [DS][EST]; Blackwell Tuning Guide [TG]",
    },
    "B300": {
        "full_name": "NVIDIA B300 / Blackwell Ultra (288 GB = 268.2 GiB)",
        # VENDOR: NVIDIA Blackwell Ultra blog, "8 TB/s per GPU" (HBM3e, 288 GB = 268.2 GiB)
        "hbm_bw_gbs": 8000.0,
        # VENDOR, dense per GPU: TF32 1125 and BF16 2250 from the NVIDIA HGX B300 page (sparse / 2 / 8 GPUs);
        # FP8 4500 (HGX page), NVFP4 13500 (HGX page, 108 PFLOP/s dense / 8). The Blackwell Ultra blog also reports NVFP4 15000 (not used here).
        # FP64 1.25 = HGX "FP64 10 TFLOPS" / 8 GPUs. INT8 is not listed for B300 (None).
        "tflops": {"tf32": 1125.0, "bf16": 2250.0, "fp8": 4500.0, "fp4": 13500.0, "int8": None, "fp64": 1.25},
        # MEASURED on B300 (device query, nvidia-smi): 148 SMs, 65,536 registers per SM, 2048 threads per SM, 32 blocks per SM,
        # 228 KiB shared memory per SM, 126 MiB L2.
        "sms": 148, "regs_per_sm": 65536, "max_threads_per_sm": 2048, "max_blocks_per_sm": 32,
        "smem_per_sm_kb": 228, "l2_mb": 126,
        # MEASURED: 2.032 GHz is the maximum SM clock (device query, clocks.max.sm). It is not a sustained clock.
        "clock_ghz": 2.032,
        # MEASURED on B300, ch01 lab run 1: BF16 GEMM 1770.6 TFLOP/s and HBM vector add 6720.7 GB/s (see the B300 measured results in the labs README).
        "measured": {"bf16_tflops": 1770.6, "hbm_bw_gbs": 6720.7},
        "source": "MEASURED (device query on B300) and VENDOR (NVIDIA Blackwell Ultra blog and HGX B300 page).",
    },
}
PRECISIONS = ["tf32", "bf16", "fp8", "fp4", "fp64"]


def ridge_point_for(gpu_key: str, precision: str) -> float:
    """Ridge point per precision (FLOP/Byte) = dense TFLOPS * 1e3 / HBM GB/s."""
    tf = GPU_SPECS[gpu_key]["tflops"][precision]
    assert tf is not None, f"{gpu_key} has no {precision} tensor path"
    return tf * 1000.0 / GPU_SPECS[gpu_key]["hbm_bw_gbs"]


REFERENCE_GPUS: List[GPUHardwareSpec] = [
    GPUHardwareSpec(g["full_name"], peak_bf16_tflops=g["tflops"]["bf16"], peak_hbm_bw_gbs=g["hbm_bw_gbs"])
    for g in (GPU_SPECS["A100"], GPU_SPECS["H100"], GPU_SPECS["B200"], GPU_SPECS["B300"])
]


def run_analytical_simulation(
    spec: GPUHardwareSpec,
    bw_efficiency: float = 0.85,
    compute_efficiency: float = 0.80,
) -> Tuple[GPUHardwareSpec, List[BenchmarkRecord]]:
    """
    Analytical Roofline simulator. It runs when no CUDA GPU is present.
    It applies the assumed efficiencies (bandwidth 85%, compute 80%). These are assumptions, not limits.
    The measured peak can be lower or higher than these datasheet ratios, depending on the SKU, kernel, and power setting.
    """
    elem_bytes = 2  # BF16
    eff_bw = spec.peak_hbm_bw_gbs * bw_efficiency
    eff_tflops = spec.peak_bf16_tflops * compute_efficiency
    eff_spec = GPUHardwareSpec(
        name=f"{spec.name} [Analytical Sim]",
        peak_bf16_tflops=eff_tflops,
        peak_hbm_bw_gbs=eff_bw,
    )

    # Typical LLM and deep learning workloads (name, FLOPs, bytes)
    D = 8192
    workloads: List[Tuple[str, float, float]] = [
        ("Vector Copy (2 x 256 MiB)",          0.0,                  2.0 * 128 * 2**20 * elem_bytes),
        ("Vector Add (128M BF16)",            128e6,                3.0 * 128e6 * elem_bytes),
        ("RMSNorm (B=32, S=2048, D=8192)",    4.0 * 32 * 2048 * D,  2.0 * 32 * 2048 * D * elem_bytes),
        ("Decode GEMV (M=1, K=8192, N=8192)", 2.0 * 1 * D * D,      (1 * D + D * D + 1 * D) * elem_bytes),
        ("Small Batch (M=16, K=8192, N=8192)",2.0 * 16 * D * D,     (16 * D + D * D + 16 * D) * elem_bytes),
        ("Near Ridge  (M=256,K=8192, N=8192)",2.0 * 256 * D * D,    (256 * D + D * D + 256 * D) * elem_bytes),
        ("Prefill     (M=2048,K=8192,N=8192)",2.0 * 2048 * D * D,   (2048 * D + D * D + 2048 * D) * elem_bytes),
        ("Large GEMM  (M=8192,K=8192,N=8192)",2.0 * 8192 * D * D,   (8192 * D + D * D + 8192 * D) * elem_bytes),
    ]

    records: List[BenchmarkRecord] = []
    for name, flops, bytes_moved in workloads:
        ai = flops / max(bytes_moved, 1.0)
        if flops == 0.0:
            achieved_tflops = 0.0
            achieved_bw = eff_bw
            regime = "Memory-Bound"
        else:
            achieved_tflops, regime = roofline_attainable_tflops(ai, eff_tflops, eff_bw)
            achieved_bw = (achieved_tflops * 1000.0) / max(ai, 1e-12)
        records.append(BenchmarkRecord(
            name=name,
            flops=flops,
            bytes_moved=bytes_moved,
            achieved_tflops=achieved_tflops,
            achieved_bw_gbs=achieved_bw,
            regime=regime,
        ))
    return eff_spec, records


# -----------------------------------------------------------------------------
# 4. ASCII tables and log-log Roofline chart output
# -----------------------------------------------------------------------------
def print_roofline_table(
    spec: GPUHardwareSpec,
    records: List[BenchmarkRecord],
    ds_spec: Optional[GPUHardwareSpec] = None,
) -> None:
    """If ds_spec is None, this is the measured (CUDA) path: %Roof = achieved / Roofline ceiling (from spec).
    If ds_spec is given, this is the analytical path: %DSpeak = achieved / datasheet peak (from ds_spec)."""
    print()
    print("=" * 98)
    print(f" Roofline Summary : {spec.name}")
    print(
        f" Peak Compute     : {spec.peak_bf16_tflops:8.1f} TFLOP/s (BF16/FP16) | "
        f"Peak HBM BW : {spec.peak_hbm_bw_gbs:7.1f} GB/s | "
        f"Ridge Point : {spec.ridge_point:6.1f} FLOP/Byte"
    )
    print("=" * 98)
    pct_label = "%Roof" if ds_spec is None else "%DSpeak"
    header = (
        f"{'Workload':<38} | {'AI (FLOP/B)':>11} | {'TFLOP/s':>9} | "
        f"{'BW (GB/s)':>9} | {pct_label:>7} | {'Regime':<13}"
    )
    print(header)
    print("-" * 98)
    for r in records:
        if ds_spec is not None:
            # Analytical path: relative to the datasheet peak (FLOP rows use TFLOP/s, copy rows use GB/s)
            if r.flops == 0.0:
                pct = (r.achieved_bw_gbs / max(ds_spec.peak_hbm_bw_gbs, 1e-9)) * 100.0
            else:
                pct = (r.achieved_tflops / max(ds_spec.peak_bf16_tflops, 1e-9)) * 100.0
        elif r.flops == 0.0:
            pct = (r.achieved_bw_gbs / max(spec.peak_hbm_bw_gbs, 1e-9)) * 100.0
        else:
            att, _ = roofline_attainable_tflops(
                r.arithmetic_intensity, spec.peak_bf16_tflops, spec.peak_hbm_bw_gbs
            )
            pct = (r.achieved_tflops / max(att, 1e-9)) * 100.0
        print(
            f"{r.name:<38} | {r.arithmetic_intensity:9.2f} | "
            f"{r.achieved_tflops:9.2f} | {r.achieved_bw_gbs:9.1f} | "
            f"{pct:6.1f}% | {r.regime:<13}"
        )
    print("=" * 98)


def print_ascii_roofline_plot(spec: GPUHardwareSpec, records: List[BenchmarkRecord]) -> None:
    """Simple log-log ASCII Roofline plot (X axis: AI, Y axis: TFLOP/s)."""
    width, height = 64, 14
    ai_min_exp, ai_max_exp = -1.0, 4.0       # AI: 0.1 ~ 10000 FLOP/Byte
    tf_min_exp, tf_max_exp = -1.0, 3.6       # Perf: 0.1 ~ 4000 TFLOP/s

    grid = [[" " for _ in range(width)] for _ in range(height)]

    def to_xy(ai: float, tf: float) -> Tuple[int, int]:
        x_norm = (math.log10(max(ai, 10 ** ai_min_exp)) - ai_min_exp) / (ai_max_exp - ai_min_exp)
        y_norm = (math.log10(max(tf, 10 ** tf_min_exp)) - tf_min_exp) / (tf_max_exp - tf_min_exp)
        col = max(0, min(width - 1, int(round(x_norm * (width - 1)))))
        row = max(0, min(height - 1, height - 1 - int(round(y_norm * (height - 1)))))
        return col, row

    # Draw the Roofline ceiling ('/' = memory-bound slope, '-' = compute-bound ceiling)
    for col in range(width):
        ai_val = 10 ** (ai_min_exp + (col / (width - 1)) * (ai_max_exp - ai_min_exp))
        att_tf, reg = roofline_attainable_tflops(ai_val, spec.peak_bf16_tflops, spec.peak_hbm_bw_gbs)
        _, row = to_xy(ai_val, att_tf)
        grid[row][col] = "/" if reg == "Memory-Bound" else "-"

    # Ridge point marker ('R')
    rx, ry = to_xy(spec.ridge_point, spec.peak_bf16_tflops)
    grid[ry][rx] = "R"

    # Workload markers ('1', '2', ...)
    legend: List[str] = []
    idx = 1
    for r in records:
        if r.flops <= 0.0 or r.achieved_tflops <= 0.0:
            continue
        cx, cy = to_xy(r.arithmetic_intensity, r.achieved_tflops)
        grid[cy][cx] = str(idx)
        legend.append(f"  [{idx}] {r.name} (AI={r.arithmetic_intensity:.1f} FLOP/B, {r.achieved_tflops:.1f} TFLOP/s)")
        idx += 1

    print("\n[ASCII Log-Log Roofline Chart]  (R = Ridge Point, / = HBM Ceiling, - = Compute Ceiling)")
    for row_idx, line in enumerate(grid):
        y_exp = tf_max_exp - (row_idx / (height - 1)) * (tf_max_exp - tf_min_exp)
        y_label = f"{10 ** y_exp:6.1f}" if row_idx in (0, height // 2, height - 1) else "      "
        print(f" {y_label} TF/s |{''.join(line)}|")
    print("             +" + "-" * width + "+")
    print("              0.1          1           10          100         1000       10000  (AI: FLOP/Byte)")
    for item in legend:
        print(item)


def print_generation_comparison() -> None:
    """Table of how the NVIDIA ridge point changed by generation."""
    print("\n[Ridge point by GPU generation: why the memory wall keeps getting worse]")
    print(f"{'GPU Architecture':<40} | {'BF16 peak (TFLOP/s)':>19} | {'HBM (GB/s)':>10} | {'Ridge (FLOP/B)':>14}")
    print("-" * 94)
    for g in sorted(REFERENCE_GPUS, key=lambda g: "B300" not in g.name):   # B300 (primary GPU) first
        print(
            f"{g.name:<40} | {g.peak_bf16_tflops:19.0f} | "
            f"{g.peak_hbm_bw_gbs:10.0f} | {g.ridge_point:14.2f}"
        )
    print("-" * 94)
    print("-> Key insight: on B300, H100 and B200 (datasheet peak), a kernel needs BF16 AI >= about 280 to 300 FLOP/B")
    print("   before it becomes compute-bound and the Tensor Cores stay busy. (The measured ridge can differ by SKU and kernel.)")
    print("   On B300 the measured ridge is 1770.6 / 6.7207 = 263.5 FLOP/B. The 281.25 above uses the datasheet peak.")
    print("   (LLM decode at batch 1 has AI ~= 1, which is severely memory-bound)")


# -----------------------------------------------------------------------------
# 5. Spec table and ridge point per precision
# -----------------------------------------------------------------------------
def _fmt_small(v: float, width: int) -> str:
    """Below 10, show two decimals (for example FP64 1.25, ridge 0.16). Otherwise show an integer."""
    return f"{v:{width}.2f}" if v < 10 else f"{v:{width}.0f}"


def print_spec_table() -> None:
    print("\n[Spec table] Dense TFLOP/s (no sparsity) and ridge point per precision = TFLOP/s*1e3/BW  (FLOP/B)")
    print("  B200 (marked '*') has [EST] values (see the source comments). B300 values are VENDOR or MEASURED. '-' = no path or no trusted value in this table")
    head = f"  {'GPU':<6} {'HBM GB/s':>9} | " + " | ".join(f"{p.upper():>14}" for p in PRECISIONS)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for key in ("B300", "A100", "H100", "B200"):
        g = GPU_SPECS[key]
        cells = []
        for p in PRECISIONS:
            tf = g["tflops"][p]
            cells.append(f"{'-':>14}" if tf is None
                         else f"{_fmt_small(tf, 7)} /{_fmt_small(ridge_point_for(key, p), 5)}")
        star = "*" if key == "B200" else " "
        print(f"  {key + star:<6} {g['hbm_bw_gbs']:9.0f} | " + " | ".join(cells))
    print("  (each cell: TFLOP/s / ridge [FLOP/B])  -> lower precision raises the ridge: more FLOP is needed per byte")


# -----------------------------------------------------------------------------
# 6. Occupancy calculator
# -----------------------------------------------------------------------------
def occupancy(gpu_key: str, threads_per_block: int, regs_per_thread: int, smem_per_block_bytes: int) -> dict:
    """Number of blocks and warps that can be resident on one SM at the same time.

    The block count is the smallest of four resource limits: (1) threads, (2) block slots, (3) register file, (4) shared memory.
    Registers are allocated per warp, rounded up in units of 256 (CUDA occupancy calculator rule).
    Shared memory has an extra 1 KiB system reservation per block (cc 8.x/9.x).
    Invalid launches (threads/block 1..1024, regs/thread 1..255, smem/block <= 232448 B = 227 KiB opt-in max)
    return blocks=0 and limiter='invalid launch'.
    If several resources tie for the smallest limit, the limiter joins all of them with ' = ' (for example 'registers = shared memory').
    The smem unit is KiB (2^10 B). The hardware limits are binary units such as 227 KiB and 228 KiB.
    """
    if not (1 <= threads_per_block <= 1024) or not (1 <= regs_per_thread <= 255) \
            or not (0 <= smem_per_block_bytes <= 232448):
        return {"blocks_per_sm": 0, "active_warps": 0, "occupancy": 0.0, "limiter": "invalid launch", "limits": {}}
    g = GPU_SPECS[gpu_key]
    warps_per_block = ceil_div_int(threads_per_block, 32)
    max_warps = g["max_threads_per_sm"] // 32
    regs_per_warp = ceil_div_int(regs_per_thread * 32, 256) * 256
    limits = {
        "threads/warps": max_warps // warps_per_block,
        "block slots": g["max_blocks_per_sm"],
        "registers": g["regs_per_sm"] // (regs_per_warp * warps_per_block) if regs_per_thread > 0 else 10 ** 9,
        "shared memory": (g["smem_per_sm_kb"] * 1024) // (smem_per_block_bytes + 1024) if smem_per_block_bytes > 0
        else 10 ** 9,
    }
    blocks = min(limits.values())
    bottleneck = " = ".join(k for k, v in limits.items() if v == blocks)
    active_warps = min(blocks * warps_per_block, max_warps)
    return {
        "blocks_per_sm": blocks,
        "active_warps": active_warps,
        "occupancy": active_warps / max_warps,
        "limiter": bottleneck,
        "limits": limits,
    }


def ceil_div_int(a: int, b: int) -> int:
    return -(-a // b)


def print_occupancy_examples() -> None:
    print("\n[Occupancy] (block of 256 threads): which resource lowers occupancy (smem unit KiB = 2^10 B)")
    print(f"  {'GPU':<5} {'regs/thr':>8} {'smem/blk':>9} | {'blk/SM':>6} {'warps':>5} {'occ':>6}  limiter")
    for key in ("B300", "A100", "H100", "B200"):
        cases = ((32, 0), (64, 0), (128, 0), (64, 48 * 1024), (255, 0))
        if key == "H100":
            # 64 KiB smem/block: shared memory is the only limit (233472 // 66560 = 3 blocks)
            # 256 reg/thread is above the hardware limit (255), so this is an 'invalid launch' example
            cases += ((32, 64 * 1024), (256, 0))
        for regs, smem in cases:
            o = occupancy(key, 256, regs, smem)
            print(f"  {key:<5} {regs:8d} {smem // 1024:6d}KiB | {o['blocks_per_sm']:6d} {o['active_warps']:5d} "
                  f"{o['occupancy']*100:5.0f}%  {o['limiter']}")


# -----------------------------------------------------------------------------
# 7. Latency-hiding calculator (Little's law)
# -----------------------------------------------------------------------------
# Teaching assumption: latency is set in cycles. Convert to ns with each GPU's boost clock (ns = cycle / clock_ghz).
# 600 cycles is a teaching assumption. The measured global memory latency on Hopper H800 PCIe is about 479 cycles (Luo et al., arXiv 2402.13499 Table IV).
HBM_LATENCY_CYCLES = 600
# In this table, 'KiB' always means 2^10 B (1 KiB = 1024 B). Do not confuse it with the SI kB (10^3 B).


def latency_hiding(gpu_key: str, latency_cycles: float = HBM_LATENCY_CYCLES, bytes_per_thread_inflight: int = 16) -> dict:
    """Little's law: bytes in flight = bandwidth x latency.
    To saturate HBM, the whole GPU must keep BW*latency bytes outstanding at once.
    Bytes needed per SM divided by outstanding bytes per thread gives the threads needed per SM, which sets the occupancy lower bound.
    The more bytes each thread keeps outstanding (16 B vector loads x unroll), the less occupancy is needed (ILP takes over from occupancy).
    Latency in ns = latency_cycles / clock_ghz (each GPU's boost clock). BW (GB/s) x ns gives bytes directly (the 1e9 factors cancel).
    """
    g = GPU_SPECS[gpu_key]
    latency_ns = latency_cycles / g["clock_ghz"]
    bytes_in_flight = g["hbm_bw_gbs"] * 1e9 * latency_ns * 1e-9          # byte
    per_sm = bytes_in_flight / g["sms"]
    threads_needed = per_sm / bytes_per_thread_inflight
    return {
        "latency_ns": latency_ns,
        "bytes_in_flight_total": bytes_in_flight,
        "bytes_in_flight_per_sm": per_sm,
        "threads_needed_per_sm": threads_needed,
        "occupancy_needed": min(1.0, threads_needed / g["max_threads_per_sm"]),
        "feasible": threads_needed <= g["max_threads_per_sm"],
    }


def print_latency_hiding() -> None:
    print(f"\n[Latency hiding] latency {HBM_LATENCY_CYCLES} cycles (teaching assumption) -> ns = cycle / SM clock GHz, "
          f"Little's law: in-flight = BW x latency")
    print("  (B300 clock = maximum SM clock, measured. Bytes in flight are shown in KiB = 2^10 B)")
    print(f"  {'GPU':<5} {'GHz':>5} {'lat. ns':>8} {'in-flight (KiB, GPU)':>21} {'KiB/SM':>7} | "
          f"outstanding per thread 4 B / 16 B / 64 B -> occupancy needed")
    for key in ("B300", "A100", "H100", "B200"):
        r4 = latency_hiding(key, bytes_per_thread_inflight=4)
        r16 = latency_hiding(key, bytes_per_thread_inflight=16)
        r64 = latency_hiding(key, bytes_per_thread_inflight=64)
        def f(r):
            return f"{r['occupancy_needed']*100:4.0f}%" + ("" if r["feasible"] else "!")
        print(f"  {key:<5} {GPU_SPECS[key]['clock_ghz']:5.2f} {r16['latency_ns']:8.1f} "
              f"{r16['bytes_in_flight_total']/1024:21.1f} {r16['bytes_in_flight_per_sm']/1024:7.1f} | "
              f"{f(r4)} / {f(r16)} / {f(r64)}")
    print("  ('!' = even 2048 threads per SM are not enough -> use an asynchronous copy such as TMA or cp.async)")
    print("  -> Each generation raises BW x latency, so the bytes in flight per SM grow. TMA, cp.async, and deep pipelines became required after Hopper,")
    print("     because a thread cannot hold all of these bytes in its registers.")


# -----------------------------------------------------------------------------
# 8. Workload placement (vector add / RMSNorm / GEMV / GEMM)
# -----------------------------------------------------------------------------
def workload_ai(name: str, elem_bytes: float, n: int = 8192, m: int = 1) -> float:
    """Theoretical AI for each element size. HBM traffic is the minimum: each tensor is read or written once.
      vector add : 1 FLOP per element, traffic 2 reads + 1 write per element = 1/(3*e)
      RMSNorm    : 4 FLOP per element (x^2 multiply 1, running sum 1, x*rstd multiply 1, *w multiply 1). Traffic = read x + write y = 2e per element -> 4/(2e)
                   (rsqrt runs once per row, so it is ignored. w has D elements shared by every row, so it is ignored in traffic. It is not one read per row.)
      GEMV/GEMM  : 2*M*N*K / ((M*K + K*N + M*N) * e). GEMV uses M=1. A square GEMM uses M=N=K.
    """
    e = elem_bytes
    if name == "vector add":
        return 1.0 / (3 * e)
    if name == "RMSNorm":
        return 4.0 / (2 * e)
    if name == "GEMV (M=1)":
        return 2.0 * 1 * n * n / ((1 * n + n * n + 1 * n) * e)
    if name.startswith("GEMM batch M="):
        return 2.0 * m * n * n / ((m * n + n * n + m * n) * e)
    if name == "GEMM square":
        return 2.0 * n ** 3 / (3 * n * n * e)
    raise KeyError(name)


def print_placement_table() -> None:
    print("\n[Placement table] AI of each workload, and its region and theoretical ceiling on each GPU (BF16). MB = Memory-Bound, CB = Compute-Bound")
    e = 2  # BF16
    rows = [
        ("vector add", "vector add", {}),
        ("RMSNorm", "RMSNorm", {}),
        ("GEMV (M=1)", "GEMV (M=1)", {}),
        ("GEMM batch M=16", "GEMM batch M=16", {"m": 16}),
        ("GEMM batch M=256", "GEMM batch M=256", {"m": 256}),
        ("GEMM batch M=1024", "GEMM batch M=1024", {"m": 1024}),
        ("GEMM square N=8192", "GEMM square", {}),
    ]
    head = f"  {'workload':<20} {'AI FLOP/B':>9} | " + " | ".join(f"{k + ' ridge ' + format(ridge_point_for(k, 'bf16'), '.0f'):>22}"
                                                           for k in ("B300", "A100", "H100", "B200"))
    print(head)
    print("  " + "-" * (len(head) - 2))
    for label, name, kw in rows:
        ai = workload_ai(name, e, **kw)
        cells = []
        for k in ("B300", "A100", "H100", "B200"):
            g = GPU_SPECS[k]
            att, reg = roofline_attainable_tflops(ai, g["tflops"]["bf16"], g["hbm_bw_gbs"])
            cells.append(f"{('MB' if reg == 'Memory-Bound' else 'CB')} {att:8.1f} TFLOP/s ({att / g['tflops']['bf16'] * 100:3.0f}%)")
        print(f"  {label:<20} {ai:9.2f} | " + " | ".join(f"{c:>22}" for c in cells))
    print("  -> Key point: the AI of BF16 GEMV (batch 1) is about 1, so it can use less than 1% of the peak on any generation.")
    # BF16 (e=2) critical M*: same values as critical_batch below (matches the bf16 column of the table)
    m_star = {k: critical_batch(ridge_point_for(k, "bf16"), 2) for k in ("B300", "A100", "H100", "B200")}
    print("     Batch M must exceed the ridge point (critical M* = ridge·n/(n−2·ridge), BF16): "
          f"B300 {m_star['B300']}, A100 {m_star['A100']}, H100 {m_star['H100']}, B200 {m_star['B200']}")
    print("\n  [Critical batch M*] the smallest M at which weight-streaming GEMM (N=K=8192) becomes compute-bound (e = element size per precision)")
    print("  (AI limit as M grows to infinity = n/e. If the ridge is above this, the result is 'ridge unreachable')")
    print(f"  {'GPU':<5} " + " ".join(f"{p.upper() + '(e=' + str(eb) + ')':>15}" for p, eb in (("bf16", 2), ("fp8", 1), ("fp4", 0.5))))
    for k in ("B300", "A100", "H100", "B200"):
        cells = []
        for p, eb in (("bf16", 2), ("fp8", 1), ("fp4", 0.5)):
            tf = GPU_SPECS[k]["tflops"][p]
            if tf is None:
                cells.append(f"{'-':>15}")
                continue
            ridge = ridge_point_for(k, p)
            m = critical_batch(ridge, eb)
            cells.append(f"{'ridge unreachable':>15}" if m is None else f"{m:15d}")
        print(f"  {k:<5} " + " ".join(cells))
    print("  (fp4 is 0.5 B per element. The extra bytes of the block scale factor are ignored, so this is a lower bound.)")


def critical_batch(ridge: float, elem_bytes: float, n: int = 8192) -> Optional[int]:
    """Smallest M with workload AI(M) = 2*M*n*n / ((M*n + n*n + M*n)*e) >= ridge (binary search).
    Limit as M goes to infinity: divide top and bottom by M. AI = 2n^2 / ((2n + n^2/M)·e) -> 2n^2/(2n·e) = n/e (FLOP/B).
    So if ridge >= n/e, no M reaches it, and the function returns None.
    hi = 1<<20 is only the search limit. If no M up to that limit meets the condition, the function returns None.
    """
    bound = n / elem_bytes  # limit of AI as M goes to infinity (FLOP/B)
    if ridge >= bound:
        return None
    lo, hi = 1, 1 << 20
    while lo < hi:
        mid = (lo + hi) // 2
        ai = 2.0 * mid * n * n / ((2 * mid * n + n * n) * elem_bytes)
        if ai >= ridge:
            hi = mid
        else:
            lo = mid + 1
    ai_lo = 2.0 * lo * n * n / ((2 * lo * n + n * n) * elem_bytes)
    return lo if ai_lo >= ridge else None


# -----------------------------------------------------------------------------
# 9. Self-checks
# -----------------------------------------------------------------------------
def run_self_checks() -> None:
    # Roofline formula
    h100 = REFERENCE_GPUS[1]
    assert abs(h100.ridge_point - (989000.0 / 3350.0)) < 1e-6
    att_low, reg_low = roofline_attainable_tflops(1.0, h100.peak_bf16_tflops, h100.peak_hbm_bw_gbs)
    assert reg_low == "Memory-Bound" and abs(att_low - 3.35) < 1e-6
    att_hi, reg_hi = roofline_attainable_tflops(1000.0, h100.peak_bf16_tflops, h100.peak_hbm_bw_gbs)
    assert reg_hi == "Compute-Bound" and abs(att_hi - 989.0) < 1e-6

    # Spec table consistency: when precision drops, dense TFLOPS rises (when a value exists)
    for key, g in GPU_SPECS.items():
        t = g["tflops"]
        chain = [t[p] for p in ("tf32", "bf16", "fp8", "fp4") if t[p] is not None]
        assert chain == sorted(chain), f"{key}: precision ladder not monotonic"
    assert abs(ridge_point_for("A100", "bf16") - 312000.0 / 2039.0) < 1e-9
    assert 150 < ridge_point_for("A100", "bf16") < 155
    assert 290 < ridge_point_for("H100", "bf16") < 300
    assert 275 < ridge_point_for("B200", "bf16") < 285
    # B300: datasheet ridge 2250e3 / 8000 = 281.25 FLOP/B; measured ridge 1770.6e3 / 6720.7 = 263.5 FLOP/B
    assert abs(ridge_point_for("B300", "bf16") - 281.25) < 1e-9
    m = GPU_SPECS["B300"]["measured"]
    assert abs(m["bf16_tflops"] * 1000.0 / m["hbm_bw_gbs"] - 263.45) < 0.01
    assert abs(GPU_SPECS["B300"]["clock_ghz"] - 2.032) < 1e-9
    assert abs(latency_hiding("B300")["latency_ns"] - 600 / 2.032) < 1e-9

    # Theoretical AI values
    assert abs(workload_ai("vector add", 2) - 1.0 / 6.0) < 1e-12
    assert abs(workload_ai("RMSNorm", 2) - 1.0) < 1e-12
    assert 0.99 < workload_ai("GEMV (M=1)", 2) < 1.0
    assert abs(workload_ai("GEMM square", 2, n=8192) - 8192 / 3.0) < 1e-6  # 2n^3 / (3 n^2 * 2B) = n/3
    # GEMV, vector add, and RMSNorm are memory-bound on every GPU
    for key in GPU_SPECS:
        for nm in ("vector add", "RMSNorm", "GEMV (M=1)"):
            _, reg = roofline_attainable_tflops(workload_ai(nm, 2), GPU_SPECS[key]["tflops"]["bf16"], GPU_SPECS[key]["hbm_bw_gbs"])
            assert reg == "Memory-Bound", (key, nm)
        _, reg = roofline_attainable_tflops(workload_ai("GEMM square", 2), GPU_SPECS[key]["tflops"]["bf16"], GPU_SPECS[key]["hbm_bw_gbs"])
        assert reg == "Compute-Bound", key
    # The critical batch is close to the ridge (BF16 GEMV-batch AI ~= M)
    assert abs(critical_batch(ridge_point_for("H100", "bf16"), 2) - ridge_point_for("H100", "bf16")) < 25
    # Fixed critical M* values (same as the placement table bf16 column): ridge*n/(n-2*ridge), BF16
    assert critical_batch(ridge_point_for("A100", "bf16"), 2) == 159
    assert critical_batch(ridge_point_for("H100", "bf16"), 2) == 319
    assert critical_batch(ridge_point_for("B200", "bf16"), 2) == 302
    # Unreachable: for BF16 the AI limit as M grows to infinity is n/e = 8192/2 = 4096 FLOP/B, so ridge 10000 returns None
    assert critical_batch(10000.0, 2, n=8192) is None
    assert critical_batch(4096.0, 2, n=8192) is None      # If the ridge equals the limit, it is unreachable
    assert critical_batch(4000.0, 2, n=8192) == 170667    # Just below the limit, M* is finite (65536000/384 = 170666.7, rounded up)

    # Occupancy: compare with hand calculations
    #  A100, 256 threads/block, 32 reg/thread: thread limit 2048/256 = 8 blocks -> occupancy 100%
    o = occupancy("A100", 256, 32, 0)
    assert o["blocks_per_sm"] == 8 and abs(o["occupancy"] - 1.0) < 1e-12
    #  128 reg/thread: 128*32 = 4096 registers per warp -> block (8 warps) = 32768 -> 65536/32768 = 2 blocks -> 16/64 warps = 25%
    o = occupancy("A100", 256, 128, 0)
    assert o["blocks_per_sm"] == 2 and abs(o["occupancy"] - 0.25) < 1e-12 and o["limiter"] == "registers"
    #  H100, 48 KiB smem/block: (228*1024)//(49152+1024) = 4 blocks -> 32 warps = 50%, bottleneck is shared memory
    o = occupancy("H100", 256, 32, 48 * 1024)
    assert o["blocks_per_sm"] == 4 and abs(o["occupancy"] - 0.5) < 1e-12 and o["limiter"] == "shared memory"
    #  H100, 64 reg/thread + 48 KiB: 4 blocks from registers = 4 blocks from smem, a tie, so both are shown
    o = occupancy("H100", 256, 64, 48 * 1024)
    assert o["blocks_per_sm"] == 4 and o["limiter"] == "registers = shared memory"
    #  H100, 64 KiB smem/block: (233472)//(65536+1024) = 3 blocks -> 24 warps = 37.5%, shared memory is the only bottleneck
    o = occupancy("H100", 256, 32, 64 * 1024)
    assert o["blocks_per_sm"] == 3 and abs(o["occupancy"] - 0.375) < 1e-12 and o["limiter"] == "shared memory"
    #  Invalid launch: threads/block 1..1024, regs/thread 1..255, smem/block <= 232448 B (227 KiB)
    for bad in (occupancy("H100", 2048, 32, 0), occupancy("H100", 256, 256, 0),
                occupancy("H100", 256, 0, 0), occupancy("H100", 256, 32, 232449)):
        assert bad["blocks_per_sm"] == 0 and bad["limiter"] == "invalid launch"
    assert occupancy("H100", 256, 32, 232448)["blocks_per_sm"] == 1   # 227 KiB is a valid launch

    # Latency hiding: on H100, BW*latency = 3350e9 * (600/1.98) ns = 1,015,151.5 B (about 991 KiB), per SM about 7,690.5 B (about 7.5 KiB)
    r = latency_hiding("H100")
    assert abs(r["latency_ns"] - 600 / 1.98) < 1e-9
    assert abs(r["bytes_in_flight_total"] - 3350e9 * 600 / 1.98e9) < 1.0
    assert abs(r["bytes_in_flight_total"] - 1015151.5) < 0.1
    assert abs(r["bytes_in_flight_per_sm"] - 7690.5) < 0.1
    assert latency_hiding("B200")["bytes_in_flight_per_sm"] > latency_hiding("A100")["bytes_in_flight_per_sm"]


def main() -> None:
    if torch is not None and torch.cuda.is_available():
        spec, records = run_cuda_roofline_bench()
        print_roofline_table(spec, records)
        print_ascii_roofline_plot(spec, records)
    else:
        reason = "PyTorch not installed" if torch is None else "no CUDA GPU detected"
        print(f"[GPU path skipped] {reason} -> runs the analytical Roofline model for H100 / B200 / B300.")
        print("  (run_cuda_roofline_bench() ran and was verified on B300. No GPU is visible here, so the GPU path is skipped.)")
        print("  (analytical mode assumes: achieved = datasheet x 0.80 compute / 0.85 bandwidth. %DSpeak = achieved / datasheet peak)")
        print("  (B300 uses its measured roofs, x 1.0: 1770.6 TFLOP/s and 6720.7 GB/s. Its %DSpeak is still relative to the datasheet peak)")
        for ref_gpu in REFERENCE_GPUS[1:]:
            if "B300" in ref_gpu.name:
                m = GPU_SPECS["B300"]["measured"]
                measured_roofs = GPUHardwareSpec(f"{ref_gpu.name} [measured roofs]",
                                                 peak_bf16_tflops=m["bf16_tflops"], peak_hbm_bw_gbs=m["hbm_bw_gbs"])
                eff_spec, records = run_analytical_simulation(measured_roofs, bw_efficiency=1.0, compute_efficiency=1.0)
            else:
                eff_spec, records = run_analytical_simulation(ref_gpu)
            print_roofline_table(eff_spec, records, ds_spec=ref_gpu)
            if "B200" in ref_gpu.name:
                print_ascii_roofline_plot(eff_spec, records)

    print_generation_comparison()
    print_spec_table()
    print_occupancy_examples()
    print_latency_hiding()
    print_placement_table()
    run_self_checks()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
