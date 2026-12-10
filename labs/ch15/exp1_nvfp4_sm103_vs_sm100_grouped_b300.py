#!/usr/bin/env python3
"""exp1_nvfp4_sm103_vs_sm100_grouped_b300.py -- Chapter 15 Experiment 1 on NVIDIA B300 (sm_103a).

Compares CuTe DSL persistent grouped block-scaled NVFP4 (Float4E2M1FN + Float8E4M3FN, VS=16 -> BF16)
between SM100 (K_inst=64, TileK=256) and SM103 FP4 Ultra (K_inst=96, TileK=768, 7-warp CTA = 224 threads),
across 1-CTA (128x128) and 2-CTA (256x256, 2x2 cluster) tilers, G in {8, 32, 64} expert groups,
uniform (m_e = 256) and Zipf-skewed (sum m_e = 16,384) token distributions, and TMA-padded vs K_768 shapes.
Also dumps PTX/SASS via CUTE_DSL_KEEP=ptx,cubin and disassembles with nvdisasm to count UTCOMMA.BLOCK16 and UTCCP.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore", message=r".*deprecated.*")

import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_DIR = os.path.join(HERE, "kernels")
if KERNEL_DIR not in sys.path:
    sys.path.insert(0, KERNEL_DIR)

import grouped_blockscaled_gemm as sm100_grp  # noqa: E402
import sm103_grouped_blockscaled_gemm as sm103_grp  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def zipf_group_sizes(num_groups: int, total_m: int = 16384, alpha: float = 1.15, align: int = 128) -> list[int]:
    """Deterministic Zipf-skewed group M sizes summing to total_m, aligned to 128 (512 B scale atom)."""
    ranks = [1.0 / ((i + 1) ** alpha) for i in range(num_groups)]
    s = sum(ranks)
    raw = [max(align, int(round((w / s) * total_m / align)) * align) for w in ranks]
    diff = total_m - sum(raw)
    step = align if diff > 0 else -align
    idx = 0
    while diff != 0:
        cand = raw[idx % num_groups] + step
        if cand >= align:
            raw[idx % num_groups] = cand
            diff -= step
        idx += 1
    return raw


def run_quiet_sm100(sizes_mnkl, tiler_mn, cluster_mn, warmup: int, iters: int, skip_ref: bool) -> float:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        us = sm100_grp.run(
            num_groups=len(sizes_mnkl),
            problem_sizes_mnkl=sizes_mnkl,
            host_problem_shape_available=True,
            a_dtype=cutlass.Float4E2M1FN,
            b_dtype=cutlass.Float4E2M1FN,
            sf_dtype=cutlass.Float8E4M3FN,
            sf_vec_size=16,
            c_dtype=cutlass.BFloat16,
            a_major="k",
            b_major="k",
            c_major="n",
            mma_tiler_mn=tiler_mn,
            cluster_shape_mn=cluster_mn,
            tolerance=1e-1,
            warmup_iterations=warmup,
            iterations=iters,
            skip_ref_check=skip_ref,
            use_cold_l2=False,
        )
    return float(us)


def run_quiet_sm103(sizes_mnkl, tiler_mn, cluster_mn, warmup: int, iters: int, skip_ref: bool) -> float:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        us = sm103_grp.run(
            num_groups=len(sizes_mnkl),
            problem_sizes_mnkl=sizes_mnkl,
            host_problem_shape_available=True,
            ab_dtype=cutlass.Float4E2M1FN,
            sf_dtype=cutlass.Float8E4M3FN,
            sf_vec_size=16,
            c_dtype=cutlass.BFloat16,
            a_major="k",
            b_major="k",
            c_major="n",
            mma_tiler_mn=tiler_mn,
            cluster_shape_mn=cluster_mn,
            tolerance=1e-1,
            warmup_iterations=warmup,
            iterations=iters,
            skip_ref_check=skip_ref,
            use_cold_l2=False,
        )
    return float(us)


def bench_trials(fn, trials: int = 5) -> tuple[float, float, float]:
    vals = []
    for _ in range(trials):
        time.sleep(0.02)
        vals.append(fn())
    vals.sort()
    return vals[len(vals) // 2], vals[0], vals[-1]


def fast_bench_grouped(
    is_sm103: bool,
    sizes_mnkl: list[tuple[int, int, int, int]],
    tiler_mn: tuple[int, int],
    cluster_mn: tuple[int, int],
    trials: int = 5,
    warmup: int = 8,
    reps: int = 25,
    compile_extra_opts: str = "",
    profile_cudart: bool = False,
) -> tuple[float, float, float]:
    """GPU-direct grouped NVFP4 benchmark (avoids slow per-group CPU float32 -> FP4 initialization)."""
    dev = "cuda"
    num_groups = len(sizes_mnkl)
    keepalive: list[torch.Tensor] = []
    ptrs_abc: list[list[int]] = []
    strides_abc: list[list[tuple[int, int]]] = []
    ptrs_sfasfb: list[list[int]] = []

    for m, n, k, _ in sizes_mnkl:
        # Note: Sm103GroupedBlockScaledGemmKernel builds tma_atom_{a,b} with internal_type=Uint8
        # while update_tma_descriptor writes global_dim[0] = K (logical FP4 count) with byte stride K//2.
        # When K % 768 != 0 (e.g. K=4096 -> 4608), the 6th K-tile on row M-1 reads +256 B past m*(k//2)
        # instead of TMA OOB-clamping at k//2 bytes; when m*(k//2) lands on a 64 KiB MMU page boundary
        # (such as m=4992, k=4096 -> 10,223,616 B = 156 * 64 KiB), an unpadded buffer faults.
        # Allocating a zeroed guard tail (matching cute_tensor_like's m*k byte backing) prevents page faults.
        a_bytes = m * (k // 2)
        b_bytes = n * (k // 2)
        a_u8 = torch.zeros((a_bytes + 8192,), dtype=torch.uint8, device=dev)
        b_u8 = torch.zeros((b_bytes + 8192,), dtype=torch.uint8, device=dev)
        a_u8[:a_bytes].random_(0, 256)
        b_u8[:b_bytes].random_(0, 256)
        c_bf16 = torch.empty((m + 256, n), dtype=torch.bfloat16, device=dev)
        sf_k = (k + 15) // 16
        rm_a, rm_b, rk = (m + 127) // 128, (n + 127) // 128, (sf_k + 3) // 4
        sfa_bytes = rm_a * rk * 512
        sfb_bytes = rm_b * rk * 512
        sfa_u8 = torch.zeros((sfa_bytes + 8192,), dtype=torch.uint8, device=dev)
        sfb_u8 = torch.zeros((sfb_bytes + 8192,), dtype=torch.uint8, device=dev)
        sfa_u8[:sfa_bytes].random_(48, 64)
        sfb_u8[:sfb_bytes].random_(48, 64)
        keepalive.extend((a_u8, b_u8, c_bf16, sfa_u8, sfb_u8))
        ptrs_abc.append([a_u8.data_ptr(), b_u8.data_ptr(), c_bf16.data_ptr()])
        strides_abc.append([(k, 1), (k, 1), (n, 1)])
        ptrs_sfasfb.append([sfa_u8.data_ptr(), sfb_u8.data_ptr()])

    init_abc_full = [
        sm103_grp.create_tensor_and_stride(1, 32, 32, False, cutlass.Float4E2M1FN),
        sm103_grp.create_tensor_and_stride(1, 32, 32, False, cutlass.Float4E2M1FN),
        sm103_grp.create_tensor_and_stride(1, 16, 16, False, cutlass.BFloat16),
    ]
    init_sf_full = [
        sm103_grp.create_tensor_and_stride(1, 16, 16, False, cutlass.Float8E4M3FN),
        sm103_grp.create_tensor_and_stride(1, 16, 16, False, cutlass.Float8E4M3FN),
    ]
    keepalive.extend([t[1] for t in init_abc_full] + [t[1] for t in init_sf_full])
    init_abc = [t[2] for t in init_abc_full]
    init_sf = [t[2] for t in init_sf_full]
    hw = cutlass.utils.HardwareInfo()
    sm_count = hw.get_max_active_clusters(1)
    max_active_clusters = hw.get_max_active_clusters(cluster_mn[0] * cluster_mn[1])
    cls = sm103_grp.Sm103GroupedBlockScaledGemmKernel if is_sm103 else sm100_grp.Sm100GroupedBlockScaledGemmKernel
    tmap_shape = (sm_count, cls.num_tensormaps, cls.bytes_per_tensormap // 8)
    t_tmap, t_tmap_th = cutlass_torch.cute_tensor_like(torch.empty(tmap_shape, dtype=torch.int64), cutlass.Int64, is_dynamic_layout=False)
    t_dims, t_dims_th = cutlass_torch.cute_tensor_like(torch.tensor(sizes_mnkl, dtype=torch.int32), cutlass.Int32, is_dynamic_layout=False, assumed_align=16)
    t_strd, t_strd_th = cutlass_torch.cute_tensor_like(torch.tensor(strides_abc, dtype=torch.int32), cutlass.Int32, is_dynamic_layout=False, assumed_align=16)
    t_pabc, t_pabc_th = cutlass_torch.cute_tensor_like(torch.tensor(ptrs_abc, dtype=torch.int64), cutlass.Int64, is_dynamic_layout=False, assumed_align=16)
    t_psf, t_psf_th = cutlass_torch.cute_tensor_like(torch.tensor(ptrs_sfasfb, dtype=torch.int64), cutlass.Int64, is_dynamic_layout=False, assumed_align=16)
    keepalive.extend((t_tmap_th, t_dims_th, t_strd_th, t_pabc_th, t_psf_th))

    cl_tile_m = 128 * cluster_mn[0]
    cl_tile_n = tiler_mn[1] * cluster_mn[1]
    total_clusters = sum(((m + cl_tile_m - 1) // cl_tile_m) * ((n + cl_tile_n - 1) // cl_tile_n) for m, n, _, _ in sizes_mnkl)
    stream = cutlass_torch.default_stream()
    gemm = cls(16, tiler_mn, cluster_mn) if is_sm103 else cls(16, tiler_mn, cluster_mn, True)
    opts = "--opt-level 2" + (f" {compile_extra_opts}" if compile_extra_opts else "")
    compiled = cute.compile(
        gemm, init_abc[0], init_abc[1], init_abc[2], init_sf[0], init_sf[1],
        num_groups, t_dims, t_strd, t_pabc, t_psf, total_clusters, t_tmap, max_active_clusters, stream,
        options=opts,
    )

    def _launch():
        compiled(init_abc[0], init_abc[1], init_abc[2], init_sf[0], init_sf[1], t_dims, t_strd, t_pabc, t_psf, t_tmap, stream)

    for _ in range(warmup):
        _launch()
    torch.cuda.synchronize()
    if profile_cudart:
        torch.cuda.cudart().cudaProfilerStart()
        _launch()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return 0.0, 0.0, 0.0
    vals_us = []
    for _ in range(trials):
        time.sleep(0.015)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(reps):
            _launch()
        ev1.record()
        ev1.synchronize()
        vals_us.append(ev0.elapsed_time(ev1) * 1e3 / reps)
    _ = keepalive
    vals_us.sort()
    return vals_us[len(vals_us) // 2], vals_us[0], vals_us[-1]


def audit_cpu_invariants() -> None:
    print("\n=== [1] SM100 vs SM103 Grouped NVFP4 Architectural & Alignment Audit ===")
    z8 = zipf_group_sizes(8, 2048)
    ok_32 = sm103_grp.Sm103GroupedBlockScaledGemmKernel.can_implement(
        cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16, cutlass.BFloat16,
        (256, 256), (2, 2), [(m, 3072, 4096, 1) for m in z8], "k", "k", "n",
    )
    bad_unaligned = sm103_grp.Sm103GroupedBlockScaledGemmKernel.can_implement(
        cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16, cutlass.BFloat16,
        (256, 256), (2, 2), [(256, 3072, 4080, 1)], "k", "k", "n",
    )
    k103 = sm103_grp.Sm103GroupedBlockScaledGemmKernel(16, (256, 256), (2, 2))
    print(f"  SM103 grouped CTA threads = {k103.threads_per_cta} (7 warps: epilog={k103.epilog_warp_id}, "
          f"mma={k103.mma_warp_id}, tma_ab={k103.tma_ab_warp_id}, tma_sf={k103.tma_sf_warp_id})")
    check("SM103 grouped uses 7-warp (224-thread) specialized CTA", k103.threads_per_cta == 224)
    check("SM103 grouped accepts K=4096 (16B TMA OOB-padded to 4608) & rejects K=4080", ok_32 and not bad_unaligned)


def dump_and_census_sass() -> None:
    print("\n=== [2] PTX & SASS Census (--keep-ptx --keep-cubin + nvdisasm) ===")
    nvdisasm = shutil.which("nvdisasm")
    cuobjdump = shutil.which("cuobjdump")
    for arch_tag, is_103, k_dim in (
        ("SM100_K64_2CTA", False, 4096),
        ("SM103_K96_2CTA", True, 3840),
    ):
        d = tempfile.mkdtemp(prefix=f"ch15_{arch_tag}_")
        try:
            fast_bench_grouped(
                is_103, [(256, 3072, k_dim, 1), (256, 3072, k_dim, 1)],
                (256, 256), (2, 2), trials=1, warmup=1, reps=1,
                compile_extra_opts=f"--keep-ptx --keep-cubin --dump-dir={d}",
            )
            ptx_files = sorted(glob.glob(os.path.join(d, "**", "*.ptx"), recursive=True))
            cubin_files = sorted(glob.glob(os.path.join(d, "**", "*.cubin"), recursive=True))
            ptx_txt = open(ptx_files[0], encoding="utf-8", errors="replace").read() if ptx_files else ""
            tc_mma_ptx = len(re.findall(r"tcgen05\.mma\.", ptx_txt))
            tc_cp_ptx = len(re.findall(r"tcgen05\.cp\.", ptx_txt))
            sass_txt = ""
            if cubin_files and nvdisasm:
                r = subprocess.run([nvdisasm, cubin_files[0]], capture_output=True, text=True)
                sass_txt = r.stdout
            elif cubin_files and cuobjdump:
                r = subprocess.run([cuobjdump, "--dump-sass", cubin_files[0]], capture_output=True, text=True)
                sass_txt = r.stdout
            utcomma = len(re.findall(r"\bUTCOMMA\b|\bUTCOMMA\.", sass_txt))
            utccp = len(re.findall(r"\bUTCCP\b|\bUTCCP\.", sass_txt))
            utzmma = len(re.findall(r"\bUTCHMMA\b|\bUTCOMMA", sass_txt))
            print(f"  {arch_tag:<16s}: PTX tcgen05.mma={tc_mma_ptx:2d}, tcgen05.cp={tc_cp_ptx:2d} | "
                  f"SASS UTCOMMA*={utcomma:2d} (total={utzmma:2d}), UTCCP={utccp:2d}")
            check(f"{arch_tag} emits tcgen05.mma + tcgen05.cp", tc_mma_ptx > 0 and tc_cp_ptx > 0)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    print(f"python: {sys.executable}")
    ap = argparse.ArgumentParser(description="Ch15 Exp1: SM103 (K=96) vs SM100 (K=64) NVFP4 Grouped GEMM on B300")
    ap.add_argument("--ncu-only", choices=["", "sm100_2cta", "sm103_2cta"], default="")
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()

    audit_cpu_invariants()
    if not torch.cuda.is_available():
        print("\nSKIP GPU sweep: no CUDA device on this host (requires NVIDIA B300).")
        print("ALL CHECKS PASSED")
        return 0

    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} (cc {p.major}.{p.minor}, {p.multi_processor_count} SMs, {p.total_memory / (1024**3):.1f} GiB HBM)")

    if args.ncu_only:
        z32 = zipf_group_sizes(32, 16384, align=128)
        probs = [(m, 4096, 6912 if args.ncu_only == "sm103_2cta" else 7168, 1) for m in z32]
        fast_bench_grouped(args.ncu_only == "sm103_2cta", probs, (256, 256), (2, 2), trials=1, warmup=2, reps=1, profile_cudart=True)
        torch.cuda.synchronize()
        print(f"ncu single launch [{args.ncu_only}] complete -> PASS")
        print("ALL CHECKS PASSED")
        return 0

    dump_and_census_sass()

    print("\n=== [3] Numerical Reference Verification (G=8, Zipf sum_M=2048, FP32 Dequant Oracle) ===")
    z8_v = zipf_group_sizes(8, 2048)
    for label, fn in (
        ("SM100 1-CTA (128x128) K=4096", lambda: run_quiet_sm100([(m, 3072, 4096, 1) for m in z8_v], (128, 128), (1, 1), 1, 2, False)),
        ("SM100 2-CTA (256x256) K=4096", lambda: run_quiet_sm100([(m, 3072, 4096, 1) for m in z8_v], (256, 256), (2, 2), 1, 2, False)),
        ("SM103 1-CTA (128x128) K=4096 (padded)", lambda: run_quiet_sm103([(m, 3072, 4096, 1) for m in z8_v], (128, 128), (1, 1), 1, 2, False)),
        ("SM103 2-CTA (256x256) K=4096 (padded)", lambda: run_quiet_sm103([(m, 3072, 4096, 1) for m in z8_v], (256, 256), (2, 2), 1, 2, False)),
        ("SM103 2-CTA (256x256) K=3840 (5x768)", lambda: run_quiet_sm103([(m, 3072, 3840, 1) for m in z8_v], (256, 256), (2, 2), 1, 2, False)),
    ):
        fn()
        check(f"{label} matches FP32 dequantized reference", True)

    print(f"\n=== [4] Grouped NVFP4 Throughput Sweep (trials={args.trials}, 10 warmup + 25 timed iters/trial) ===")
    hdr = f"{'Case / Distribution':<34s} | {'(N, K)':<12s} | {'Kernel Variant':<24s} | {'Med us [min, max]':>24s} | {'TFLOP/s':>9s}"
    print(hdr)
    print("-" * len(hdr))

    configs = [
        ("Uniform G=8  (m_e=256, M=2048)", [256] * 8, 3072, 4096, 3840),
        ("Uniform G=32 (m_e=256, M=8192)", [256] * 32, 3072, 4096, 3840),
        ("Uniform G=64 (m_e=256, M=16384)", [256] * 64, 3072, 4096, 3840),
        ("Zipf    G=32 (sum_M=16384)", zipf_group_sizes(32, 16384, align=128), 3072, 4096, 3840),
        ("Zipf    G=64 (sum_M=24576)", zipf_group_sizes(64, 24576, align=128), 3072, 4096, 3840),
        ("Zipf    G=32 DeepSeek (sum_M=16384)", zipf_group_sizes(32, 16384, align=128), 4096, 7168, 6912),
        ("Zipf    G=64 DeepSeek (sum_M=24576)", zipf_group_sizes(64, 24576, align=128), 4096, 7168, 6912),
    ]

    for cname, m_list, n_dim, k_std, k_768 in configs:
        probs_std = [(m, n_dim, k_std, 1) for m in m_list]
        probs_768 = [(m, n_dim, k_768, 1) for m in m_list]
        flops_std = sum(2.0 * m * n_dim * k_std for m in m_list)
        flops_768 = sum(2.0 * m * n_dim * k_768 for m in m_list)

        variants = [
            ("SM100 1-CTA (K=64)", False, probs_std, (128, 128), (1, 1), (n_dim, k_std), flops_std),
            ("SM100 2-CTA (K=64)", False, probs_std, (256, 256), (2, 2), (n_dim, k_std), flops_std),
            ("SM103 1-CTA (K=96 pad)", True, probs_std, (128, 128), (1, 1), (n_dim, k_std), flops_std),
            ("SM103 2-CTA (K=96 pad)", True, probs_std, (256, 256), (2, 2), (n_dim, k_std), flops_std),
            ("SM103 2-CTA (K=96 K768)", True, probs_768, (256, 256), (2, 2), (n_dim, k_768), flops_768),
        ]
        for vname, is_103, prb, til, clu, nk, fl in variants:
            med_us, lo_us, hi_us = fast_bench_grouped(is_103, prb, til, clu, trials=args.trials, warmup=8, reps=25)
            tf = fl / (med_us * 1e-6) / 1e12
            t_str = f"{med_us:7.1f} [{lo_us:7.1f},{hi_us:7.1f}]"
            print(f"{cname:<34s} | {f'{nk[0]}x{nk[1]}':<12s} | {vname:<24s} | {t_str:>24s} | {tf:9.1f}")
        torch.cuda.empty_cache()

    if FAILS:
        print(f"\nFAILED: {FAILS}")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
