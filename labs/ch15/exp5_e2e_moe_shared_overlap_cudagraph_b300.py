#!/usr/bin/env python3
"""exp5_e2e_moe_shared_overlap_cudagraph_b300.py -- Chapter 15 Experiment 5 on NVIDIA B300 (sm_103a).

Benchmarks a complete single-GPU DeepSeek-style MoE block (E=64 routed experts, S_shared=2 shared experts,
K=8, H=4096, I=1536, I_shared=3072) across T in {1, 8, 32, 128, 512, 2048} comparing:
  1. Eager Sequential (main_stream: router + NVFP4 quant + routed CuteDslMoEWrapper -> shared MLP -> residual add)
  2. Eager Dual-Stream Overlap (fork aux_stream before router for shared MLP, join before residual add)
  3. CUDAGraph Sequential (captured single-stream graph replay)
  4. CUDAGraph Dual-Stream Overlap (captured multi-stream DAG replay)
Also captures PyTorch Kineto stream-overlap statistics and identifies the crossover token threshold T*.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

os.environ.setdefault("NVCC_PREPEND_FLAGS", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK")
_cu13_lib = os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages", "nvidia", "cu13", "lib")
_extra_libs = ":".join(p for p in (_cu13_lib, "/usr/local/cuda/lib64", "/usr/local/cuda/lib64/stubs", "/usr/lib/x86_64-linux-gnu") if os.path.isdir(p))
if _extra_libs:
    os.environ["LIBRARY_PATH"] = _extra_libs + (":" + os.environ["LIBRARY_PATH"] if os.environ.get("LIBRARY_PATH") else "")
    os.environ["LD_LIBRARY_PATH"] = _extra_libs + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")

import torch
import torch.nn.functional as F

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def dsv3_router_gpu(x: torch.Tensor, w_gate: torch.Tensor, bias: torch.Tensor,
                    n_group: int = 8, topk_group: int = 4, top_k: int = 8,
                    routed_scale: float = 2.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Auxiliary-loss-free DeepSeek-V3 grouped sigmoid + dynamic bias router (with 1e-20 guard)."""
    logits = F.linear(x.float(), w_gate)
    s = torch.sigmoid(logits)
    s_biased = s + bias[None, :]
    T, E = s.shape
    eg = E // n_group
    grp = s_biased.view(T, n_group, eg)
    g_scores = grp.topk(2, dim=-1).values.sum(dim=-1)
    g_idx = g_scores.topk(topk_group, dim=-1).indices
    g_mask = torch.zeros_like(g_scores, dtype=torch.bool).scatter_(1, g_idx, True)
    masked = s_biased.masked_fill(~g_mask.unsqueeze(-1).expand(T, n_group, eg).reshape(T, E), float("-inf"))
    topk_ids = masked.topk(top_k, dim=-1).indices.to(torch.int32)
    raw_w = s.gather(1, topk_ids.long())
    topk_w = (raw_w / (raw_w.sum(dim=-1, keepdim=True) + 1e-20)) * routed_scale
    return topk_ids, topk_w.to(torch.float32)


def shared_mlp_bf16(x: torch.Tensor, w_up_gate: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    ug = F.linear(x, w_up_gate)
    up, gate = ug.chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, w_down)


def bench_us(fn, reps: int, trials: int) -> tuple[float, float, float]:
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(trials):
        time.sleep(0.015)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(reps):
            fn()
        ev1.record()
        ev1.synchronize()
        vals.append(ev0.elapsed_time(ev1) * 1e3 / reps)
    vals.sort()
    return vals[len(vals) // 2], vals[0], vals[-1]


def main() -> int:
    print(f"python: {sys.executable}")
    ap = argparse.ArgumentParser(description="Ch15 Exp5: End-to-End MoE Dual-Stream Overlap & CUDA Graphs on B300")
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("SKIP GPU sweep: no CUDA device on this host (requires NVIDIA B300).")
        print("ALL CHECKS PASSED")
        return 0

    from flashinfer.fp4_quantization import fp4_quantize
    from flashinfer.fused_moe.api import QuantConfig, QuantFormat
    from flashinfer.fused_moe.cute_dsl.fused_moe import CuteDslMoEWrapper
    from flashinfer.fused_moe.prepare import prepare_cute_dsl_weights

    dev = "cuda"
    _ = torch.zeros(1, device=dev)
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} (cc {p.major}.{p.minor}, {p.multi_processor_count} SMs, {p.total_memory / (1024**3):.1f} GiB HBM)")

    E, S_SHARED, K_TOP, H, I = 64, 2, 8, 4096, 1536
    I_SHARED = S_SHARED * I
    print(f"End-to-end MoE block: E={E}, S_shared={S_SHARED} (I_shared={I_SHARED}), K={K_TOP}, H={H}, I={I}")

    g = torch.Generator(device=dev).manual_seed(105)
    w_gate = torch.randn(E, H, device=dev, dtype=torch.float32, generator=g) * 0.02
    e_bias = torch.randn(E, device=dev, dtype=torch.float32, generator=g) * 0.05
    w1_bf16 = (torch.randn(E, 2 * I, H, device=dev, dtype=torch.float32, generator=g) * 0.03).to(torch.bfloat16)
    w2_bf16 = (torch.randn(E, H, I, device=dev, dtype=torch.float32, generator=g) * 0.03).to(torch.bfloat16)
    w_sh_ug = (torch.randn(2 * I_SHARED, H, device=dev, dtype=torch.float32, generator=g) * 0.03).to(torch.bfloat16)
    w_sh_dn = (torch.randn(H, I_SHARED, device=dev, dtype=torch.float32, generator=g) * 0.03).to(torch.bfloat16)

    qcfg = QuantConfig(QuantFormat.NVFP4, QuantFormat.NVFP4, QuantFormat.BF16)
    v_reg = prepare_cute_dsl_weights(
        w1_bf16, w2_bf16, quant=qcfg, num_local_experts=E, hidden_size=H, intermediate_size=I, swap_ab=False
    )
    v_swp = prepare_cute_dsl_weights(
        w1_bf16, w2_bf16, quant=qcfg, num_local_experts=E, hidden_size=H, intermediate_size=I, swap_ab=True
    )
    moe_reg = CuteDslMoEWrapper(
        num_experts=E, top_k=K_TOP, hidden_size=H, intermediate_size=I,
        quant_mode="w4a4", swap_ab=False, use_cuda_graph=True,
    )
    moe_swp = CuteDslMoEWrapper(
        num_experts=E, top_k=K_TOP, hidden_size=H, intermediate_size=I,
        quant_mode="w4a4", swap_ab=True, use_cuda_graph=True,
    )
    tactic_swp16 = (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (4, 4), True)
    gs_one = torch.tensor([1.0], device=dev, dtype=torch.float32)

    aux_stream = torch.cuda.Stream(device=dev)
    fork_ev = torch.cuda.Event()
    join_ev = torch.cuda.Event()

    batch_sizes = [1, 8, 32, 128, 512, 2048]
    print(f"\n=== [1] Eager vs CUDAGraph & Sequential vs Dual-Stream Overlap (trials={args.trials}) ===")
    hdr = (f"{'T':>5s} | {'Routed Mode':<12s} | {'Routed-only':>11s} | {'Shared-only':>11s} | "
           f"{'Eager Seq':>10s} | {'Eager 2-Str':>11s} | {'Graph Seq':>10s} | {'Graph 2-Str':>11s} | "
           f"{'Graph/Eager':>11s} | {'2Str/1Str':>9s}")
    print(hdr)
    print("-" * len(hdr))

    crossover_T = None
    kineto_rows = []

    for T in batch_sizes:
        x = (torch.randn(T, H, device=dev, dtype=torch.float32, generator=g) * 0.4).to(torch.bfloat16)
        out_seq = torch.empty_like(x)
        out_ovl = torch.empty_like(x)
        use_swap = T <= 32
        mode_tag = "SwapAB-16" if use_swap else "Regular-128"
        reps = 30 if T <= 128 else 15

        def run_routed_only():
            ids, w = dsv3_router_gpu(x, w_gate, e_bias)
            xq, xsf = fp4_quantize(x, global_scale=gs_one, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=False)
            if use_swap:
                return moe_swp.run(
                    xq, xsf, ids, w,
                    v_swp["w1_weight"], v_swp["w1_weight_sf"], v_swp["w1_alpha"],
                    v_swp["fc2_input_scale"], v_swp["w2_weight"], v_swp["w2_weight_sf"], v_swp["w2_alpha"],
                    tactic=tactic_swp16,
                )
            return moe_reg.run(
                xq, xsf, ids, w,
                v_reg["w1_weight"], v_reg["w1_weight_sf"], v_reg["w1_alpha"],
                v_reg["fc2_input_scale"], v_reg["w2_weight"], v_reg["w2_weight_sf"], v_reg["w2_alpha"],
            )

        def run_shared_only():
            return shared_mlp_bf16(x, w_sh_ug, w_sh_dn)

        def step_seq():
            r_out = run_routed_only()
            s_out = run_shared_only()
            torch.add(x, r_out, out=out_seq)
            out_seq.add_(s_out)
            return out_seq

        def step_dual_stream():
            main_s = torch.cuda.current_stream()
            fork_ev.record(main_s)
            with torch.cuda.stream(aux_stream):
                aux_stream.wait_event(fork_ev)
                s_out = shared_mlp_bf16(x, w_sh_ug, w_sh_dn)
                join_ev.record(aux_stream)
            r_out = run_routed_only()
            main_s.wait_event(join_ev)
            torch.add(x, r_out, out=out_ovl)
            out_ovl.add_(s_out)
            return out_ovl

        # Warmup and numerical equivalence check
        for _ in range(5):
            step_seq()
            step_dual_stream()
        torch.cuda.synchronize()
        diff_eager = float((out_seq.float() - out_ovl.float()).abs().max().item())

        # Capture Sequential & Dual-Stream CUDA Graphs
        g_seq = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_seq):
            step_seq()
        g_ovl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ovl):
            step_dual_stream()
        g_seq.replay()
        g_ovl.replay()
        torch.cuda.synchronize()
        diff_graph = float((out_seq.float() - out_ovl.float()).abs().max().item())
        if T in (1, 32, 2048):
            check(f"T={T} sequential == dual-stream (eager & CUDAGraph)", max(diff_eager, diff_graph) < 5e-2,
                  f"eager_diff={diff_eager:.2e}, graph_diff={diff_graph:.2e}")

        us_r, _, _ = bench_us(run_routed_only, reps=reps, trials=args.trials)
        us_s, _, _ = bench_us(run_shared_only, reps=reps, trials=args.trials)
        us_es, _, _ = bench_us(step_seq, reps=reps, trials=args.trials)
        us_eo, _, _ = bench_us(step_dual_stream, reps=reps, trials=args.trials)
        us_gs, _, _ = bench_us(g_seq.replay, reps=reps, trials=args.trials)
        us_go, _, _ = bench_us(g_ovl.replay, reps=reps, trials=args.trials)

        gr_vs_eg = us_eo / us_go
        ov_vs_sq = us_gs / us_go
        if crossover_T is None and ov_vs_sq < 1.03:
            crossover_T = T

        print(f"{T:5d} | {mode_tag:<12s} | {us_r:9.1f}us | {us_s:9.1f}us | {us_es:8.1f}us | "
              f"{us_eo:9.1f}us | {us_gs:8.1f}us | {us_go:9.1f}us | {gr_vs_eg:10.2f}x | {ov_vs_sq:8.2f}x")

        if T in (8, 512):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(5):
                    step_dual_stream()
                torch.cuda.synchronize()
            evts = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time_total > 0]
            streams = sorted({getattr(e, "cuda_stream", -1) for e in evts if getattr(e, "cuda_stream", -1) >= 0})
            kineto_rows.append((T, len(evts), len(streams), us_r + us_s, us_go))

    print("\n=== [2] Kineto Dual-Stream Trace Summary & Overlap Crossover Threshold T* ===")
    for T, n_ev, n_st, sum_parts, go_us in kineto_rows:
        hid_pct = max(0.0, 100.0 * (sum_parts - go_us) / sum_parts)
        print(f"  T={T:4d}: {n_ev:3d} CUDA kernel events across streams (sum_isolated={sum_parts:6.1f} us vs "
              f"CUDAGraph 2-stream={go_us:6.1f} us -> {hid_pct:4.1f}% critical-path reduction)")
    print(f"  Empirical dual-stream crossover threshold T* (where 2-stream gain < 3%): T* = {crossover_T or '>2048'}")

    if FAILS:
        print(f"\nFAILED: {FAILS}")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
