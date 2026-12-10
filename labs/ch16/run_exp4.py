#!/usr/bin/env python3
"""Chapter 16 Experiment 4: Single-Layer GQA Transformer Decode on Blackwell B300 (SM103).

Compares four execution models on identical BF16 weights and KV caches across:
  - Llama-3.2-1B single layer (D=2048, H_q=32, H_kv=8, d_h=64, I=8192 -> 116.00 MiB BF16 weights < 126 MiB L2)
  - Llama-3.1-8B single layer (D=4096, H_q=32, H_kv=8, d_h=128, I=14336 -> 416.00 MiB BF16 weights > 126 MiB L2)
  - Batch sizes B in {1, 2, 4, 8, 16, 32, 64} and KV cache lengths S_kv in {512, 4096}

Backends:
  1. PyTorch Eager (discrete ATen/cuBLASLt/SDPA ops per step)
  2. `torch.compile(mode="reduce-overhead")` (TorchInductor + CUDA Graph replay)
  3. Explicit PyTorch/cuBLASLt CUDA Graph (single-graph capture of the full GQA layer)
  4. Persistent 148-CTA Single-Layer Megakernel (`libch16_layer_megakernel.so`, fine-grained 4-chunk `.release.gpu`/`.acquire.gpu` pipeline + `0x80000000u` sense-reversing barriers, also captured in a 1-node CUDA Graph!)
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SO_PATH = os.environ.get("CH16_MEGAKERNEL_SO", os.path.join(HERE, "build", "libch16_layer_megakernel.so"))


def load_megakernel_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(SO_PATH)
    argtypes = [ctypes.c_void_p] * 22 + [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_llama_1b_megakernel.argtypes = argtypes
    lib.launch_llama_1b_megakernel.restype = ctypes.c_int
    lib.launch_llama_8b_megakernel.argtypes = argtypes
    lib.launch_llama_8b_megakernel.restype = ctypes.c_int
    return lib


def apply_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-rotated RoPE matching `exp4_transformer_layer_megakernel_b300.cu` (`[B, H, D_H]`)."""
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


class GqaDecoderLayerRef(torch.nn.Module):
    def __init__(self, D: int, H_q: int, H_kv: int, d_h: int, I: int, S_max: int):
        super().__init__()
        self.D = D
        self.H_q = H_q
        self.H_kv = H_kv
        self.d_h = d_h
        self.I = I
        self.S_max = S_max
        self.q_dim = H_q * d_h
        self.kv_dim = H_kv * d_h

        torch.manual_seed(20261209)
        scale = 0.02
        self.rms1_w = torch.ones((D,), device="cuda", dtype=torch.bfloat16)
        self.rms2_w = torch.ones((D,), device="cuda", dtype=torch.bfloat16)
        self.w_qkv = (torch.randn((self.q_dim + 2 * self.kv_dim, D), device="cuda", dtype=torch.bfloat16) * scale).contiguous()
        self.w_o = (torch.randn((D, self.q_dim), device="cuda", dtype=torch.bfloat16) * scale).contiguous()
        self.w_gate = (torch.randn((I, D), device="cuda", dtype=torch.bfloat16) * scale).contiguous()
        self.w_up = (torch.randn((I, D), device="cuda", dtype=torch.bfloat16) * scale).contiguous()
        self.w_down = (torch.randn((D, I), device="cuda", dtype=torch.bfloat16) * scale).contiguous()
        self.w_gate_up = torch.cat([self.w_gate, self.w_up], dim=0).contiguous()

        inv_freq = 10000.0 ** (-2.0 * torch.arange(0, d_h // 2, device="cuda", dtype=torch.float32) / float(d_h))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward_step(
        self,
        x_in: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        S_kv: int,
        cos_pos: torch.Tensor,
        sin_pos: torch.Tensor,
    ) -> torch.Tensor:
        B = x_in.shape[0]
        # Stage 1: RMSNorm1
        x_f = x_in.float()
        inv_rms1 = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        x_norm1 = (x_f * inv_rms1).to(torch.bfloat16) * self.rms1_w

        # Stage 2: QKV + RoPE + KV append
        qkv = F.linear(x_norm1, self.w_qkv)
        q = qkv[:, : self.q_dim].view(B, self.H_q, self.d_h).float()
        k_new = qkv[:, self.q_dim : self.q_dim + self.kv_dim].view(B, self.H_kv, self.d_h).float()
        v_new = qkv[:, self.q_dim + self.kv_dim :].view(B, self.H_kv, self.d_h)

        q = apply_rope_half(q, cos_pos, sin_pos).to(torch.bfloat16)
        k_rot = apply_rope_half(k_new, cos_pos, sin_pos).to(torch.bfloat16)
        k_cache[:B, S_kv - 1].copy_(k_rot)
        v_cache[:B, S_kv - 1].copy_(v_new)

        # Stage 3: GQA Decode Attention via PyTorch SDPA (`enable_gqa=True`)
        q_sdpa = q.unsqueeze(2)  # [B, H_q, 1, d_h]
        k_sdpa = k_cache[:B, :S_kv].transpose(1, 2)  # [B, H_kv, S_kv, d_h]
        v_sdpa = v_cache[:B, :S_kv].transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, enable_gqa=True)
        attn_flat = attn_out.squeeze(2).reshape(B, self.q_dim)

        # Stage 4: O-Proj + Residual + RMSNorm2
        x_mid = x_in + F.linear(attn_flat, self.w_o)
        xm_f = x_mid.float()
        inv_rms2 = torch.rsqrt(xm_f.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        x_norm2 = (xm_f * inv_rms2).to(torch.bfloat16) * self.rms2_w

        # Stage 5 & 6: Gate+Up + SwiGLU + Down-Proj + Residual
        gu = F.linear(x_norm2, self.w_gate_up)
        gate, up = gu.chunk(2, dim=-1)
        mlp_act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        out = x_mid + F.linear(mlp_act, self.w_down)
        return out


def fp32_oracle_step(
    layer: GqaDecoderLayerRef,
    x_in: torch.Tensor,
    k_cache_orig: torch.Tensor,
    v_cache_orig: torch.Tensor,
    S_kv: int,
) -> torch.Tensor:
    B = x_in.shape[0]
    pos = S_kv - 1
    freqs = float(pos) * layer.inv_freq
    cos_pos = torch.cos(freqs).view(1, 1, -1)
    sin_pos = torch.sin(freqs).view(1, 1, -1)

    kc = k_cache_orig[:B].clone()
    vc = v_cache_orig[:B].clone()

    xf = x_in.float()
    x_norm1 = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * layer.rms1_w.float()
    qkv = x_norm1 @ layer.w_qkv.float().T
    q = qkv[:, : layer.q_dim].view(B, layer.H_q, layer.d_h)
    k_new = qkv[:, layer.q_dim : layer.q_dim + layer.kv_dim].view(B, layer.H_kv, layer.d_h)
    v_new = qkv[:, layer.q_dim + layer.kv_dim :].view(B, layer.H_kv, layer.d_h)
    q = apply_rope_half(q, cos_pos, sin_pos)
    k_rot = apply_rope_half(k_new, cos_pos, sin_pos).to(torch.bfloat16)
    kc[:, S_kv - 1] = k_rot
    vc[:, S_kv - 1] = v_new.to(torch.bfloat16)

    gqa_group = layer.H_q // layer.H_kv
    k_rep = kc[:, :S_kv].float().repeat_interleave(gqa_group, dim=2)  # [B, S_kv, H_q, d_h]
    v_rep = vc[:, :S_kv].float().repeat_interleave(gqa_group, dim=2)
    scores = torch.einsum("bhd,bshd->bhs", q, k_rep) / math.sqrt(layer.d_h)
    probs = torch.softmax(scores, dim=-1)
    attn = torch.einsum("bhs,bshd->bhd", probs, v_rep).reshape(B, layer.q_dim)

    x_mid = xf + attn @ layer.w_o.float().T
    x_norm2 = x_mid * torch.rsqrt(x_mid.pow(2).mean(-1, keepdim=True) + 1e-5) * layer.rms2_w.float()
    gate = x_norm2 @ layer.w_gate.float().T
    up = x_norm2 @ layer.w_up.float().T
    mlp_act = F.silu(gate) * up
    return x_mid + mlp_act @ layer.w_down.float().T


def bench_us(fn, warmup: int = 20, iters: int = 60, flush_l2_buf: torch.Tensor | None = None) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if flush_l2_buf is not None:
            flush_l2_buf.zero_()
        ev0[i].record()
        fn()
        ev1[i].record()
    torch.cuda.synchronize()
    times = sorted(e0.elapsed_time(e1) * 1000.0 for e0, e1 in zip(ev0, ev1))
    return times[iters // 2], times[min(iters - 1, int(0.99 * iters))]


def run_model_sweep(
    lib: ctypes.CDLL,
    model_name: str,
    D: int,
    H_q: int,
    H_kv: int,
    d_h: int,
    I: int,
    is_8b: bool,
):
    S_max = 4096
    max_B = 64
    layer = GqaDecoderLayerRef(D, H_q, H_kv, d_h, I, S_max)
    c_fn = lib.launch_llama_8b_megakernel if is_8b else lib.launch_llama_1b_megakernel

    # Allocate max-sized KV cache and Megakernel scratchpads once
    k_cache_init = (torch.randn((max_B, S_max, H_kv, d_h), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    v_cache_init = (torch.randn((max_B, S_max, H_kv, d_h), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    k_cache = k_cache_init.clone()
    v_cache = v_cache_init.clone()

    q_dim = H_q * d_h
    split_kv = 8
    ws_xnorm = torch.zeros((max_B, D), device="cuda", dtype=torch.float32)
    ws_q = torch.zeros((max_B, q_dim), device="cuda", dtype=torch.float32)
    ws_m = torch.zeros((max_B, H_q, split_kv), device="cuda", dtype=torch.float32)
    ws_l = torch.zeros((max_B, H_q, split_kv), device="cuda", dtype=torch.float32)
    ws_o = torch.zeros((max_B, H_q, split_kv, d_h), device="cuda", dtype=torch.float32)
    ws_attn_out = torch.zeros((max_B, q_dim), device="cuda", dtype=torch.float32)
    ws_xmid = torch.zeros((max_B, D), device="cuda", dtype=torch.float32)
    ws_mlp_act = torch.zeros((max_B, I), device="cuda", dtype=torch.float32)
    ws_down_part = torch.zeros((4, max_B, D), device="cuda", dtype=torch.float32)
    bar_words = torch.zeros((16,), device="cuda", dtype=torch.int32)
    chunk_ctrs = torch.zeros((16,), device="cuda", dtype=torch.int32)
    d_epoch = torch.zeros((4,), device="cuda", dtype=torch.int32)

    # Flush buffer (256 MiB > 126 MiB B300 L2) so single-layer measurements reflect realistic cold HBM weight streaming!
    flush_buf = torch.empty((256 * 1024 * 1024,), device="cuda", dtype=torch.uint8)

    weight_bytes = 2 * (D * (q_dim + 2 * H_kv * d_h) + q_dim * D + 3 * D * I + 2 * D)
    print(f"\n=== {model_name} Single-Layer GQA Decode (BF16 weights = {weight_bytes / (1024**2):.2f} MiB) ===")

    # Numerical verification against FP32 oracle at B=4, S_kv=512
    x_test = (torch.randn((4, D), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    out_mk = torch.zeros_like(x_test)
    k_cache[:4].copy_(k_cache_init[:4])
    v_cache[:4].copy_(v_cache_init[:4])
    bar_words.zero_()
    chunk_ctrs.zero_()
    d_epoch.zero_()
    rc = c_fn(
        x_test.data_ptr(), layer.rms1_w.data_ptr(), layer.w_qkv.data_ptr(), layer.w_o.data_ptr(),
        layer.rms2_w.data_ptr(), layer.w_gate.data_ptr(), layer.w_up.data_ptr(), layer.w_down.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(),
        ws_xnorm.data_ptr(), ws_q.data_ptr(), ws_m.data_ptr(), ws_l.data_ptr(), ws_o.data_ptr(),
        ws_attn_out.data_ptr(), ws_xmid.data_ptr(), ws_mlp_act.data_ptr(), ws_down_part.data_ptr(),
        bar_words.data_ptr(), chunk_ctrs.data_ptr(), out_mk.data_ptr(),
        4, 512, S_max, d_epoch.data_ptr(), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
    )
    torch.cuda.synchronize()
    assert rc == 0, f"Megakernel launch failed: rc={rc}"
    ref_fp32 = fp32_oracle_step(layer, x_test, k_cache_init, v_cache_init, 512)
    ref_bf16 = ref_fp32.to(torch.bfloat16)
    max_err = (out_mk.float() - ref_fp32).abs().max().item()
    mean_err = (out_mk.float() - ref_fp32).abs().mean().item()
    max_bf16_ulp_diff = (out_mk.float() - ref_bf16.float()).abs().max().item()
    rel_err = max_err / max(1.0, ref_fp32.abs().max().item())
    ok = (rel_err < 1e-2) and (max_err <= max_bf16_ulp_diff + 5e-3)
    print(f"  [Verify {model_name} B=4, S_kv=512 vs FP32 Oracle] max_abs_err = {max_err:.6f}, mean_abs_err = {mean_err:.6f}, rel_err = {rel_err:.6f} (vs BF16-rounded = {max_bf16_ulp_diff:.6f}) ({'PASS' if ok else 'FAIL'})")
    assert ok, f"Max/rel error {max_err}/{rel_err} exceeded BF16 1-ULP tolerance!"

    torch._dynamo.config.recompile_limit = 32
    compiled_fn = torch.compile(layer.forward_step, dynamic=False)

    for S_kv in (512, 4096):
        pos = S_kv - 1
        freqs = float(pos) * layer.inv_freq
        cos_pos = torch.cos(freqs).view(1, 1, -1).contiguous()
        sin_pos = torch.sin(freqs).view(1, 1, -1).contiguous()
        print(f"\n  --- Context S_kv = {S_kv} (Cold-L2 HBM weight streaming per layer) ---")
        print(f"  {'Batch':<6} | {'Eager(us)':>10} {'Inductor+CG(us)':>16} {'ExplicitCG(us)':>15} {'Megakernel(us)':>15} | {'MK BW(GB/s)':>12} {'MK vs CG':>9}")

        batch_list = [1, 2, 4, 8, 16, 32, 64] if S_kv == 512 else [1, 4, 16, 64]
        for B in batch_list:
            x_b = (torch.randn((B, D), device="cuda", dtype=torch.bfloat16) * 0.2).contiguous()
            out_b = torch.empty_like(x_b)
            kv_bytes = 2 * 2 * B * S_kv * H_kv * d_h
            total_hbm_bytes = weight_bytes + kv_bytes + 4 * B * D

            # 1. PyTorch Eager
            eag_med, _ = bench_us(
                lambda: layer.forward_step(x_b, k_cache, v_cache, S_kv, cos_pos, sin_pos),
                warmup=8, iters=30, flush_l2_buf=flush_buf,
            )

            # 2. TorchInductor + Explicit CUDA Graph over compiled step
            for _ in range(3):
                compiled_fn(x_b, k_cache, v_cache, S_kv, cos_pos, sin_pos)
            torch.cuda.synchronize()
            g_ind = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ind):
                _ = compiled_fn(x_b, k_cache, v_cache, S_kv, cos_pos, sin_pos)
            ind_med, _ = bench_us(lambda: g_ind.replay(), warmup=15, iters=50, flush_l2_buf=flush_buf)

            # 3. Explicit cuBLASLt/SDPA CUDA Graph
            for _ in range(5):
                layer.forward_step(x_b, k_cache, v_cache, S_kv, cos_pos, sin_pos)
            torch.cuda.synchronize()
            g_exp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_exp):
                _ = layer.forward_step(x_b, k_cache, v_cache, S_kv, cos_pos, sin_pos)
            cg_med, _ = bench_us(lambda: g_exp.replay(), warmup=15, iters=50, flush_l2_buf=flush_buf)

            # 4. Persistent 148-CTA Megakernel (captured as a 1-node CUDA Graph!)
            bar_words.zero_()
            chunk_ctrs.zero_()
            d_epoch.zero_()
            s_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

            def launch_mk():
                c_fn(
                    x_b.data_ptr(), layer.rms1_w.data_ptr(), layer.w_qkv.data_ptr(), layer.w_o.data_ptr(),
                    layer.rms2_w.data_ptr(), layer.w_gate.data_ptr(), layer.w_up.data_ptr(), layer.w_down.data_ptr(),
                    k_cache.data_ptr(), v_cache.data_ptr(),
                    ws_xnorm.data_ptr(), ws_q.data_ptr(), ws_m.data_ptr(), ws_l.data_ptr(), ws_o.data_ptr(),
                    ws_attn_out.data_ptr(), ws_xmid.data_ptr(), ws_mlp_act.data_ptr(), ws_down_part.data_ptr(),
                    bar_words.data_ptr(), chunk_ctrs.data_ptr(), out_b.data_ptr(),
                    B, S_kv, S_max, d_epoch.data_ptr(), s_ptr,
                )

            for _ in range(5):
                launch_mk()
            torch.cuda.synchronize()
            g_mk = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_mk):
                s_cap = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
                c_fn(
                    x_b.data_ptr(), layer.rms1_w.data_ptr(), layer.w_qkv.data_ptr(), layer.w_o.data_ptr(),
                    layer.rms2_w.data_ptr(), layer.w_gate.data_ptr(), layer.w_up.data_ptr(), layer.w_down.data_ptr(),
                    k_cache.data_ptr(), v_cache.data_ptr(),
                    ws_xnorm.data_ptr(), ws_q.data_ptr(), ws_m.data_ptr(), ws_l.data_ptr(), ws_o.data_ptr(),
                    ws_attn_out.data_ptr(), ws_xmid.data_ptr(), ws_mlp_act.data_ptr(), ws_down_part.data_ptr(),
                    bar_words.data_ptr(), chunk_ctrs.data_ptr(), out_b.data_ptr(),
                    B, S_kv, S_max, d_epoch.data_ptr(), s_cap,
                )
            mk_med, _ = bench_us(lambda: g_mk.replay(), warmup=15, iters=50, flush_l2_buf=flush_buf)
            best_cg = min(ind_med, cg_med)
            mk_bw_gbs = (total_hbm_bytes / (mk_med * 1e-6)) / 1e9
            print(f"  B={B:<4d} | {eag_med:10.2f} {ind_med:16.2f} {cg_med:15.2f} {mk_med:15.2f} | {mk_bw_gbs:12.1f} {best_cg / mk_med:8.2f}x")


def main():
    prop = torch.cuda.get_device_properties(0)
    print(f"=== Chapter 16 Experiment 4: Single-Layer Transformer Megakernel on {prop.name} ({prop.multi_processor_count} SMs) ===")
    lib = load_megakernel_lib()
    run_model_sweep(lib, "Llama-3.2-1B", 2048, 32, 8, 64, 8192, is_8b=False)
    run_model_sweep(lib, "Llama-3.1-8B", 4096, 32, 8, 128, 14336, is_8b=True)
    print("\nEXP4_MEGAKERNEL_SUCCESS")


if __name__ == "__main__":
    main()
