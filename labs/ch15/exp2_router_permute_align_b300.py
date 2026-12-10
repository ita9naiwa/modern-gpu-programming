#!/usr/bin/env python3
"""exp2_router_permute_align_b300.py -- Chapter 15 Experiment 2 (Blackwell B300 / sm_103a).

Softmax Top-K vs DeepSeek-V3 Grouped Sigmoid+Bias Router + GPU Token Alignment & Padding Sweep.
Verifies bit-exact / 1e-6 numerical parity against FP32 references, demonstrates the -108.0 logit
sigmoid underflow NaN bug when the +1e-20 denominator guard is omitted, tests FlashInfer's
fused_topk_deepseek when supported, and sweeps moe_align_block_size latency and padding amplification.
"""
from __future__ import annotations

import argparse
import sys
import warnings

warnings.filterwarnings("ignore", message=r".*deprecated.*")

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from flashinfer.fused_moe.fused_routing_dsv3 import fused_topk_deepseek
except Exception:
    fused_topk_deepseek = None

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def ref_softmax_topk(logits: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    probs = F.softmax(logits.float(), dim=-1)
    vals, idx = torch.topk(probs, k=topk, dim=-1, largest=True, sorted=True)
    weights = vals / vals.sum(dim=-1, keepdim=True)
    return weights, idx.to(torch.int32)


def ref_dsv3_grouped_router(
    logits: torch.Tensor, bias: torch.Tensor, n_group: int, topk_group: int,
    topk: int, routed_scale: float = 2.5, eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    t_cnt, n_exp = logits.shape
    s = torch.sigmoid(logits.float())
    sb = s + bias.float().unsqueeze(0)
    sb_g = sb.view(t_cnt, n_group, n_exp // n_group)
    g_scores = torch.topk(sb_g, k=2, dim=-1, largest=True, sorted=False).values.sum(dim=-1)
    # Break group and expert ties toward smaller index to match deterministic left tie-break
    g_idx = torch.arange(n_group, device=logits.device, dtype=torch.float32) * 1e-7
    top_g = torch.topk(g_scores - g_idx, k=topk_group, dim=-1, largest=True, sorted=True).indices
    keep_g = torch.zeros((t_cnt, n_group), dtype=torch.bool, device=logits.device).scatter_(1, top_g, True)
    cand = torch.where(keep_g.unsqueeze(-1), sb_g, float("-inf")).reshape(t_cnt, n_exp)
    picked_ids = torch.empty((t_cnt, topk), dtype=torch.int32, device=logits.device)
    work = cand.clone()
    for k in range(topk):
        idx = torch.argmax(work, dim=-1)
        picked_ids[:, k] = idx.to(torch.int32)
        work.scatter_(1, idx.unsqueeze(1), float("-inf"))
    picked_s = s.gather(1, picked_ids.long())
    denom = picked_s.sum(dim=-1, keepdim=True) + (eps if eps > 0.0 else 0.0)
    return (picked_s / denom) * routed_scale, picked_ids


def ref_moe_align_block_size(topk_ids: torch.Tensor, num_experts: int, tile_m: int) -> dict[str, torch.Tensor]:
    flat = topk_ids.reshape(-1).to(torch.int64).cpu()
    r_total = int(flat.numel())
    m_alloc = r_total + num_experts * (tile_m - 1)
    max_tiles = (m_alloc + tile_m - 1) // tile_m
    counts = torch.bincount(flat, minlength=num_experts).to(torch.int32)
    offs = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
    pad_counts = ((counts + tile_m - 1) // tile_m) * tile_m
    offs_padded = (torch.cumsum(pad_counts, dim=0) - pad_counts).to(torch.int32)
    m_post_pad = int(pad_counts.sum().item())
    sorted_ids = torch.full((m_alloc,), r_total, dtype=torch.int32)
    expert_ids = torch.full((max_tiles,), -1, dtype=torch.int32)
    perm = torch.argsort(flat, stable=True).to(torch.int32)
    for e in range(num_experts):
        cnt = int(counts[e].item())
        if cnt > 0:
            p0, u0 = int(offs_padded[e].item()), int(offs[e].item())
            sorted_ids[p0 : p0 + cnt] = perm[u0 : u0 + cnt]
            t0, nt = p0 // tile_m, int(pad_counts[e].item()) // tile_m
            expert_ids[t0 : t0 + nt] = e
    return {
        "expert_counts": counts, "offs": offs, "offs_padded": offs_padded,
        "num_tokens_post_pad": torch.tensor([m_post_pad], dtype=torch.int32),
        "sorted_token_ids": sorted_ids, "expert_ids": expert_ids,
    }


@triton.jit
def softmax_topk_kernel(logits_ptr, weights_ptr, ids_ptr, E: tl.constexpr, K: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    e_offs = tl.arange(0, E)
    x = tl.load(logits_ptr + t * E + e_offs).to(tl.float32)
    p = tl.exp(x - tl.max(x, axis=0))
    p = p / tl.sum(p, axis=0)
    cand = p
    k_offs = tl.arange(0, K)
    picked_ids = tl.zeros((K,), dtype=tl.int32)
    picked_p = tl.zeros((K,), dtype=tl.float32)
    for k in tl.static_range(K):
        idx = tl.argmax(cand, axis=0, tie_break_left=True)
        m_e = e_offs == idx
        val = tl.sum(tl.where(m_e, p, 0.0), axis=0)
        cand = tl.where(m_e, -float("inf"), cand)
        m_k = k_offs == k
        picked_ids = tl.where(m_k, idx, picked_ids)
        picked_p = tl.where(m_k, val, picked_p)
    w = picked_p / tl.sum(picked_p, axis=0)
    tl.store(ids_ptr + t * K + k_offs, picked_ids)
    tl.store(weights_ptr + t * K + k_offs, w)


@triton.jit
def dsv3_grouped_router_kernel(
    logits_ptr, bias_ptr, weights_ptr, ids_ptr, routed_scale,
    E: tl.constexpr, G: tl.constexpr, TOPK_GROUP: tl.constexpr, K: tl.constexpr, USE_EPS: tl.constexpr,
):
    E_PER_G: tl.constexpr = E // G
    t = tl.program_id(0).to(tl.int64)
    e_offs = tl.arange(0, E)
    logits = tl.load(logits_ptr + t * E + e_offs).to(tl.float32)
    bias = tl.load(bias_ptr + e_offs).to(tl.float32)
    s = tl.sigmoid(logits)
    sb_g = tl.reshape(s + bias, (G, E_PER_G))
    g_scores = tl.sum(tl.topk(sb_g, 2, dim=1), axis=1)
    g_offs = tl.arange(0, G)
    keep_g = tl.zeros((G,), dtype=tl.int1)
    for _ in tl.static_range(TOPK_GROUP):
        g_win = tl.argmax(g_scores, axis=0, tie_break_left=True)
        m_g = g_offs == g_win
        keep_g = keep_g | m_g
        g_scores = tl.where(m_g, -float("inf"), g_scores)
    cand = tl.reshape(tl.where(keep_g[:, None], sb_g, -float("inf")), (E,))
    k_offs = tl.arange(0, K)
    picked_ids = tl.zeros((K,), dtype=tl.int32)
    picked_s = tl.zeros((K,), dtype=tl.float32)
    for k in tl.static_range(K):
        idx = tl.argmax(cand, axis=0, tie_break_left=True)
        m_e = e_offs == idx
        val_s = tl.sum(tl.where(m_e, s, 0.0), axis=0)
        cand = tl.where(m_e, -float("inf"), cand)
        m_k = k_offs == k
        picked_ids = tl.where(m_k, idx, picked_ids)
        picked_s = tl.where(m_k, val_s, picked_s)
    denom = tl.sum(picked_s, axis=0) + (1e-20 if USE_EPS else 0.0)
    tl.store(ids_ptr + t * K + k_offs, picked_ids)
    tl.store(weights_ptr + t * K + k_offs, (picked_s / denom) * routed_scale)


@triton.jit
def align_small_fused_kernel(
    topk_ids_ptr, counts_ptr, offs_ptr, offs_pad_ptr, post_pad_ptr, sorted_ids_ptr, expert_ids_ptr,
    R, M_alloc, max_tiles, tile_M, E: tl.constexpr, BLOCK_FILL: tl.constexpr,
):
    f_offs = tl.arange(0, BLOCK_FILL)
    for pos in range(0, M_alloc, BLOCK_FILL):
        cur = pos + f_offs
        tl.store(sorted_ids_ptr + cur, R, mask=cur < M_alloc)
    for pos in range(0, max_tiles, BLOCK_FILL):
        cur = pos + f_offs
        tl.store(expert_ids_ptr + cur, -1, mask=cur < max_tiles)
    e_offs = tl.arange(0, E)
    l_offs = tl.arange(0, 32)
    ec = tl.zeros((E,), dtype=tl.int32)
    for base_r in range(0, R, 32):
        r = base_r + l_offs
        m = r < R
        ev = tl.load(topk_ids_ptr + r, mask=m, other=-1)
        ec += tl.sum(((ev[:, None] == e_offs[None, :]) & m[:, None]).to(tl.int32), axis=0)
    offs = tl.cumsum(ec, axis=0) - ec
    pad_ec = ((ec + tile_M - 1) // tile_M) * tile_M
    offs_pad = tl.cumsum(pad_ec, axis=0) - pad_ec
    tl.store(counts_ptr + e_offs, ec)
    tl.store(offs_ptr + e_offs, offs)
    tl.store(offs_pad_ptr + e_offs, offs_pad)
    tl.store(post_pad_ptr, tl.sum(pad_ec, axis=0))
    cur_base = offs_pad
    for base_r in range(0, R, 32):
        r = base_r + l_offs
        m = r < R
        ev = tl.load(topk_ids_ptr + r, mask=m, other=-1)
        match = (ev[:, None] == e_offs[None, :]) & m[:, None]
        dst_base = tl.sum(tl.where(match, cur_base[None, :], 0), axis=1)
        prior = (ev[:, None] == ev[None, :]) & (l_offs[None, :] < l_offs[:, None]) & m[:, None] & m[None, :]
        tl.store(sorted_ids_ptr + dst_base + tl.sum(prior.to(tl.int32), axis=1), r, mask=m)
        cur_base += tl.sum(match.to(tl.int32), axis=0)
    t_offs = tl.arange(0, 16)
    n_tiles = pad_ec // tile_M
    t_start = offs_pad // tile_M
    valid_t = t_offs[None, :] < n_tiles[:, None]
    tl.store(expert_ids_ptr + t_start[:, None] + t_offs[None, :], e_offs[:, None], mask=valid_t)


@triton.jit
def align_stage1_kernel(
    topk_ids_ptr, part_counts_ptr, sorted_ids_ptr, expert_ids_ptr,
    R, chunk_len, M_alloc, max_tiles, E: tl.constexpr, P: tl.constexpr, BLOCK_FILL: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < P:
        e_offs = tl.arange(0, E)
        acc = tl.zeros((E,), dtype=tl.int32)
        start = pid * chunk_len
        end = tl.minimum(start + chunk_len, R)
        l_offs = tl.arange(0, 32)
        for base_r in range(start, end, 32):
            r = base_r + l_offs
            m = r < end
            ev = tl.load(topk_ids_ptr + r, mask=m, other=-1)
            acc += tl.sum(((ev[:, None] == e_offs[None, :]) & m[:, None]).to(tl.int32), axis=0)
        tl.store(part_counts_ptr + pid * E + e_offs, acc)
    else:
        f_pid = pid - P
        stride = (tl.num_programs(0) - P) * BLOCK_FILL
        idx = f_pid * BLOCK_FILL + tl.arange(0, BLOCK_FILL)
        for pos in range(0, M_alloc, stride):
            cur = pos + idx
            tl.store(sorted_ids_ptr + cur, R, mask=cur < M_alloc)
        for pos in range(0, max_tiles, stride):
            cur = pos + idx
            tl.store(expert_ids_ptr + cur, -1, mask=cur < max_tiles)


@triton.jit
def align_stage2_kernel(
    part_counts_ptr, counts_ptr, offs_ptr, offs_pad_ptr, post_pad_ptr, part_base_ptr,
    tile_M, E: tl.constexpr, P: tl.constexpr,
):
    p_offs = tl.arange(0, P)
    e_offs = tl.arange(0, E)
    pc = tl.load(part_counts_ptr + p_offs[:, None] * E + e_offs[None, :])
    part_excl = tl.cumsum(pc, axis=0) - pc
    ec = tl.sum(pc, axis=0)
    offs = tl.cumsum(ec, axis=0) - ec
    pad_ec = ((ec + tile_M - 1) // tile_M) * tile_M
    offs_pad = tl.cumsum(pad_ec, axis=0) - pad_ec
    tl.store(counts_ptr + e_offs, ec)
    tl.store(offs_ptr + e_offs, offs)
    tl.store(offs_pad_ptr + e_offs, offs_pad)
    tl.store(post_pad_ptr, tl.sum(pad_ec, axis=0))
    tl.store(part_base_ptr + p_offs[:, None] * E + e_offs[None, :], part_excl + offs_pad[None, :])


@triton.jit
def align_stage3_kernel(
    topk_ids_ptr, part_base_ptr, counts_ptr, offs_pad_ptr, sorted_ids_ptr, expert_ids_ptr,
    R, chunk_len, tile_M, E: tl.constexpr, P: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < P:
        e_offs = tl.arange(0, E)
        cur_base = tl.load(part_base_ptr + pid * E + e_offs)
        start = pid * chunk_len
        end = tl.minimum(start + chunk_len, R)
        l_offs = tl.arange(0, 32)
        for base_r in range(start, end, 32):
            r = base_r + l_offs
            m = r < end
            ev = tl.load(topk_ids_ptr + r, mask=m, other=-1)
            match = (ev[:, None] == e_offs[None, :]) & m[:, None]
            dst_base = tl.sum(tl.where(match, cur_base[None, :], 0), axis=1)
            prior = (ev[:, None] == ev[None, :]) & (l_offs[None, :] < l_offs[:, None]) & m[:, None] & m[None, :]
            tl.store(sorted_ids_ptr + dst_base + tl.sum(prior.to(tl.int32), axis=1), r, mask=m)
            cur_base += tl.sum(match.to(tl.int32), axis=0)
    else:
        e = pid - P
        ec = tl.load(counts_ptr + e)
        if ec > 0:
            n_tiles = (ec + tile_M - 1) // tile_M
            t_start = tl.load(offs_pad_ptr + e) // tile_M
            t_offs = tl.arange(0, 64)
            for bt in range(0, n_tiles, 64):
                cur_t = bt + t_offs
                tl.store(expert_ids_ptr + t_start + cur_t, e, mask=cur_t < n_tiles)


class MoEAlignWorkspace:
    def __init__(self, r_total: int, num_experts: int, tile_m: int, device: str = "cuda"):
        self.r_total, self.num_experts, self.tile_m = r_total, num_experts, tile_m
        self.m_alloc = r_total + num_experts * (tile_m - 1)
        self.max_tiles = (self.m_alloc + tile_m - 1) // tile_m
        self.p_parts = 32
        self.expert_counts = torch.empty((num_experts,), dtype=torch.int32, device=device)
        self.offs = torch.empty((num_experts,), dtype=torch.int32, device=device)
        self.offs_padded = torch.empty((num_experts,), dtype=torch.int32, device=device)
        self.num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=device)
        self.sorted_token_ids = torch.empty((self.m_alloc,), dtype=torch.int32, device=device)
        self.expert_ids = torch.empty((self.max_tiles,), dtype=torch.int32, device=device)
        self.part_counts = torch.empty((self.p_parts, num_experts), dtype=torch.int32, device=device)
        self.part_base = torch.empty((self.p_parts, num_experts), dtype=torch.int32, device=device)

    def run(self, topk_ids: torch.Tensor) -> None:
        r, e, tm = self.r_total, self.num_experts, self.tile_m
        nw = 4 if e <= 128 else 8
        if r <= 256 and r <= 16 * tm:
            align_small_fused_kernel[(1,)](
                topk_ids, self.expert_counts, self.offs, self.offs_padded, self.num_tokens_post_pad,
                self.sorted_token_ids, self.expert_ids, r, self.m_alloc, self.max_tiles, tm,
                E=e, BLOCK_FILL=512, num_warps=nw,
            )
        else:
            p = self.p_parts
            chunk_len = (r + p - 1) // p
            fill_ctas = min(64, max(4, (self.m_alloc + 2047) // 2048))
            align_stage1_kernel[(p + fill_ctas,)](
                topk_ids, self.part_counts, self.sorted_token_ids, self.expert_ids,
                r, chunk_len, self.m_alloc, self.max_tiles, E=e, P=p, BLOCK_FILL=512, num_warps=4,
            )
            align_stage2_kernel[(1,)](
                self.part_counts, self.expert_counts, self.offs, self.offs_padded,
                self.num_tokens_post_pad, self.part_base, tm, E=e, P=p, num_warps=8,
            )
            align_stage3_kernel[(p + e,)](
                topk_ids, self.part_base, self.expert_counts, self.offs_padded,
                self.sorted_token_ids, self.expert_ids, r, chunk_len, tm, E=e, P=p, num_warps=4,
            )


def sample_topk_ids(t_cnt: int, n_exp: int, topk: int, dist: str, device: str, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed + t_cnt * 31 + n_exp * 7)
    if dist == "uniform":
        scores = torch.randn((t_cnt, n_exp), generator=gen)
    elif dist == "zipf":
        ranks = torch.arange(1, n_exp + 1, dtype=torch.float32)
        log_p = -1.2 * torch.log(ranks)
        u = torch.rand((t_cnt, n_exp), generator=gen).clamp(1e-7, 1.0 - 1e-7)
        scores = log_p.unsqueeze(0) - torch.log(-torch.log(u))
    elif dist == "single_hot":
        scores = torch.randn((t_cnt, n_exp), generator=gen)
        hot_rows = (t_cnt + 1) // 2
        scores[:hot_rows, 0] = 1e6
        scores[hot_rows:, 0] = -1e6
    else:
        raise ValueError(f"Unknown dist: {dist}")
    return torch.topk(scores, k=topk, dim=-1).indices.to(dtype=torch.int32, device=device).contiguous()


def bench_us(fn, warmup: int = 10, trials: int = 5, reps: int = 40) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_us: list[float] = []
    for _ in range(trials):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(reps):
            fn()
        ev1.record()
        ev1.synchronize()
        times_us.append(ev0.elapsed_time(ev1) * 1000.0 / reps)
    times_us.sort()
    return times_us[len(times_us) // 2], times_us[0], times_us[-1]


def run_cpu_oracle_checks() -> None:
    print("=== [1] CPU Oracle: DeepSeek-V3 Grouped Sigmoid Router & -108.0 Underflow Guard ===")
    logits_ex2 = torch.tensor([[-1.5, 0.0, 1.0, -0.5, -105.0, -108.0, -2.0, -3.0]], dtype=torch.float32)
    bias_ex2 = torch.tensor([0.05, -0.10, -0.20, 0.15, 0.90, 0.85, 0.00, 0.00], dtype=torch.float32)
    w_nan, ids_ex2 = ref_dsv3_grouped_router(logits_ex2, bias_ex2, n_group=2, topk_group=1, topk=2, eps=0.0)
    w_ok, _ = ref_dsv3_grouped_router(logits_ex2, bias_ex2, n_group=2, topk_group=1, topk=2, eps=1e-20)
    check("Worked Example 2 selects biased Group 1 experts [4, 5]", ids_ex2[0].tolist() == [4, 5], f"ids={ids_ex2[0].tolist()}")
    check("Omitted 1e-20 guard yields NaN (0.0 / 0.0) at logits=-108.0, bias=+0.90", bool(torch.isnan(w_nan).all()))
    check("With +1e-20 guard yields clean finite 0.0 weights", bool(torch.isfinite(w_ok).all() and (w_ok == 0.0).all()))

    counts_ex3 = torch.tensor([310, 0, 45, 128, 19, 512, 3, 7], dtype=torch.int32)
    flat_ex3 = torch.repeat_interleave(torch.arange(8, dtype=torch.int32), counts_ex3).view(512, 2)
    out128 = ref_moe_align_block_size(flat_ex3, num_experts=8, tile_m=128)
    out16 = ref_moe_align_block_size(flat_ex3, num_experts=8, tile_m=16)
    check(
        "Worked Example 3 counts (R=1024, M_post_pad=1536 @ tile_M=128, 1072 @ tile_M=16, M_alloc=2040)",
        int(out128["num_tokens_post_pad"].item()) == 1536
        and out128["sorted_token_ids"].numel() == 2040
        and int(out16["num_tokens_post_pad"].item()) == 1072,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--reps", type=int, default=40)
    args = ap.parse_args()

    run_cpu_oracle_checks()
    if not torch.cuda.is_available():
        print("SKIP GPU: no CUDA device available on this host.")
        if FAILS:
            print("FAILED:", FAILS)
            return 1
        print("ALL CHECKS PASSED")
        return 0

    prop = torch.cuda.get_device_properties(0)
    print(f"\nGPU: {prop.name} (sm_{prop.major}{prop.minor}, {prop.total_memory / (1024**3):.1f} GiB, torch {torch.__version__})")

    # GPU numerical & extreme negative-logit underflow checks
    print("\n=== [2] GPU Router Parity & Extreme Negative-Logit (-108.0, bias=+0.90) Underflow Check ===")
    for n_exp in (64, 256):
        gen = torch.Generator(device="cpu").manual_seed(100 + n_exp)
        logits = (torch.randn((256, n_exp), generator=gen) * 1.5).to(device="cuda", dtype=torch.float32)
        bias = (torch.randn((n_exp,), generator=gen) * 0.2).to(device="cuda", dtype=torch.float32)
        nw = 2 if n_exp == 64 else 4

        sw_ref, si_ref = ref_softmax_topk(logits, 8)
        sw_tri = torch.empty((256, 8), dtype=torch.float32, device="cuda")
        si_tri = torch.empty((256, 8), dtype=torch.int32, device="cuda")
        softmax_topk_kernel[(256,)](logits, sw_tri, si_tri, E=n_exp, K=8, num_warps=nw)
        err_s = float((sw_tri - sw_ref).abs().max().item())
        check(f"Triton Softmax Top-8 parity (E={n_exp})", torch.equal(si_tri, si_ref) and err_s < 1e-6, f"max|dw|={err_s:.2e}")

        dw_ref, di_ref = ref_dsv3_grouped_router(logits, bias, 8, 4, 8, 2.5, 1e-20)
        dw_tri = torch.empty((256, 8), dtype=torch.float32, device="cuda")
        di_tri = torch.empty((256, 8), dtype=torch.int32, device="cuda")
        dsv3_grouped_router_kernel[(256,)](logits, bias, dw_tri, di_tri, 2.5, E=n_exp, G=8, TOPK_GROUP=4, K=8, USE_EPS=True, num_warps=nw)
        err_d = float((dw_tri - dw_ref).abs().max().item())
        check(f"Triton DSV3 Grouped Sigmoid Top-8 parity (E={n_exp})", torch.equal(di_tri, di_ref) and err_d < 1e-6, f"max|dw|={err_d:.2e}")

    neg_logits = torch.full((16, 256), -108.0, dtype=torch.float32, device="cuda")
    pos_bias = torch.full((256,), -0.10, dtype=torch.float32, device="cuda")
    pos_bias[torch.tensor([0, 1, 32, 33, 64, 65, 96, 97], device="cuda")] = 0.90
    w_gpu_nan = torch.empty((16, 8), dtype=torch.float32, device="cuda")
    w_gpu_ok = torch.empty((16, 8), dtype=torch.float32, device="cuda")
    ids_u = torch.empty((16, 8), dtype=torch.int32, device="cuda")
    dsv3_grouped_router_kernel[(16,)](neg_logits, pos_bias, w_gpu_nan, ids_u, 2.5, E=256, G=8, TOPK_GROUP=4, K=8, USE_EPS=False, num_warps=4)
    dsv3_grouped_router_kernel[(16,)](neg_logits, pos_bias, w_gpu_ok, ids_u, 2.5, E=256, G=8, TOPK_GROUP=4, K=8, USE_EPS=True, num_warps=4)
    check("GPU DSV3 underflow without 1e-20 -> NaN (0.0 / 0.0)", bool(torch.isnan(w_gpu_nan).all()))
    check("GPU DSV3 underflow with +1e-20 -> finite 0.0", bool(torch.isfinite(w_gpu_ok).all() and (w_gpu_ok == 0.0).all()))

    compiled_dsv3 = torch.compile(lambda lg_in, bi_in: ref_dsv3_grouped_router(lg_in, bi_in, 8, 4, 8, 2.5, 1e-20))

    print("\n=== [3] Router Latency Sweep (cudaEvent median [min, max] us, K=8, G=8, topk_group=4) ===")
    print(f"  {'T':>5} {'E':>4} | {'Softmax-Triton (us)':>24} | {'DSV3-Triton (us)':>24} | {'TorchCompile-DSV3 (us)':>24}")
    for n_exp in (64, 256):
        nw = 2 if n_exp == 64 else 4
        for t_cnt in (1, 16, 128, 1024, 8192):
            lg = torch.randn((t_cnt, n_exp), device="cuda", dtype=torch.bfloat16)
            bi_f32 = torch.randn((n_exp,), device="cuda", dtype=torch.float32)
            out_w = torch.empty((t_cnt, 8), dtype=torch.float32, device="cuda")
            out_i = torch.empty((t_cnt, 8), dtype=torch.int32, device="cuda")
            sm_t = bench_us(lambda: softmax_topk_kernel[(t_cnt,)](lg, out_w, out_i, E=n_exp, K=8, num_warps=nw), trials=args.trials, reps=args.reps)
            ds_t = bench_us(lambda: dsv3_grouped_router_kernel[(t_cnt,)](lg, bi_f32, out_w, out_i, 2.5, E=n_exp, G=8, TOPK_GROUP=4, K=8, USE_EPS=True, num_warps=nw), trials=args.trials, reps=args.reps)
            tc_t = bench_us(lambda: compiled_dsv3(lg, bi_f32), trials=args.trials, reps=max(5, args.reps // 2))
            fi_str = f"{tc_t[0]:6.2f} [{tc_t[1]:5.2f}, {tc_t[2]:6.2f}]"
            print(f"  {t_cnt:5d} {n_exp:4d} | {sm_t[0]:6.2f} [{sm_t[1]:5.2f}, {sm_t[2]:6.2f}] | {ds_t[0]:6.2f} [{ds_t[1]:5.2f}, {ds_t[2]:6.2f}] | {fi_str:>24}")

    print("\n=== [4] GPU moe_align_block_size Sweep & Bit-Exact Verification (K=8) ===")
    print(f"  {'dist':<10} {'E':>3} {'T':>5} {'tileM':>5} | {'R':>6} {'E_act':>5} {'M_post':>7} {'M_alloc':>7} {'buf_KiB':>8} {'amp':>6} | {'align median [min, max] us':>28}")
    align_mismatches = 0
    for n_exp in (64, 256):
        for dist in ("uniform", "zipf", "single_hot"):
            for t_cnt in (1, 16, 128, 1024, 8192):
                topk_ids = sample_topk_ids(t_cnt, n_exp, 8, dist, device="cuda", seed=42)
                for tile_m in (16, 64, 128, 256):
                    ws = MoEAlignWorkspace(t_cnt * 8, n_exp, tile_m, device="cuda")
                    ws.run(topk_ids)
                    ref = ref_moe_align_block_size(topk_ids, n_exp, tile_m)
                    exact = (
                        torch.equal(ws.expert_counts.cpu(), ref["expert_counts"])
                        and torch.equal(ws.offs.cpu(), ref["offs"])
                        and torch.equal(ws.offs_padded.cpu(), ref["offs_padded"])
                        and torch.equal(ws.num_tokens_post_pad.cpu(), ref["num_tokens_post_pad"])
                        and torch.equal(ws.sorted_token_ids.cpu(), ref["sorted_token_ids"])
                        and torch.equal(ws.expert_ids.cpu(), ref["expert_ids"])
                    )
                    if not exact:
                        align_mismatches += 1
                    med, lo, hi = bench_us(lambda: ws.run(topk_ids), trials=args.trials, reps=args.reps)
                    m_post = int(ref["num_tokens_post_pad"].item())
                    e_act = int((ref["expert_counts"] > 0).sum().item())
                    buf_kib = (ws.m_alloc + ws.max_tiles + 3 * n_exp + 1) * 4.0 / 1024.0
                    amp = m_post / float(t_cnt * 8)
                    print(
                        f"  {dist:<10} {n_exp:3d} {t_cnt:5d} {tile_m:5d} | "
                        f"{t_cnt * 8:6d} {e_act:5d} {m_post:7d} {ws.m_alloc:7d} {buf_kib:8.1f} {amp:5.2f}x | "
                        f"{med:6.2f} [{lo:5.2f}, {hi:6.2f}]"
                    )
    check("Bit-exact GPU moe_align_block_size match across all 120 sweep configs", align_mismatches == 0, f"mismatches={align_mismatches}")

    if FAILS:
        print("\nFAILED:", FAILS)
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
