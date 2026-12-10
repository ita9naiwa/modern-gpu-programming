#!/usr/bin/env python3
"""exp_p2_cute_py_kernels_b300.py -- Chapter 15 Phase 2 CuTe Python Kernels on NVIDIA B300 (sm_103a).

Implements and benchmarks the three Chapter 15 kernels ported to CuTe Python (nvidia-cutlass-dsl 4.9.0):
  1. dsv3_grouped_router_kernel   (Listing 1, Section 2.2)
  2. align_small_fused_kernel     (Listing 2, Section 3.3)
  3. fused_swiglu_nvfp4_quant_swizzle_kernel (Listing 6, Section 7.1)

Verifies bit-exact / FP32-oracle parity against the Chapter 15 references and measures B300 latency
and effective HBM bandwidth on the exact shapes from exp2_router_align.log and exp4_swiglu_quant.log.
"""
from __future__ import annotations

import math
import sys
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import cutlass
import cutlass.cute as cute
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def bench_cuda_event(fn, warmup: int = 20, iters: int = 80, trials: int = 5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / iters)
    times.sort()
    return times[len(times) // 2], times[0], times[-1]


# ==============================================================================
# Kernel 1: DeepSeek-V3 Grouped Sigmoid + Dynamic Bias Router (CuTe Python)
# ==============================================================================
@cute.kernel
def dsv3_grouped_router_kernel(
    gLogits: cute.Tensor,
    gBias: cute.Tensor,
    gWeights: cute.Tensor,
    gIds: cute.Tensor,
    routed_scale: cutlass.Float32,
    E: cutlass.Constexpr[int],
    G: cutlass.Constexpr[int],
    TOPK_GROUP: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    USE_EPS: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    t, _, _ = cute.arch.block_idx()
    t64 = cutlass.Int64(t)
    E_PER_G: cutlass.Constexpr[int] = E // G

    smem = cmem.SmemAllocator()
    s_aff = smem.allocate_tensor(cutlass.Float32, cute.make_layout((E,)), 16)
    s_biased = smem.allocate_tensor(cutlass.Float32, cute.make_layout((E,)), 16)
    s_gscore = smem.allocate_tensor(cutlass.Float32, cute.make_layout((G,)), 16)
    s_keep = smem.allocate_tensor(cutlass.Int32, cute.make_layout((G,)), 16)

    # 1. All E threads compute unbiased sigmoid affinity and biased score
    logit = cutlass.Float32(gLogits[t64, tid])
    b = cutlass.Float32(gBias[tid])
    s = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-logit))
    s_aff[tid] = s
    s_biased[tid] = s + b
    cute.arch.sync_threads()

    # 2. First G threads compute each group's top-2 biased score sum
    if tid < G:
        base = tid * E_PER_G
        m1 = cutlass.Float32(-1e30)
        m2 = cutlass.Float32(-1e30)
        for j in cutlass.range_constexpr(E_PER_G):
            v = s_biased[base + j]
            if v > m1:
                m2 = m1
                m1 = v
            elif v > m2:
                m2 = v
        s_gscore[tid] = m1 + m2
        s_keep[tid] = cutlass.Int32(0)
    cute.arch.sync_threads()

    # 3. Thread 0 selects TOPK_GROUP groups, then top-K experts (unbiased gather)
    if tid == 0:
        for _ in cutlass.range_constexpr(TOPK_GROUP):
            best_g = cutlass.Int32(0)
            best_v = cutlass.Float32(-1e30)
            for g in cutlass.range_constexpr(G):
                vg = s_gscore[g]
                if vg > best_v:
                    best_v = vg
                    best_g = cutlass.Int32(g)
            s_keep[best_g] = cutlass.Int32(1)
            s_gscore[best_g] = cutlass.Float32(-1e30)

        denom = cutlass.Float32(1e-20) if USE_EPS != 0 else cutlass.Float32(0.0)
        picked_s = cute.make_rmem_tensor(cute.make_layout((K,)), cutlass.Float32)
        for k in cutlass.range_constexpr(K):
            best_e = cutlass.Int32(0)
            best_v = cutlass.Float32(-1e30)
            for e in cutlass.range_constexpr(E):
                g_idx = e // E_PER_G
                if s_keep[g_idx] != 0:
                    ve = s_biased[e]
                    if ve > best_v:
                        best_v = ve
                        best_e = cutlass.Int32(e)
            s_biased[best_e] = cutlass.Float32(-1e30)
            val_s = s_aff[best_e]
            gIds[t64, k] = best_e
            picked_s[k] = val_s
            denom = denom + val_s

        for k in cutlass.range_constexpr(K):
            gWeights[t64, k] = (picked_s[k] / denom) * routed_scale


@cute.jit
def launch_dsv3_router(
    gLogits: cute.Tensor,
    gBias: cute.Tensor,
    gWeights: cute.Tensor,
    gIds: cute.Tensor,
    routed_scale: cutlass.Float32,
    T: cutlass.Int32,
    E: cutlass.Constexpr[int],
    G: cutlass.Constexpr[int],
    TOPK_GROUP: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    USE_EPS: cutlass.Constexpr[int],
):
    dsv3_grouped_router_kernel(
        gLogits, gBias, gWeights, gIds, routed_scale, E, G, TOPK_GROUP, K, USE_EPS
    ).launch(grid=(T, 1, 1), block=(E, 1, 1))


# ==============================================================================
# Kernel 2: Single-CTA GPU moe_align_block_size Fast Path (CuTe Python)
# ==============================================================================
@cute.kernel
def align_small_fused_kernel(
    gTopkIds: cute.Tensor,
    gCounts: cute.Tensor,
    gOffs: cute.Tensor,
    gOffsPad: cute.Tensor,
    gPostPad: cute.Tensor,
    gSortedIds: cute.Tensor,
    gExpertIds: cute.Tensor,
    R: cutlass.Int32,
    M_alloc: cutlass.Int32,
    max_tiles: cutlass.Int32,
    tile_M: cutlass.Int32,
    E: cutlass.Constexpr[int],
    BLOCK_THREADS: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    smem = cmem.SmemAllocator()
    s_counts = smem.allocate_tensor(cutlass.Int32, cute.make_layout((E,)), 16)
    s_offs_pad = smem.allocate_tensor(cutlass.Int32, cute.make_layout((E,)), 16)
    s_cursor = smem.allocate_tensor(cutlass.Int32, cute.make_layout((E,)), 16)

    # 1. Sentinel-fill sorted_ids with R and expert_ids with -1; zero histogram
    pos = tid
    while pos < M_alloc:
        gSortedIds[pos] = R
        pos = pos + BLOCK_THREADS
    pos = tid
    while pos < max_tiles:
        gExpertIds[pos] = cutlass.Int32(-1)
        pos = pos + BLOCK_THREADS
    if tid < E:
        s_counts[tid] = cutlass.Int32(0)
    cute.arch.sync_threads()

    # 2. Parallel histogram over valid routed tokens [0..R)
    r = tid
    while r < R:
        ev = gTopkIds[r]
        if ev >= 0 and ev < E:
            cute.arch.atomic_add(s_counts.iterator + ev, cutlass.Int32(1))
        r = r + BLOCK_THREADS
    cute.arch.sync_threads()

    # 3. Exclusive prefix sums for raw offsets and tile-aligned offsets (m_e=0 -> 0 tiles)
    if tid == 0:
        run = cutlass.Int32(0)
        run_pad = cutlass.Int32(0)
        for e in cutlass.range_constexpr(E):
            c = s_counts[e]
            gCounts[e] = c
            gOffs[e] = run
            run = run + c
            pad_c = ((c + tile_M - cutlass.Int32(1)) // tile_M) * tile_M
            s_offs_pad[e] = run_pad
            gOffsPad[e] = run_pad
            s_cursor[e] = run_pad
            run_pad = run_pad + pad_c
        gPostPad[0] = run_pad  # device-only M_post_pad (no host sync)
    cute.arch.sync_threads()

    # 4. Fill expert_ids per tile in parallel and scatter sorted_ids in ascending r order
    if tid < E:
        c = s_counts[tid]
        n_tiles = (c + tile_M - cutlass.Int32(1)) // tile_M
        t0 = s_offs_pad[tid] // tile_M
        j = cutlass.Int32(0)
        while j < n_tiles:
            gExpertIds[t0 + j] = tid
            j = j + cutlass.Int32(1)
    if tid == 0:
        r0 = cutlass.Int32(0)
        while r0 < R:
            ev = gTopkIds[r0]
            if ev >= 0 and ev < E:
                dst = s_cursor[ev]
                gSortedIds[dst] = r0
                s_cursor[ev] = dst + cutlass.Int32(1)
            r0 = r0 + cutlass.Int32(1)


@cute.jit
def launch_align_small(
    gTopkIds: cute.Tensor,
    gCounts: cute.Tensor,
    gOffs: cute.Tensor,
    gOffsPad: cute.Tensor,
    gPostPad: cute.Tensor,
    gSortedIds: cute.Tensor,
    gExpertIds: cute.Tensor,
    R: cutlass.Int32,
    M_alloc: cutlass.Int32,
    max_tiles: cutlass.Int32,
    tile_M: cutlass.Int32,
    E: cutlass.Constexpr[int],
):
    align_small_fused_kernel(
        gTopkIds, gCounts, gOffs, gOffsPad, gPostPad, gSortedIds, gExpertIds,
        R, M_alloc, max_tiles, tile_M, E, 128,
    ).launch(grid=(1, 1, 1), block=(128, 1, 1))


# ==============================================================================
# Kernel 3: Fused SwiGLU + NVFP4 Quantization + SWIZZLE_32_4_4 (CuTe Python)
# ==============================================================================
@cute.jit
def _round_e2m1_nibble(val: cutlass.Float32) -> cutlass.Uint8:
    sign = cutlass.Uint8(8) if val < cutlass.Float32(0.0) else cutlass.Uint8(0)
    a = cute.math.absf(val)
    c = cutlass.Uint8(7)
    if a <= cutlass.Float32(0.25):
        c = cutlass.Uint8(0)
    elif a < cutlass.Float32(0.75):
        c = cutlass.Uint8(1)
    elif a <= cutlass.Float32(1.25):
        c = cutlass.Uint8(2)
    elif a < cutlass.Float32(1.75):
        c = cutlass.Uint8(3)
    elif a <= cutlass.Float32(2.50):
        c = cutlass.Uint8(4)
    elif a < cutlass.Float32(3.50):
        c = cutlass.Uint8(5)
    elif a <= cutlass.Float32(5.00):
        c = cutlass.Uint8(6)
    return c | sign


@cute.kernel
def fused_swiglu_nvfp4_quant_swizzle_kernel(
    gFc1: cute.Tensor,
    gOutFp4: cute.Tensor,
    gOutSf: cute.Tensor,
    gSEnc: cute.Tensor,
    R_valid: cutlass.Int32,
    M_pad: cutlass.Int32,
    I: cutlass.Constexpr[int],
    BLOCK_BLK: cutlass.Constexpr[int],
    rk_blocks: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    row_i, blk_tile, _ = cute.arch.block_idx()
    blk = blk_tile * BLOCK_BLK + tid
    num_blks: cutlass.Constexpr[int] = I // 16

    if row_i < M_pad and blk < num_blks:
        row = cutlass.Int64(row_i)
        swz_off = (
            (((row // cutlass.Int64(128)) * cutlass.Int64(rk_blocks) + cutlass.Int64(blk // 4))
             * cutlass.Int64(32) + (row % cutlass.Int64(32)))
            * cutlass.Int64(4) + ((row % cutlass.Int64(128)) // cutlass.Int64(32))
        ) * cutlass.Int64(4) + cutlass.Int64(blk % 4)

        if row_i < R_valid:
            s_enc = cutlass.Float32(gSEnc[0])
            r_act = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Float32)
            amax = cutlass.Float32(0.0)
            col0 = cutlass.Int64(blk * 16)
            for j in cutlass.range_constexpr(16):
                up = cutlass.Float32(gFc1[row, col0 + cutlass.Int64(j)])
                gt = cutlass.Float32(gFc1[row, cutlass.Int64(I) + col0 + cutlass.Int64(j)])
                sig = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-gt))
                act = (gt * sig) * up
                r_act[j] = act
                aa = cute.math.absf(act)
                if aa > amax:
                    amax = aa

            sf_fp32 = (amax / cutlass.Float32(6.0)) * s_enc
            if sf_fp32 > cutlass.Float32(448.0):
                sf_fp32 = cutlass.Float32(448.0)
            sf_e4m3 = cutlass.Float8E4M3FN(sf_fp32)
            real_scale = cutlass.Float32(sf_e4m3) / s_enc
            inv_scale = cutlass.Float32(1.0) / real_scale if real_scale > cutlass.Float32(0.0) else cutlass.Float32(0.0)

            out_col0 = cutlass.Int64(blk * 8)
            for p in cutlass.range_constexpr(8):
                q_e = _round_e2m1_nibble(r_act[2 * p] * inv_scale)
                q_o = _round_e2m1_nibble(r_act[2 * p + 1] * inv_scale)
                gOutFp4[row, out_col0 + cutlass.Int64(p)] = q_e | (q_o << cutlass.Uint8(4))
            gOutSf[swz_off] = sf_e4m3
        else:
            out_col0 = cutlass.Int64(blk * 8)
            for p in cutlass.range_constexpr(8):
                gOutFp4[row, out_col0 + cutlass.Int64(p)] = cutlass.Uint8(0)
            gOutSf[swz_off] = cutlass.Float8E4M3FN(0.0)


@cute.jit
def launch_fused_swiglu_nvfp4(
    gFc1: cute.Tensor,
    gOutFp4: cute.Tensor,
    gOutSf: cute.Tensor,
    gSEnc: cute.Tensor,
    R_valid: cutlass.Int32,
    M_pad: cutlass.Int32,
    I: cutlass.Constexpr[int],
    BLOCK_BLK: cutlass.Constexpr[int],
    rk_blocks: cutlass.Constexpr[int],
):
    grid_y = (I // 16 + BLOCK_BLK - 1) // BLOCK_BLK
    fused_swiglu_nvfp4_quant_swizzle_kernel(
        gFc1, gOutFp4, gOutSf, gSEnc, R_valid, M_pad, I, BLOCK_BLK, rk_blocks
    ).launch(grid=(M_pad, grid_y, 1), block=(BLOCK_BLK, 1, 1))


# ==============================================================================
# Reference Oracles & Main Verification / Benchmark Harness
# ==============================================================================
def ref_dsv3_router(logits: torch.Tensor, bias: torch.Tensor, G: int, topk_g: int, K: int, scale: float, use_eps: bool):
    T, E = logits.shape
    s = torch.sigmoid(logits.float())
    sb = (s + bias.float().unsqueeze(0)).view(T, G, E // G)
    g_scores = sb.topk(2, dim=-1).values.sum(dim=-1)
    top_g = g_scores.topk(topk_g, dim=-1).indices
    mask = torch.zeros((T, G), dtype=torch.bool, device=logits.device)
    mask.scatter_(1, top_g, True)
    cand = torch.where(mask.unsqueeze(-1), sb, torch.full_like(sb, -float("inf"))).view(T, E)
    ids = cand.topk(K, dim=-1).indices.to(torch.int32)
    picked_s = s.gather(1, ids.long())
    denom = picked_s.sum(dim=-1, keepdim=True) + (1e-20 if use_eps else 0.0)
    w = (picked_s / denom) * scale
    return w, ids


def ref_align_cpu(topk_ids: list[int], E: int, tile_M: int):
    R = len(topk_ids)
    M_alloc = R + E * (tile_M - 1)
    max_tiles = (M_alloc + tile_M - 1) // tile_M
    counts = [0] * E
    for e in topk_ids:
        counts[e] += 1
    offs, offs_pad = [], []
    r_run = p_run = 0
    for c in counts:
        offs.append(r_run)
        r_run += c
        offs_pad.append(p_run)
        p_run += ((c + tile_M - 1) // tile_M) * tile_M
    sorted_ids = [R] * M_alloc
    expert_ids = [-1] * max_tiles
    cur = list(offs_pad)
    for r_idx, e in enumerate(topk_ids):
        sorted_ids[cur[e]] = r_idx
        cur[e] += 1
    for e, c in enumerate(counts):
        t0 = offs_pad[e] // tile_M
        nt = (c + tile_M - 1) // tile_M
        for j in range(nt):
            expert_ids[t0 + j] = e
    return counts, offs, offs_pad, p_run, sorted_ids, expert_ids


def ref_swiglu_nvfp4_fp32(fc1: torch.Tensor, R_valid: int, M_pad: int, s_enc: float):
    I = fc1.shape[1] // 2
    up = fc1[:R_valid, :I].float()
    gt = fc1[:R_valid, I:].float()
    act = F.silu(gt) * up
    act_b = act.view(R_valid, I // 16, 16)
    amax = act_b.abs().amax(dim=-1)
    sf_fp32 = torch.clamp((amax / 6.0) * s_enc, max=448.0)
    sf_e4m3 = sf_fp32.to(torch.float8_e4m3fn)
    real_scale = sf_e4m3.float() / s_enc
    inv_scale = torch.where(real_scale > 0.0, 1.0 / real_scale, torch.zeros_like(real_scale))
    scaled = act_b * inv_scale.unsqueeze(-1)
    # E2M1 round-to-nearest-even
    a = scaled.abs()
    sign = torch.where(scaled < 0.0, 8, 0).to(torch.uint8)
    c = torch.where(a <= 0.25, 0,
        torch.where(a < 0.75, 1,
        torch.where(a <= 1.25, 2,
        torch.where(a < 1.75, 3,
        torch.where(a <= 2.50, 4,
        torch.where(a < 3.50, 5,
        torch.where(a <= 5.00, 6, 7))))))).to(torch.uint8)
    nib = (c | sign).view(R_valid, I // 2, 2)
    packed_valid = nib[..., 0] | (nib[..., 1] << 4)
    out_fp4 = torch.zeros((M_pad, I // 2), dtype=torch.uint8, device=fc1.device)
    out_fp4[:R_valid] = packed_valid
    # Pack scales into 512 B SWIZZLE_32_4_4
    sf_full = torch.zeros((M_pad, I // 16), dtype=torch.float8_e4m3fn, device=fc1.device)
    sf_full[:R_valid] = sf_e4m3
    rm, rk = (M_pad + 127) // 128, (I // 16 + 3) // 4
    u8 = sf_full.view(torch.uint8)
    if rm * 128 != M_pad or rk * 4 != (I // 16):
        u8 = F.pad(u8, (0, rk * 4 - (I // 16), 0, rm * 128 - M_pad), value=0)
    out_sf = u8.view(rm, 4, 32, rk, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(-1).view(torch.float8_e4m3fn)
    return out_fp4, out_sf


def main() -> None:
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1024**3):.1f} GiB)")
    print(f"torch: {torch.__version__}, cutlass-dsl: {cutlass.__version__}")
    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # [1] Kernel 1: CuTe Python DSV3 Grouped Sigmoid Router
    # ------------------------------------------------------------------
    print("\n=== [1] CuTe Python DSV3 Grouped Sigmoid Router (Parity & B300 Latency) ===")
    for E in (64, 256):
        logits = torch.randn((128, E), device="cuda", dtype=torch.float32)
        bias = torch.randn((E,), device="cuda", dtype=torch.float32) * 0.25
        w_out = torch.empty((128, 8), device="cuda", dtype=torch.float32)
        id_out = torch.empty((128, 8), device="cuda", dtype=torch.int32)
        compiled = cute.compile(
            launch_dsv3_router,
            from_dlpack(logits), from_dlpack(bias), from_dlpack(w_out), from_dlpack(id_out),
            cutlass.Float32(2.5), cutlass.Int32(128), E, 8, 4, 8, 1,
            options="--enable-tvm-ffi",
        )
        compiled(logits, bias, w_out, id_out, 2.5, 128)
        torch.cuda.synchronize()
        w_ref, id_ref = ref_dsv3_router(logits, bias, 8, 4, 8, 2.5, True)
        max_dw = (w_out - w_ref).abs().max().item()
        ids_ok = torch.equal(id_out, id_ref)
        check(f"CuTe Py DSV3 Router parity (E={E})", ids_ok and max_dw < 1e-6, f"ids_eq={ids_ok}, max|dw|={max_dw:.2e}")

    # Underflow -108.0 check
    l_uf = torch.full((4, 64), -108.0, device="cuda", dtype=torch.float32)
    b_uf = torch.full((64,), 0.90, device="cuda", dtype=torch.float32)
    w_uf = torch.empty((4, 8), device="cuda", dtype=torch.float32)
    i_uf = torch.empty((4, 8), device="cuda", dtype=torch.int32)
    c_noeps = cute.compile(
        launch_dsv3_router,
        from_dlpack(l_uf), from_dlpack(b_uf), from_dlpack(w_uf), from_dlpack(i_uf),
        cutlass.Float32(2.5), cutlass.Int32(4), 64, 8, 4, 8, 0,
        options="--enable-tvm-ffi",
    )
    c_noeps(l_uf, b_uf, w_uf, i_uf, 2.5, 4)
    torch.cuda.synchronize()
    check("CuTe Py DSV3 underflow without 1e-20 -> NaN", torch.isnan(w_uf).all().item())
    c_eps = cute.compile(
        launch_dsv3_router,
        from_dlpack(l_uf), from_dlpack(b_uf), from_dlpack(w_uf), from_dlpack(i_uf),
        cutlass.Float32(2.5), cutlass.Int32(4), 64, 8, 4, 8, 1,
        options="--enable-tvm-ffi",
    )
    c_eps(l_uf, b_uf, w_uf, i_uf, 2.5, 4)
    torch.cuda.synchronize()
    check("CuTe Py DSV3 underflow with +1e-20 -> finite 0.0", torch.isfinite(w_uf).all().item() and (w_uf == 0.0).all().item())

    print("  Router Latency Sweep (cudaEvent median [min, max] us, K=8, G=8, topk_group=4):")
    print("      T    E |     DSV3-CuTePy (us)")
    for E in (64, 256):
        l_max = torch.randn((8192, E), device="cuda", dtype=torch.float32)
        b_e = torch.randn((E,), device="cuda", dtype=torch.float32) * 0.25
        w_max = torch.empty((8192, 8), device="cuda", dtype=torch.float32)
        i_max = torch.empty((8192, 8), device="cuda", dtype=torch.int32)
        fn_c = cute.compile(
            launch_dsv3_router,
            from_dlpack(l_max), from_dlpack(b_e), from_dlpack(w_max), from_dlpack(i_max),
            cutlass.Float32(2.5), cutlass.Int32(8192), E, 8, 4, 8, 1,
            options="--enable-tvm-ffi",
        )
        for T in (1, 16, 128, 1024, 8192):
            med, mn, mx = bench_cuda_event(lambda T=T: fn_c(l_max, b_e, w_max, i_max, 2.5, T))
            print(f"  {T:5d} {E:4d} | {med:7.2f} [{mn:6.2f}, {mx:6.2f}]")

    # ------------------------------------------------------------------
    # [2] Kernel 2: CuTe Python Single-CTA moe_align_block_size
    # ------------------------------------------------------------------
    print("\n=== [2] CuTe Python Single-CTA moe_align_block_size (Parity & B300 Latency) ===")
    E = 64
    for T in (1, 16):
        R = T * 8
        topk_ids = torch.randint(0, E, (R,), device="cuda", dtype=torch.int32)
        for tile_M in (16, 64, 128, 256):
            M_alloc = R + E * (tile_M - 1)
            max_tiles = (M_alloc + tile_M - 1) // tile_M
            counts = torch.empty((E,), device="cuda", dtype=torch.int32)
            offs = torch.empty((E,), device="cuda", dtype=torch.int32)
            offs_pad = torch.empty((E,), device="cuda", dtype=torch.int32)
            post_pad = torch.empty((1,), device="cuda", dtype=torch.int32)
            sorted_ids = torch.empty((M_alloc,), device="cuda", dtype=torch.int32)
            expert_ids = torch.empty((max_tiles,), device="cuda", dtype=torch.int32)
            fn_a = cute.compile(
                launch_align_small,
                from_dlpack(topk_ids), from_dlpack(counts), from_dlpack(offs),
                from_dlpack(offs_pad), from_dlpack(post_pad), from_dlpack(sorted_ids),
                from_dlpack(expert_ids),
                cutlass.Int32(R), cutlass.Int32(M_alloc), cutlass.Int32(max_tiles),
                cutlass.Int32(tile_M), E,
                options="--enable-tvm-ffi",
            )
            fn_a(topk_ids, counts, offs, offs_pad, post_pad, sorted_ids, expert_ids, R, M_alloc, max_tiles, tile_M)
            torch.cuda.synchronize()
            rc, ro, rop, rpp, rsid, reid = ref_align_cpu(topk_ids.cpu().tolist(), E, tile_M)
            ok = (
                counts.cpu().tolist() == rc
                and offs_pad.cpu().tolist() == rop
                and post_pad.item() == rpp
                and sorted_ids.cpu().tolist() == rsid
                and expert_ids.cpu().tolist() == reid
            )
            med, mn, mx = bench_cuda_event(
                lambda: fn_a(topk_ids, counts, offs, offs_pad, post_pad, sorted_ids, expert_ids, R, M_alloc, max_tiles, tile_M)
            )
            check(f"align E={E} T={T} tileM={tile_M}", ok, f"M_post={rpp}, {med:.2f} [{mn:.2f}, {mx:.2f}] us")

    # ------------------------------------------------------------------
    # [3] Kernel 3: CuTe Python Fused SwiGLU + NVFP4 Quant + SWIZZLE_32_4_4
    # ------------------------------------------------------------------
    print("\n=== [3] CuTe Python Fused SwiGLU + NVFP4 Quant + SWIZZLE_32_4_4 ===")
    print("M_post_pad |     I |  Min Bytes | CuTePy us | CuTePy GB/s | exact_fp4 | exact_sf")
    print("-" * 82)
    for M_pad in (1024, 8192, 32768):
        R_valid = int(M_pad * 0.9)
        for I in (1536, 4096):
            fc1 = torch.randn((M_pad, 2 * I), device="cuda", dtype=torch.bfloat16)
            fc1[R_valid:] = 999.0  # poison padded rows to verify zero-fill
            s_enc_val = 2.0
            s_enc = torch.tensor([s_enc_val], device="cuda", dtype=torch.float32)
            out_fp4 = torch.empty((M_pad, I // 2), device="cuda", dtype=torch.uint8)
            rm = (M_pad + 127) // 128
            rk = (I // 16 + 3) // 4
            out_sf = torch.empty((rm * rk * 512,), device="cuda", dtype=torch.float8_e4m3fn)
            BLOCK_BLK = 64
            fn_q = cute.compile(
                launch_fused_swiglu_nvfp4,
                from_dlpack(fc1), from_dlpack(out_fp4), from_dlpack(out_sf), from_dlpack(s_enc),
                cutlass.Int32(R_valid), cutlass.Int32(M_pad), I, BLOCK_BLK, rk,
                options="--enable-tvm-ffi",
            )
            fn_q(fc1, out_fp4, out_sf, s_enc, R_valid, M_pad)
            torch.cuda.synchronize()
            ref_fp4, ref_sf = ref_swiglu_nvfp4_fp32(fc1, R_valid, M_pad, s_enc_val)
            fp4_eq = torch.equal(out_fp4, ref_fp4)
            sf_eq = torch.equal(out_sf.view(torch.uint8), ref_sf.view(torch.uint8))
            pad_zero = (out_fp4[R_valid:] == 0).all().item()
            if not (fp4_eq and sf_eq and pad_zero):
                diff_fp4 = (out_fp4 != ref_fp4).sum().item()
                diff_sf = (out_sf.view(torch.uint8) != ref_sf.view(torch.uint8)).sum().item()
                check(f"swiglu_nvfp4 {M_pad}x{I}", False, f"diff_fp4={diff_fp4}, diff_sf={diff_sf}, pad_zero={pad_zero}")
            med, mn, mx = bench_cuda_event(lambda: fn_q(fc1, out_fp4, out_sf, s_enc, R_valid, M_pad), warmup=10, iters=40)
            min_bytes = M_pad * (2 * I * 2 + I // 2 + I // 16)
            bw = (min_bytes / (med * 1e-6)) / 1e9
            print(f"{M_pad:10d} | {I:5d} | {min_bytes / (1024**2):7.2f}MiB | {med:7.1f}us | {bw:11.1f} | {str(fp4_eq):9s} | {str(sf_eq):8s}")

    if FAILS:
        print(f"\nFAILED CHECKS: {FAILS}")
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
