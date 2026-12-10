#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 17 · Experiment 2: Controlled Microbenchmark of the 4 `ttg.convert_layout` Tiers
and Surgical TTGIR Override (`LDTM.STAT.x128.MAX.F32` on SM103).

Part A — Four 128x256 BF16 TTGIR kernels on a 32768 x 2048 BF16 matrix (128.0 MiB in + 128.0 MiB out,
grid = 2048 tiles of 128x256, 256 threads = 8 warps/CTA, `n_iters = 64` inner round-trips):
  - Tier 0: `#l_t0 -> #l_t0` (identity; 0 instructions, 0 B SMEM)
  - Tier 1: `#l_t0 -> #l_t1` (intra-thread register SSA rename; 0 instructions, 0 B SMEM)
  - Tier 2: `#l_t0 -> #l_t2` (intra-warp `SHFL.BFLY` + `PRMT`; 0 B SMEM, 0 barriers)
  - Tier 3: `#l_t0 -> #l_tmem` (8-warp cross-warp swizzled SMEM exchange: `16,384 B` SMEM,
            `STS.128 + BAR.SYNC + LDSM.16.M88.4`)

Part B — Surgical TTGIR Override on Online-Softmax Score Tiles `(B, H, S, d) = (4, 32, 4096, 128)` BF16
(`BLOCK_M = 128, BLOCK_N = 128`, `grid = 4,096` query tiles):
  - Baseline Triton 3.7.1: separate `ttng.tmem_load` (`LDTM.x128`) + `tt.reduce(max)` (`64 x FMNMX` + `SHFL.BFLY`)
  - Surgical `ir_override` `.ttgir`: fused SM103 `ttng.tmem_load {redOp = #ttng.redOp<max>}`
    -> `tcgen05.ld.red.sync.aligned.32x32b.x128.max.f32` -> `LDTM.STAT.x128.MAX.F32` (`0` `FMNMX`)
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from ch17_inspect_all import (  # noqa: E402
    check,
    classify_convert_layout_gf2,
    parse_res_usage,
)

import torch

DUMP_ROOT = SCRIPT_DIR / "dumps" / "exp2"


TTGIR_TIER_TEMPLATE = """#loc = loc(unknown)
#b_base = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}}>
#l_t0 = #ttg.linear<{{register = [[0, 1], [0, 2], [0, 4], [8, 0], [16, 0], [32, 0], [64, 0]], lane = [[0, 8], [0, 16], [0, 32], [0, 64], [0, 128]], warp = [[1, 0], [2, 0], [4, 0]], block = []}}>
#l_t1 = #ttg.linear<{{register = [[0, 2], [0, 1], [0, 4], [8, 0], [16, 0], [32, 0], [64, 0]], lane = [[0, 8], [0, 16], [0, 32], [0, 64], [0, 128]], warp = [[1, 0], [2, 0], [4, 0]], block = []}}>
#l_t2 = #ttg.linear<{{register = [[0, 1], [0, 2], [0, 8], [8, 0], [16, 0], [32, 0], [64, 0]], lane = [[0, 4], [0, 16], [0, 32], [0, 64], [0, 128]], warp = [[1, 0], [2, 0], [4, 0]], block = []}}>
#l_tmem = #ttg.linear<{{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0], [0, 128]], block = []}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:103", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @tier{tier}_kernel(%in_ptr: !tt.ptr<bf16> {{tt.divisibility = 16 : i32}}, %out_ptr: !tt.ptr<bf16> {{tt.divisibility = 16 : i32}}, %n_iters: i32) {{
    %pid = tt.get_program_id x : i32 loc(#loc)
    %c32768 = arith.constant 32768 : i32 loc(#loc)
    %base_off = arith.muli %pid, %c32768 : i32 loc(#loc)
    %r_m = tt.make_range {{end = 128 : i32, start = 0 : i32}} : tensor<128xi32, #ttg.slice<{{dim = 1, parent = #b_base}}>> loc(#loc)
    %r_n = tt.make_range {{end = 256 : i32, start = 0 : i32}} : tensor<256xi32, #ttg.slice<{{dim = 0, parent = #b_base}}>> loc(#loc)
    %c256 = arith.constant dense<256> : tensor<128x1xi32, #b_base> loc(#loc)
    %rm2 = tt.expand_dims %r_m {{axis = 1 : i32}} : tensor<128xi32, #ttg.slice<{{dim = 1, parent = #b_base}}>> -> tensor<128x1xi32, #b_base> loc(#loc)
    %rn2 = tt.expand_dims %r_n {{axis = 0 : i32}} : tensor<256xi32, #ttg.slice<{{dim = 0, parent = #b_base}}>> -> tensor<1x256xi32, #b_base> loc(#loc)
    %rm_str = arith.muli %rm2, %c256 : tensor<128x1xi32, #b_base> loc(#loc)
    %rm_b = tt.broadcast %rm_str : tensor<128x1xi32, #b_base> -> tensor<128x256xi32, #b_base> loc(#loc)
    %rn_b = tt.broadcast %rn2 : tensor<1x256xi32, #b_base> -> tensor<128x256xi32, #b_base> loc(#loc)
    %tile_off = arith.addi %rm_b, %rn_b : tensor<128x256xi32, #b_base> loc(#loc)
    %base_splat = tt.splat %base_off : i32 -> tensor<128x256xi32, #b_base> loc(#loc)
    %offs = arith.addi %base_splat, %tile_off : tensor<128x256xi32, #b_base> loc(#loc)
    %pin0 = tt.splat %in_ptr : !tt.ptr<bf16> -> tensor<128x256x!tt.ptr<bf16>, #b_base> loc(#loc)
    %pin = tt.addptr %pin0, %offs : tensor<128x256x!tt.ptr<bf16>, #b_base>, tensor<128x256xi32, #b_base> loc(#loc)
    %x_b = tt.load %pin : tensor<128x256x!tt.ptr<bf16>, #b_base> loc(#loc)
    %x0 = ttg.convert_layout %x_b : tensor<128x256xbf16, #b_base> -> tensor<128x256xbf16, #l_t0> loc(#loc)
    %c0 = arith.constant 0 : i32 loc(#loc)
    %c1 = arith.constant 1 : i32 loc(#loc)
    %eps1 = arith.constant dense<1.000000e+00> : tensor<128x256xbf16, {dst_enc}> loc(#loc)
    %d1 = arith.constant dense<3.906250e-03> : tensor<128x256xbf16, {dst_enc}> loc(#loc)
    %eps2 = arith.constant dense<1.000000e+00> : tensor<128x256xbf16, #l_t0> loc(#loc)
    %d2 = arith.constant dense<-3.906250e-03> : tensor<128x256xbf16, #l_t0> loc(#loc)
    %res = scf.for %iv = %c0 to %n_iters step %c1 iter_args(%cur = %x0) -> (tensor<128x256xbf16, #l_t0>) : i32 {{
      %u = ttg.convert_layout %cur : tensor<128x256xbf16, #l_t0> -> tensor<128x256xbf16, {dst_enc}> loc(#loc)
      %u2 = math.fma %u, %eps1, %d1 : tensor<128x256xbf16, {dst_enc}> loc(#loc)
      %v = ttg.convert_layout %u2 : tensor<128x256xbf16, {dst_enc}> -> tensor<128x256xbf16, #l_t0> loc(#loc)
      %v2 = math.fma %v, %eps2, %d2 : tensor<128x256xbf16, #l_t0> loc(#loc)
      scf.yield %v2 : tensor<128x256xbf16, #l_t0> loc(#loc)
    }} loc(#loc)
    %out_b = ttg.convert_layout %res : tensor<128x256xbf16, #l_t0> -> tensor<128x256xbf16, #b_base> loc(#loc)
    %pout0 = tt.splat %out_ptr : !tt.ptr<bf16> -> tensor<128x256x!tt.ptr<bf16>, #b_base> loc(#loc)
    %pout = tt.addptr %pout0, %offs : tensor<128x256x!tt.ptr<bf16>, #b_base>, tensor<128x256xi32, #b_base> loc(#loc)
    tt.store %pout, %out_b : tensor<128x256x!tt.ptr<bf16>, #b_base> loc(#loc)
    tt.return loc(#loc)
  }} loc(#loc)
}} loc(#loc)
"""


def build_gf2_matrix_15bit(reg_vecs, lane_vecs, warp_vecs) -> np.ndarray:
    """Build 15x15 GF(2) generator matrix mapping [r0..r6, l0..l4, w0..w2] -> [m0..m6, n0..n7]."""
    cols = list(reg_vecs) + list(lane_vecs) + list(warp_vecs)
    check(len(cols) == 15, f"Expected 15 basis vectors, got {len(cols)}")
    M = np.zeros((15, 15), dtype=np.int64)
    for j, (m_val, n_val) in enumerate(cols):
        for b in range(7):
            M[b, j] = (m_val >> b) & 1
        for b in range(8):
            M[7 + b, j] = (n_val >> b) & 1
    return M


def verify_15bit_gf2_tiers() -> None:
    r_t0 = [(0, 1), (0, 2), (0, 4), (8, 0), (16, 0), (32, 0), (64, 0)]
    l_t0 = [(0, 8), (0, 16), (0, 32), (0, 64), (0, 128)]
    w_t0 = [(1, 0), (2, 0), (4, 0)]
    L0 = build_gf2_matrix_15bit(r_t0, l_t0, w_t0)

    L1 = build_gf2_matrix_15bit([(0, 2), (0, 1), (0, 4), (8, 0), (16, 0), (32, 0), (64, 0)], l_t0, w_t0)
    L2 = build_gf2_matrix_15bit(
        [(0, 1), (0, 2), (0, 8), (8, 0), (16, 0), (32, 0), (64, 0)],
        [(0, 4), (0, 16), (0, 32), (0, 64), (0, 128)],
        w_t0,
    )
    L3 = build_gf2_matrix_15bit(
        [(0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (0, 32), (0, 64)],
        [(1, 0), (2, 0), (4, 0), (8, 0), (16, 0)],
        [(32, 0), (64, 0), (0, 128)],
    )
    for expected_tier, Ld in [(0, L0), (1, L1), (2, L2), (3, L3)]:
        info = classify_convert_layout_gf2(L0, Ld, 7, 5, 3)
        check(info["tier"] == expected_tier, f"15-bit GF(2) expected Tier {expected_tier}, got {info}")


def bench_cuda_us(fn, warmup: int = 15, reps: int = 50, trials: int = 5) -> Tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_us: List[float] = []
    for _ in range(trials):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(reps):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        times_us.append(ev0.elapsed_time(ev1) * 1000.0 / reps)
    times_us.sort()
    return times_us[len(times_us) // 2], times_us[0], times_us[-1]


def fuse_tmem_load_max_in_ttgir(ttgir_src: str) -> str:
    """Surgically replace `ttng.tmem_load` + `tt.reduce(arith.maxnumf)` with SM103 `redOp = #ttng.redOp<max>`."""
    lines = ttgir_src.splitlines()
    out: List[str] = []
    i = 0
    fused_count = 0
    while i < len(lines):
        m_ld = re.match(
            r"^(\s*)(%\S+)\s*=\s*ttng\.tmem_load\s+(%\S+)\s*:\s*(!ttg\.memdesc<[^>]+>)\s*->\s*(tensor<[^>]+>)\s*(loc\([^)]+\))?\s*$",
            lines[i],
        )
        if (
            m_ld
            and i + 5 < len(lines)
            and '"tt.reduce"' in lines[i + 1]
            and "arith.maxnumf" in lines[i + 3]
            and "tt.reduce.return" in lines[i + 4]
        ):
            indent, s_val, tmem_val, memdesc_ty, tensor_ty, loc_str = m_ld.groups()
            m_red_lhs = re.match(r"^\s*(%\S+)\s*=\s*\"tt\.reduce\"", lines[i + 1])
            m_red_ret = re.search(r"->\s*(tensor<[^>]+>>)\s*(loc\([^)]+\))?", lines[i + 5])
            if m_red_lhs and m_red_ret:
                r_val = m_red_lhs.group(1)
                slice_ty = m_red_ret.group(1)
                loc_sfx = f" {loc_str}" if loc_str else ""
                out.append(
                    f"{indent}{s_val}, {r_val} = ttng.tmem_load {tmem_val} "
                    f"{{redOp = #ttng.redOp<max>}} : {memdesc_ty} -> {tensor_ty}, {slice_ty}{loc_sfx}"
                )
                fused_count += 1
                i += 6
                continue
        out.append(lines[i])
        i += 1
    check(fused_count >= 1, "Failed to match unfused `ttng.tmem_load + tt.reduce(max)` in TTGIR")
    return "\n".join(out) + "\n"


def run_gpu_experiments(ncu_only: str | None = None) -> None:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from triton.tools.tensor_descriptor import TensorDescriptor

    DUMP_ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261209)
    device = torch.device("cuda:0")
    target = GPUTarget("cuda", 103, 32)

    # =========================================================================
    # PART A: Controlled 4-Tier `ttg.convert_layout` Microbenchmark
    # =========================================================================
    # 32768 x 2048 BF16 = 67,108,864 elements = 134,217,728 B (128.0 MiB) input + 128.0 MiB output
    # Grid = 2048 tiles of 128 x 256 (32,768 BF16 elements = 64.0 KiB per tile)
    total_elems = 32768 * 2048
    n_tiles = total_elems // (128 * 256)
    n_iters = 64
    x_in = torch.randn((total_elems,), device=device, dtype=torch.bfloat16)
    x_out = torch.empty_like(x_in)
    x_ref = torch.empty_like(x_in)
    traffic_bytes = 2 * total_elems * 2  # 268,435,456 B = 256.0 MiB

    tier_specs = [
        (0, "#l_t0", "Tier0_identity"),
        (1, "#l_t1", "Tier1_reg_rename"),
        (2, "#l_t2", "Tier2_warp_shfl"),
        (3, "#l_tmem", "Tier3_smem_xchg"),
    ]

    if ncu_only is not None and ncu_only.startswith("tier"):
        t_idx = int(ncu_only.replace("tier", ""))
        _, enc, tag = tier_specs[t_idx]
        ttgir_path = DUMP_ROOT / f"{tag}.ttgir"
        ttgir_path.write_text(TTGIR_TIER_TEMPLATE.format(tier=t_idx, dst_enc=enc))
        cc = triton_compile(str(ttgir_path), target=target, options={"num_warps": 8, "num_stages": 1})
        for _ in range(3):
            cc[(n_tiles, 1, 1)](x_in, x_out, n_iters)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("ncu_target")
        cc[(n_tiles, 1, 1)](x_in, x_out, n_iters)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        return

    if ncu_only is None:
        print("================================================================================")
        print(f"PART A: 4 Cost Tiers of ttg.convert_layout (grid={n_tiles} tiles of 128x256 BF16, n_iters={n_iters})")
        print("================================================================================")
        for tier, enc, tag in tier_specs:
            ttgir_path = DUMP_ROOT / f"{tag}.ttgir"
            ttgir_path.write_text(TTGIR_TIER_TEMPLATE.format(tier=tier, dst_enc=enc))
            cc = triton_compile(str(ttgir_path), target=target, options={"num_warps": 8, "num_stages": 1})
            (DUMP_ROOT / f"{tag}.llir").write_text(cc.asm["llir"])
            (DUMP_ROOT / f"{tag}.ptx").write_text(cc.asm["ptx"])
            cubin_p = DUMP_ROOT / f"{tag}.cubin"
            cubin_p.write_bytes(cc.asm["cubin"])
            sass_txt = subprocess.check_output(["cuobjdump", "-sass", str(cubin_p)], text=True)
            (DUMP_ROOT / f"{tag}.sass").write_text(sass_txt)
            res_txt = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_p)], text=True)
            r0 = parse_res_usage(res_txt)[0]

            out_buf = x_ref if tier == 0 else x_out
            cc[(n_tiles, 1, 1)](x_in, out_buf, n_iters)
            torch.cuda.synchronize()
            if tier > 0:
                diff = (x_out.float() - x_ref.float()).abs().max().item()
                check(diff == 0.0, f"Tier {tier} bit-exact parity failed vs Tier 0: max_diff={diff}")
            med, mn, mx = bench_cuda_us(lambda: cc[(n_tiles, 1, 1)](x_in, out_buf, n_iters))
            print(
                f"[{tag:16s}] med={med:7.2f} us [{mn:7.2f}..{mx:7.2f}] | "
                f"eff_BW={traffic_bytes / (med * 1e-6) / 1e9:6.1f} GB/s | "
                f"REG={r0.get('REG', 0):3d} SMEM_dyn={cc.metadata.shared:5d} B | "
                f"SHFL={sass_txt.count('SHFL'):3d} PRMT={sass_txt.count('PRMT'):3d} "
                f"STS.128={sass_txt.count('STS.128'):2d} LDSM={sass_txt.count('LDSM'):2d} "
                f"LDS.128={sass_txt.count('LDS.128'):2d} BAR.SYNC={sass_txt.count('BAR.SYNC'):2d}"
            )

    # =========================================================================
    # PART B: Surgical `ir_override` (`LDTM.STAT.x128.MAX.F32` on Online-Softmax Score Tiles)
    # =========================================================================
    # (B=4, H=32, S=4096, d=128) -> M_total = 4*32*4096 = 524,288 query rows (4,096 tiles of 128 rows)
    # K_tiles: N = 4096 key rows per head (32 key tiles of 128 rows per query tile)
    B_cnt, H_cnt, S_len, D_head = 4, 32, 4096, 128
    BH = B_cnt * H_cnt
    Q = torch.randn((BH * S_len, D_head), device=device, dtype=torch.bfloat16) * 0.25
    K = torch.randn((BH * S_len, D_head), device=device, dtype=torch.bfloat16) * 0.25
    out_unfused = torch.empty((BH * S_len,), device=device, dtype=torch.float32)
    out_fused = torch.empty((BH * S_len,), device=device, dtype=torch.float32)

    @triton.jit
    def online_softmax_denom_k(
        q_desc, k_desc, out_ptr, S_v,
        D_HEAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles_per_head = S_v // BLOCK_M
        head_id = pid // tiles_per_head
        offs_m = pid * BLOCK_M
        k_base = head_id * S_v
        q = q_desc.load([offs_m, 0])
        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for n0 in range(0, S_v, BLOCK_N):
            kv = k_desc.load([k_base + n0, 0])
            s = tl.dot(q, tl.trans(kv))
            m_tile = tl.max(s, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
        tl.store(out_ptr + offs_m + tl.arange(0, BLOCK_M), l_i + m_i)

    q_desc = TensorDescriptor.from_tensor(Q, [128, 128])
    k_desc = TensorDescriptor.from_tensor(K, [128, 128])
    grid_bh = ((BH * S_len) // 128,)  # 4,096 query tiles

    src_ast = ASTSource(
        fn=online_softmax_denom_k,
        signature={
            "q_desc": "tensordesc<bf16[128,128]>",
            "k_desc": "tensordesc<bf16[128,128]>",
            "out_ptr": "*fp32",
            "S_v": "i32",
        },
        constexprs={"D_HEAD": 128, "BLOCK_M": 128, "BLOCK_N": 128},
        attrs={(2,): [["tt.divisibility", 16]], (3,): [["tt.divisibility", 16]]},
    )
    cc_unfused = triton_compile(src_ast, target=target, options={"num_warps": 4, "num_stages": 1})
    unfused_ttgir_p = DUMP_ROOT / "softmax_unfused.ttgir"
    unfused_ttgir_p.write_text(cc_unfused.asm["ttgir"])
    (DUMP_ROOT / "softmax_unfused.ptx").write_text(cc_unfused.asm["ptx"])
    unfused_cubin_p = DUMP_ROOT / "softmax_unfused.cubin"
    unfused_cubin_p.write_bytes(cc_unfused.asm["cubin"])

    fused_ttgir_str = fuse_tmem_load_max_in_ttgir(cc_unfused.asm["ttgir"])
    fused_ttgir_p = DUMP_ROOT / "softmax_fused_ldred.ttgir"
    fused_ttgir_p.write_text(fused_ttgir_str)
    cc_fused = triton_compile(src_ast, target=target, options={"num_warps": 4, "num_stages": 1, "ir_override": str(fused_ttgir_p)})
    (DUMP_ROOT / "softmax_fused_ldred.ptx").write_text(cc_fused.asm["ptx"])
    fused_cubin_p = DUMP_ROOT / "softmax_fused_ldred.cubin"
    fused_cubin_p.write_bytes(cc_fused.asm["cubin"])

    if ncu_only in ("softmax_unfused", "softmax_fused"):
        kern_run = cc_unfused if ncu_only == "softmax_unfused" else cc_fused
        out_buf = out_unfused if ncu_only == "softmax_unfused" else out_fused
        for _ in range(2):
            kern_run[(grid_bh[0], 1, 1)](q_desc, k_desc, out_buf, S_len)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("ncu_target")
        kern_run[(grid_bh[0], 1, 1)](q_desc, k_desc, out_buf, S_len)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        return

    print("\n================================================================================")
    print(f"PART B: Surgical TTGIR Override — LDTM.STAT.x128.MAX.F32 ((B,H,S,d)=({B_cnt},{H_cnt},{S_len},{D_head}))")
    print("================================================================================")
    cc_unfused[(grid_bh[0], 1, 1)](q_desc, k_desc, out_unfused, S_len)
    cc_fused[(grid_bh[0], 1, 1)](q_desc, k_desc, out_fused, S_len)
    torch.cuda.synchronize()
    max_diff = (out_unfused - out_fused).abs().max().item()
    rel_diff = max_diff / max(out_unfused.abs().max().item(), 1e-6)
    check(rel_diff < 1e-5, f"Fused LDTM.STAT.MAX mismatch: max_diff={max_diff}, rel={rel_diff}")

    flops_qk = 2.0 * BH * S_len * S_len * D_head
    for label, cc_obj, cubin_p, out_b in [
        ("Unfused tmem_load + reduce(max)", cc_unfused, unfused_cubin_p, out_unfused),
        ("Fused tmem_load {redOp=max}", cc_fused, fused_cubin_p, out_fused),
    ]:
        sass_s = subprocess.check_output(["cuobjdump", "-sass", str(cubin_p)], text=True)
        cubin_p.with_suffix(".sass").write_text(sass_s)
        res_s = parse_res_usage(subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_p)], text=True))[0]
        med, mn, mx = bench_cuda_us(lambda: cc_obj[(grid_bh[0], 1, 1)](q_desc, k_desc, out_b, S_len), warmup=10, reps=25)
        print(
            f"[{label:31s}] med={med:7.2f} us [{mn:7.2f}..{mx:7.2f}] | "
            f"QK_eff={flops_qk / (med * 1e-6) / 1e12:6.1f} TFLOP/s | REG={res_s.get('REG', 0):3d} "
            f"LDTM.STAT={sass_s.count('LDTM.STAT')} LDTM={sass_s.count('LDTM')} FMNMX={sass_s.count('FMNMX')} "
            f"max_diff={max_diff:.3e}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncu-only", default=None)
    args = ap.parse_args()
    print(f"python: {sys.executable}")
    verify_15bit_gf2_tiers()
    print("15-bit GF(2) Tier 0..3 generator matrix verification: OK")
    if not torch.cuda.is_available():
        print("No GPU detected on host — skipping B300 hardware execution cleanly.")
        print("ALL CHECKS PASSED")
        return
    run_gpu_experiments(ncu_only=args.ncu_only)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
