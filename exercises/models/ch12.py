#!/usr/bin/env python3
"""Check CuTe layout arithmetic, bank access and GEMM tile budgets.

Run python3 exercises/models/ch12.py with the Python standard library.
Add --gpu to check the K7 transposes and K1 tiled add in CuTe Python.
"""

import argparse
import math

CHECKS: list[str] = []


def check(cond: bool, msg: str) -> None:
    """Record one check. Stop at the first failure."""
    if not cond:
        raise AssertionError(msg)
    CHECKS.append(msg)
    print("  ok  ", msg)


# =====================================================================================
# Part 1-A. CuTe layout functions (colex order: the first coordinate changes fastest)
# =====================================================================================
def size(shape) -> int:
    """Number of elements of a shape. It is an integer or a nested tuple."""
    if isinstance(shape, int):
        return shape
    return math.prod(size(s) for s in shape)


def idx2off(idx: int, shape, stride) -> int:
    """Unpack the 1-D index into colex coordinates, then take the dot product with the strides (CuTe's Layout(i))."""
    if isinstance(shape, int):
        return idx * stride
    off = 0
    for s, d in zip(shape, stride):
        n = size(s)
        off += idx2off(idx % n, s, d)
        idx //= n
    return off


def crd2off(coord, shape, stride) -> int:
    """Convert natural coordinates (one 1-D index per mode) into an offset."""
    return sum(idx2off(c, s, d) for c, s, d in zip(coord, shape, stride))


def compact_colex_stride(shape):
    """CuTe default stride when the stride is omitted (LayoutLeft, colex compact)."""
    cur = 1

    def go(x):
        nonlocal cur
        if isinstance(x, int):
            d = cur
            cur *= x
            return d
        return tuple(go(y) for y in x)

    return go(shape)


def swizzle(b: int, m: int, s: int, x: int) -> int:
    """cute.make_swizzle(b, m, s) (MLIR S<b,m,s>): XOR bits [m+s, m+s+b) into bits [m, m+b)."""
    mask = ((1 << b) - 1) << (m + s)
    return x ^ ((x & mask) >> s)


def local_tile_2d(shape, stride, tile, tile_coord):
    """local_tile of a rank-2 integer layout: (tile layout, start offset, zipped_divide layout)."""
    (m, n), (d0, d1), (tm, tn), (cm, cn) = shape, stride, tile, tile_coord
    assert m % tm == 0 and n % tn == 0
    start = crd2off((cm * tm, cn * tn), shape, stride)
    zipped = (((tm, tn), (m // tm, n // tn)), ((d0, d1), (tm * d0, tn * d1)))
    return ((tm, tn), (d0, d1)), start, zipped


def compose_pointwise(a_shape, a_stride, b_shape, b_stride):
    """R(c) = A(B(c)): the list of offsets, computed for every index of B."""
    return [idx2off(idx2off(i, b_shape, b_stride), a_shape, a_stride) for i in range(size(b_shape))]


def layout_offsets(shape, stride):
    return [idx2off(i, shape, stride) for i in range(size(shape))]


def part_a_layout() -> None:
    print("[Part 1-A] Layout offsets and swizzles")
    # Base inputs of lab (A)
    check(idx2off(13, (4, 8), (8, 1)) == 11, "(4,8):(8,1): index 13 → coordinate (1,3) → offset 1·8 + 3·1 = 11")
    _, start, zipped = local_tile_2d((4, 8), (8, 1), (2, 4), (1, 1))
    check(start == 20 and zipped == (((2, 4), (2, 2)), ((8, 1), (16, 4))),
          "local_tile((2,4), (1,1)) start offset 20, zipped_divide ((2,4),(2,2)):((8,1),(16,4))")
    check(compact_colex_stride((4, 8)) == (1, 4), "The omitted stride of (4,8) defaults to colex (1,4)")

    # K7 base (32,32):(32,1)
    base = ((32, 32), (32, 1))
    check(crd2off((5, 7), *base) == 167 and idx2off(229, *base) == 167,
          "K7 base (32,32):(32,1): coordinate (5,7) = index 229 → word 167 (= 668 B)")
    # K7 swizzled S<5,0,5> o 0 o (32,32):(32,1)
    check(swizzle(5, 0, 5, 167) == 162, "S<5,0,5>(167) = 32·5 + (7 xor 5) = 160 + 2 = 162")
    check(all(swizzle(5, 0, 5, 32 * r + c) == 32 * r + (c ^ r) for r in range(32) for c in range(32)),
          "S<5,0,5> ∘ (32,32):(32,1) gives 32r + (c xor r) for every (r,c)")
    # K7 local_tile (16,16), tile (1,0) → (16,16):(32,1)
    tile_layout, start, zipped = local_tile_2d((32, 32), (32, 1), (16, 16), (1, 0))
    check(tile_layout == ((16, 16), (32, 1)) and start == 512,
          "K7 local_tile((16,16),(1,0)) = (16,16):(32,1), start word 512")
    check(zipped == (((16, 16), (2, 2)), ((32, 1), (512, 16))),
          "K7 zipped_divide = ((16,16),(2,2)):((32,1),(512,16))")
    # K7 composition(base, (8,4):(4,1)) → (8,4):(128,32)
    check(compose_pointwise((32, 32), (32, 1), (8, 4), (4, 1)) == layout_offsets((8, 4), (128, 32)),
          "composition((32,32):(32,1), (8,4):(4,1)) = (8,4):(128,32), all 32 coordinates match")

    # K1 tv_layout ((32,4),(4,4)):((64,4),(16,1)), tile (16,128) colex
    tv_shape, tv_stride = ((32, 4), (4, 4)), ((64, 4), (16, 1))
    ok = True
    for t0 in range(32):
        for t1 in range(4):
            for v0 in range(4):
                for v1 in range(4):
                    p = crd2off((t0 + 32 * t1, v0 + 4 * v1), tv_shape, tv_stride)
                    m, n = p % 16, p // 16
                    ok &= (m, n) == (4 * t1 + v1, 4 * t0 + v0)
    check(ok, "K1 tv_layout: thread (t0,t1), value (v0,v1) → row 4·t1+v1, column 4·t0+v0 (all 2,048)")
    check(size(tv_shape[0]) == 128 and (4096 // 16) * (4096 // 128) == 8192,
          "K1 block = 32×4 = 128 threads, grid = 256 × 32 = 8,192 CTAs")
    # thrA ((1,(4,4)),1,1):((0,(1,N)),0,0): 4 contiguous elements × 4 B = 16 B
    check(4 * 4 == 16 and 16 // 4 == 4, "K1: 4 contiguous elements per thread = 16 B, so 4 .v4 loads are enough instead of 16 scalar loads")


# =====================================================================================
# Part 1-B. K7 shared memory bank model
# =====================================================================================
BANKS = 32


def wavefronts_32bit(word_addrs: list[int]) -> int:
    """Wavefront count of one 32-bit load instruction = the largest number of different words that land in the same bank."""
    per_bank: dict[int, set[int]] = {}
    for w in word_addrs:
        per_bank.setdefault(w % BANKS, set()).add(w)
    return max(len(v) for v in per_bank.values())


def wavefronts_128bit(row_starts: list[int]) -> int:
    """One LDS.128 instruction: each thread reads 4 contiguous words. Modeled as 128 B (= 32 words) per pass.

    The larger of: the largest number of different words in one bank, and 4, the minimum passes needed to move 512 B.
    """
    per_bank: dict[int, set[int]] = {}
    for w0 in row_starts:
        for k in range(4):
            per_bank.setdefault((w0 + k) % BANKS, set()).add(w0 + k)
    return max(4, max(len(v) for v in per_bank.values()))


def part_b_banks() -> None:
    print("[Part 1-B] K7 shared memory wavefronts")
    # 32 threads read column c: thread r reads row r
    col = 0
    noswz = [32 * r + col for r in range(32)]
    swz = [swizzle(5, 0, 5, 32 * r + col) for r in range(32)]
    check(wavefronts_32bit(noswz) == 32 and len({w % 32 for w in noswz}) == 1,
          "No swizzle, read column 0: one bank, 32-way → wavefront 32")
    check(wavefronts_32bit(swz) == 1 and len({w % 32 for w in swz}) == 32,
          "Read column 0 with S<5,0,5>: 32 banks → wavefront 1")
    # Assume no swizzle and vector loads: 8 LDS.128 (thread r reads words 4c..4c+3 of row r)
    per_inst = wavefronts_128bit([32 * r + 4 * 0 for r in range(32)])
    noswz_wf = 8 * per_inst
    check(per_inst == 32 and noswz_wf == 256, "noswz: 8 LDS.128 × 32 wavefronts = 256")
    check(noswz_wf - 8 * 4 == 224, "noswz conflict = 256 − minimum 8 × 4 = 224")
    # Assume a swizzle and scalar loads: 32 LDS, 1 wavefront per instruction
    swz_wf = sum(wavefronts_32bit([swizzle(5, 0, 5, 32 * r + c) for r in range(32)]) for c in range(32))
    check(swz_wf == 32, "swz: 32 LDS × 1 wavefront = 32, conflict 0")


# =====================================================================================
# Part 1-C. GEMM tile budget (same formulas as JS lab (B) in Chapter 12 §10)
# =====================================================================================
SMEM_BLOCK_MAX = 232_448   # B per block (227 KiB), from the Chapter 8 table
SMEM_SM = 233_472          # 228 KiB per SM
DRIVER_RESERVE = 1_024     # 1 KiB per CTA
MBAR_HELPERS = 1_024       # assumed bytes for barrier helpers
TMEM_COLS = 512            # columns per SM


def next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


def gemm_budget(M: int, N: int, K: int, eb: float = 2, cg: int = 1, stages="auto",
                epi: str = "tma", acc: int = 1, persistent: bool = False) -> dict:
    """SMEM/TMEM budget of one CTA, assuming each operand uses eb bytes per element."""
    m_cta, n_cta = M // cg, N // cg
    a = int(m_cta * K * eb)
    b = int(n_cta * K * eb)
    sf = (m_cta + n_cta) * K // 16 if eb == 0.5 else 0
    ab = a + b + sf
    c_bytes = 2 * m_cta * 32 * 2 if epi == "tma" else 0
    # Reserve one buffer set for a persistent CTA, two otherwise.
    available = SMEM_BLOCK_MAX - (1 if persistent else 2) * (MBAR_HELPERS + c_bytes)
    auto_st = available // ab
    st = auto_st if stages == "auto" else int(stages)
    if persistent and c_bytes and stages == "auto":
        c_stage = c_bytes // 2
        c_bytes += (available - ab * st) // c_stage * c_stage
    barrier = -(-(16 * st + 16 * acc + 16) // 128) * 128      # Approximation: K2a fits 128 B, and K2b and K4 fit 256 B
    total = barrier + c_bytes + st * ab
    sf_cols = (K // 16) * (1 + -(-n_cta // 128)) if eb == 0.5 else 0   # block-scale mode: SFA K/16 columns, SFB K/16 per 128 of N (ch09 section 3.2)
    cols_need = N * acc + sf_cols
    cols_alloc = max(32, next_pow2(cols_need))
    cta_smem = SMEM_SM // (total + DRIVER_RESERVE)
    cta_tmem = TMEM_COLS // cols_alloc if cols_alloc <= TMEM_COLS else 0
    return dict(m_cta=m_cta, n_cta=n_cta, a=a, b=b, sf=sf, ab=ab, c_bytes=c_bytes, auto_st=auto_st,
                st=st, barrier=barrier, total=total, fits=total <= SMEM_BLOCK_MAX and st >= 1,
                sf_cols=sf_cols, cols_need=cols_need, cols_alloc=cols_alloc, cta_smem=cta_smem, cta_tmem=cta_tmem,
                cta_per_sm=min(cta_smem, cta_tmem), expect_tx=(a + b) * cg,
                flop_per_b=2 * m_cta * N * K / ab)


def part_c_budget() -> None:
    print("[Part 1-C] GEMM SMEM/TMEM budget")
    k2a = gemm_budget(128, 128, 64)
    check(k2a["ab"] == 32_768 and k2a["expect_tx"] == 32_768, "K2a stage = 32,768 B per transaction")
    check(k2a["st"] == 6, "K2a fits six stages")
    check(k2a["total"] == 213_120, "K2a SMEM 213,120 B")
    check(k2a["cols_alloc"] == 128 and k2a["cta_per_sm"] == 1, "K2a TMEM 128 columns, 1 CTA per SM")
    check(k2a["flop_per_b"] == 64.0, "K2a SMEM FLOP/B per K tile = 2,097,152 / 32,768 = 64")
    k2b = gemm_budget(256, 128, 64, cg=2)
    check(k2b["ab"] == 24_576 and k2b["expect_tx"] == 49_152, "K2b per-CTA stage 24,576 B, expect_tx 49,152")
    check(k2b["st"] == 8 and k2b["total"] == 213_248, "K2b stage 8, SMEM 213,248 B")
    check(round(k2b["flop_per_b"], 1) == 85.3, "K2b SMEM FLOP/B = 2,097,152 / 24,576 = 85.3")
    k4 = gemm_budget(128, 128, 64, epi="none", acc=2, persistent=True)
    check(k4["st"] == 7 and k4["total"] == 229_632, "K4 stage 7, SMEM 229,632 B")
    check(k4["cols_alloc"] == 256, "K4 accumulator with 2 stages → TMEM 256 columns")
    k4_tma = gemm_budget(128, 128, 64, epi="tma", acc=2, persistent=True)
    check(k4_tma["st"] == 6 and k4_tma["c_bytes"] == 4 * 8192, "With the TMA store on K4, stage 7 → 6 (Q5)")
    big = gemm_budget(128, 256, 128, stages=4, acc=2)
    check(not big["fits"] and big["total"] == 409_728 and big["cols_alloc"] == 512,
          "128×256×128 fp16 with 4 stages: 409,728 B, over the limit, TMEM 512 columns")
    check(gemm_budget(128, 192, 64)["cols_alloc"] == 256, "N=192 accumulator with 1 stage needs 192 columns, 256 allocated")
    k5b = gemm_budget(128, 128, 256, eb=0.5, epi="none", acc=2)
    check(k5b["ab"] == 36_864 and k5b["a"] + k5b["b"] == 32_768 and k5b["st"] == 6,
          "K5b stage = A 16,384 + B 16,384 (expect_tx = 32,768 B) + scale 4,096 B = 36,864 B; 6 stages")
    check(k5b["sf_cols"] == 32 and k5b["cols_need"] == 288 and k5b["cols_alloc"] == 512 and k5b["cta_per_sm"] == 1,
          "K5b TMEM: 2 acc stages × 128 + 32 scale-factor columns (SFA 16 + SFB 16) = 288 → 512 allocated, 1 CTA per SM")
    print("       budget table (M,N,K,cg,epi,acc → stage, SMEM B, TMEM col):")
    for name, r in (("K2a", k2a), ("K2b", k2b), ("K4", k4), ("K5b", k5b)):
        print(f"       {name}: stage {r['st']}, SMEM {r['total']:,} B, TMEM {r['cols_alloc']} col, "
              f"CTAs per SM {r['cta_per_sm']}, expect_tx {r['expect_tx']:,} B")


def part_d_roofline() -> None:
    print("[Part 1-D] Arithmetic intensity and grid size")
    mib = 1024 * 1024
    n = 4096
    add_bytes = 3 * n**2 * 4
    check(n**2 / add_bytes == 1 / 12, "K1 FP32 add = 1 FLOP per 12 bytes")
    gemm_flop = 2 * n**3
    gemm_bytes = 3 * n**2 * 2
    check(round(gemm_flop / gemm_bytes, 1) == 1365.3,
          "4096³ FP16 GEMM = 1,365.3 FLOP/B when each input is read once")
    # FP4 inputs, FP16 output, one scale byte per 16 elements of each input.
    k5_bytes = n**2 + n**2 * 2 + 2 * (n**2 // 16)
    check(k5_bytes == 50 * mib and round(gemm_flop / k5_bytes, 2) == 2621.44,
          "K5b = 8 + 8 + 32 + 2 MiB, 2,621.44 FLOP/B")
    # Two matrix products for 4 batches of 8 heads, sequence length 1024 and head width 64.
    fmha_flop = 4 * 4 * 8 * 1024**2 * 64
    check(fmha_flop == 8_589_934_592 and fmha_flop / (16 * mib) == 512,
          "K6 FP16 attention, one read of Q/K/V and one write of O = 512 FLOP/B")
    # A 256-row tile per CTA, 148 SMs and one resident CTA per SM.
    tiles = (1024 // 256) * 8 * 4
    check(tiles == 128 and round(tiles / 148, 2) == 0.86, "K6 128 tiles → 0.86 wave")
    check(512 * 128 == 65_536 and 512 // 32 / 64 == 0.25,
          "At 128 registers per thread, a 512-thread CTA uses 65,536 registers and 16 of 64 warps")
    s_min = math.ceil(148 / (8 * 4)) * 256
    check(s_min == 1280, "Smallest multiple of 256 covering all 148 SMs = 1,280 (160 tiles)")
    k2_tiles = (n // 128)**2
    check(divmod(k2_tiles, 148) == (6, 136), "K2a 1,024 CTAs → six full waves and 136 CTAs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check layouts, bank conflicts and GEMM budgets.")
    parser.add_argument("--gpu", action="store_true", help="also run K7 and K1 with CuTe Python")
    parser.add_argument("--dump-dir", help="write CuTe IR, PTX and cubins when running --gpu")
    args = parser.parse_args()
    if args.dump_dir is not None:
        if not args.gpu:
            parser.error("--dump-dir requires --gpu")
        import os

        os.makedirs(args.dump_dir, exist_ok=True)
        os.environ["CUTE_DSL_DUMP_DIR"] = os.path.abspath(args.dump_dir)
        os.environ["CUTE_DSL_KEEP"] = "ir,ptx,cubin"
        os.environ["CUTE_DSL_LINEINFO"] = "1"
    part_a_layout()
    part_b_banks()
    part_c_budget()
    part_d_roofline()

    if args.gpu:
        import torch
        import cutlass
        import cutlass.cute as cute
        import cutlass.memory as cmem
        from cutlass.cute.runtime import from_dlpack

        # K7. The same row-to-column transpose with and without a shared-memory swizzle.
        @cute.kernel
        def transpose_via_smem(gIn: cute.Tensor, gOut: cute.Tensor, use_swizzle: cutlass.Constexpr):
            lane, _, _ = cute.arch.thread_idx()
            smem = cmem.SmemAllocator()
            base = cute.make_layout((32, 32), stride=(32, 1))                       # row-major 32x32 (word stride 32)
            lay = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base) if use_swizzle else base
            sX = smem.allocate_tensor(cutlass.Float32, lay, 128)
            for r in cutlass.range_constexpr(32):
                sX[(r, lane)] = gIn[(r, lane)]                                      # The warp writes one row, one word per lane.
            cute.arch.sync_threads()
            for c in cutlass.range_constexpr(32):
                gOut[(c, lane)] = sX[(lane, c)]                                     # The warp reads a column, one word per row.

        @cute.jit
        def k7_host(mIn: cute.Tensor, mOut: cute.Tensor, use_swizzle: cutlass.Constexpr):
            base = cute.make_layout((32, 32), stride=(32, 1))
            swz = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base)
            print("base layout        :", base)                                    # Expected: (32,32):(32,1)
            print("swizzled layout    :", swz)                                     # Expected: S<5,0,5> o 0 o (32,32):(32,1)
            print("local_tile (16,16) (1,0):", cute.local_tile(mIn, (16, 16), (1, 0)))   # Expected: ... o (16,16):(32,1)
            print("composition        :", cute.composition(base, cute.make_layout((8, 4), stride=(4, 1))))  # (8,4):(128,32)
            transpose_via_smem(mIn, mOut, use_swizzle).launch(grid=(1, 1, 1), block=(32, 1, 1))

        # K1. Adapted from NVIDIA CUTLASS, elementwise_add.py. Kernel debug prints removed.
        # https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/ampere/kernel/elementwise/elementwise_add.py
        # Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
        # SPDX-License-Identifier: BSD-3-Clause

        # Redistribution and use in source and binary forms, with or without
        # modification, are permitted provided that the following conditions are met:

        # 1. Redistributions of source code must retain the above copyright notice, this
        # list of conditions and the following disclaimer.

        # 2. Redistributions in binary form must reproduce the above copyright notice,
        # this list of conditions and the following disclaimer in the documentation
        # and/or other materials provided with the distribution.

        # 3. Neither the name of the copyright holder nor the names of its
        # contributors may be used to endorse or promote products derived from
        # this software without specific prior written permission.

        # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
        # AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
        # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
        # DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
        # FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
        # DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
        # SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
        # CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
        # OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
        # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

        @cute.kernel
        def elementwise_add_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, cC: cute.Tensor,
                                   shape: cute.Shape, thr_layout: cute.Layout, val_layout: cute.Layout):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            blk_coord = ((None, None), bidx)
            blkA = gA[blk_coord]
            blkB = gB[blk_coord]
            blkC = gC[blk_coord]
            blkCrd = cC[blk_coord]
            copy_atom_load = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gA.element_type)
            copy_atom_store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gC.element_type)
            tiled_copy_A = cute.make_tiled_copy_tv(copy_atom_load, thr_layout, val_layout)
            tiled_copy_B = cute.make_tiled_copy_tv(copy_atom_load, thr_layout, val_layout)
            tiled_copy_C = cute.make_tiled_copy_tv(copy_atom_store, thr_layout, val_layout)
            thr_copy_A = tiled_copy_A.get_slice(tidx)
            thr_copy_B = tiled_copy_B.get_slice(tidx)
            thr_copy_C = tiled_copy_C.get_slice(tidx)
            thrA = thr_copy_A.partition_S(blkA)
            thrB = thr_copy_B.partition_S(blkB)
            thrC = thr_copy_C.partition_S(blkC)
            frgA = cute.make_fragment_like(thrA)
            frgB = cute.make_fragment_like(thrB)
            frgC = cute.make_fragment_like(thrC)
            thrCrd = thr_copy_C.partition_S(blkCrd)
            frgPred = cute.make_rmem_tensor(thrCrd.shape, cutlass.Boolean)
            for i in range(0, cute.size(frgPred), 1):
                val = cute.elem_less(thrCrd[i], shape)
                frgPred[i] = val
            cute.copy(copy_atom_load, thrA, frgA, pred=frgPred)
            cute.copy(copy_atom_load, thrB, frgB, pred=frgPred)
            result = frgA.load() + frgB.load()
            frgC.store(result)
            cute.copy(copy_atom_store, frgC, thrC, pred=frgPred)

        @cute.jit
        def elementwise_add(mA, mB, mC, copy_bits: cutlass.Constexpr = 128):
            dtype = mA.element_type
            vector_size = copy_bits // dtype.width
            thr_layout = cute.make_ordered_layout((4, 32), order=(1, 0))
            val_layout = cute.make_ordered_layout((4, vector_size), order=(1, 0))
            tiler_mn, tv_layout = cute.make_layout_tv(thr_layout, val_layout)
            print(f"[DSL INFO]   tiler_mn = {tiler_mn}, tv_layout = {tv_layout}")   # Expected: (16,128), ((32,4),(4,4)):((64,4),(16,1))
            gA = cute.zipped_divide(mA, tiler_mn)
            gB = cute.zipped_divide(mB, tiler_mn)
            gC = cute.zipped_divide(mC, tiler_mn)
            idC = cute.make_identity_tensor(mC.shape)
            cC = cute.zipped_divide(idC, tiler=tiler_mn)
            elementwise_add_kernel(gA, gB, gC, cC, mC.shape, thr_layout, val_layout).launch(
                grid=[cute.size(gC, mode=[1]), 1, 1],
                block=[cute.size(tv_layout, mode=[0]), 1, 1],
            )

        print("[Part 2] GPU kernels (K7 swz/noswz, K1 512×512)")
        x = torch.randn(32, 32, device="cuda", dtype=torch.float32)
        for use in (True, False):
            y = torch.zeros_like(x)
            mx, my = from_dlpack(x), from_dlpack(y)
            fn = cute.compile(k7_host, mx, my, use)
            fn(mx, my)
            torch.cuda.synchronize()
            err = (y - x.t()).abs().max().item()
            check(err == 0, f"GPU K7 {'swz' if use else 'noswz'}: transpose result equals x.T (max abs err {err})")
        a = torch.randn(512, 512, device="cuda")
        b = torch.randn(512, 512, device="cuda")
        c = torch.zeros_like(a)
        ta, tb, tc = (from_dlpack(t).mark_layout_dynamic() for t in (a, b, c))
        fn = cute.compile(elementwise_add, ta, tb, tc)
        fn(ta, tb, tc)
        torch.cuda.synchronize()
        check(torch.equal(c, a + b), "GPU K1: c == a + b (512×512 fp32)")

    print(f"Checks run: {len(CHECKS)}. ALL CHECKS PASSED")
