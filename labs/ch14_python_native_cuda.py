# -*- coding: utf-8 -*-
"""Chapter 13 (`ch14` semantic ID) lab: Python-native CUDA tool chooser + six translations of Fused Add + RMSNorm.

Run:  python3 labs/ch14_python_native_cuda.py      (from the book root. Exits 0 even without a GPU and the packages)

This file has three parts.
  1. Reference (NumPy): the oracle for fused add + RMSNorm. It checks how to round bf16 at the bit level and how padding affects the sum.
  2. Tool chooser and K2P calculator: the ratings and weights of Panel A in section 11 of Chapter 13 (same numbers), so the two rank the tools the same way. The K2P calculator is the arithmetic of Panel C.
  3. GPU translations of the same kernel: CuTe DSL (cutlass.cute), cuTile, Triton, Helion, TileLang, and cuda.core + CUDA C++.
     Each function runs only when its package and a GPU are present. If not, it prints one line saying it skipped.

Environment (same settings as the chapter values): NVIDIA B300 SXM6 PC (compute capability 10.3, sm_103), driver 580.178.04,
nvcc/ptxas 13.4.92, Python 3.13, PyTorch 2.13.0+cu130, Triton 3.7.1, cuda.core 1.2.2 / cuda.bindings 13.5.0,
cuda-tile 1.7.0 + nvidia-cuda-tileiras 13.4.92, Helion 1.6.1, TileLang 0.1.12, nvidia-cutlass-dsl 4.9.0.
Run on one B300 with these packages: all six translations pass (CuTe DSL, Triton, cuTile, Helion, TileLang, cuda.core), ALL CHECKS PASSED.
The passing cuTile job used cuda-bindings 13.5.0. Other packages also changed after the initial exit code 5.
In a separate B300 rerun, TileLang 0.1.12 aborted on duplicate __ffi_repr__ registration with apache-tvm-ffi 0.1.16.
All six translations passed with apache-tvm-ffi 0.1.11 isolated on the import path.
The B300 measured values (µs, TFLOP/s, ncu values) are in chapter sections 2, 3, 4, 6, 7 and 8. This file does not measure those numbers again.
"""
import importlib.util
import math
import sys

import numpy as np

# =====================================================================
# 1. Reference: NumPy oracle for fused add + RMSNorm
# =====================================================================
# Why needed: to check a GPU kernel, you first need a "correct answer". The function below is slow but simple.
# Formula: h = bf16(x + r),  rstd = 1 / sqrt(mean(h^2) + eps),  y = bf16(h * rstd * w)
# bf16 is the top 16 bits of float32. NumPy has no bf16, so bit operations imitate round-to-nearest-even.


def to_bf16(a):
    """Round a float32 array to bf16 values (the low 16 bits are 0) and return it as float32.

    Method: add 0x7FFF + (bit 16 of u) to the float32 bits u, then drop the low 16 bits.
    This rounds to even (same rule as f2bf in the cuda.core kernel).
    Why convert u to uint64: adding 0x7FFF to 0xFFFFxxxx overflows uint32.
    """
    u = np.asarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def add_rmsnorm_ref(x, r, w, eps=1e-6):
    """Reference (oracle). x, r: (M, D) float32 values, w: (D,). Returns: y (M, D), h (M, D), rstd (M,)."""
    x = np.asarray(x, dtype=np.float32)
    r = np.asarray(r, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    h = to_bf16(x + r)                      # 1) Add, then round to bf16. The kernel uses the same order.
    hd = h.astype(np.float64)               # 2) Compute the rest in float64 to reduce the error.
    rstd = 1.0 / np.sqrt((hd * hd).mean(axis=-1) + eps)   # 3) Mean of squares per row (the division uses the real D)
    y = to_bf16((hd * rstd[:, None] * w.astype(np.float64)).astype(np.float32))   # 4) Output is bf16
    return y, h, rstd.astype(np.float32)


def padded_mean_sq(h_row, tile):
    """Zero-pad h_row to tile elements, then compute the sum of squares. The zero padding must not add to the sum.

    Returns: (correct mean = sum / real D, wrong mean = sum / tile). If D is less than tile, the two differ.
    """
    d = h_row.shape[-1]
    padded = np.zeros(tile, dtype=np.float64)
    padded[:d] = h_row.astype(np.float64)
    total = float((padded * padded).sum())
    return total / d, total / tile


def check_spine():
    """Check the properties of the reference function with assert. It raises AssertionError on failure."""
    rng = np.random.default_rng(0)
    checked = []
    for m, d in [(4, 4096), (4, 4000)]:
        x = rng.standard_normal((m, d)).astype(np.float32)
        r = rng.standard_normal((m, d)).astype(np.float32)
        w = (0.5 + rng.random(d)).astype(np.float32)
        y, h, rstd = add_rmsnorm_ref(x, r, w)
        # (a) bf16 property: rounding again changes nothing, and the low 16 bits are 0.
        assert np.array_equal(to_bf16(h), h), "h is not a bf16 value"
        assert np.all(h.view(np.uint32) & 0xFFFF == 0), "the low 16 bits of h are not 0"
        # (b) rstd definition: rstd * sqrt(mean(h^2) + eps) = 1 (checked in float64)
        hd = h.astype(np.float64)
        check = rstd.astype(np.float64) * np.sqrt((hd * hd).mean(axis=-1) + 1e-6)
        assert np.max(np.abs(check - 1.0)) < 1e-6, "rstd definition does not hold"
        # (c) The output is close to bf16: the difference from the float64 result is within one bf16 step (2^-8 relative)
        yd = hd * rstd.astype(np.float64)[:, None] * w.astype(np.float64)
        rel = np.max(np.abs(y.astype(np.float64) - yd) / np.maximum(np.abs(yd), 1e-3))
        assert rel < 2.0 ** -7, f"y differs from the float64 result by more than one bf16 step (rel {rel:.3e})"
        checked.append(f"M={m} D={d}: h is bf16, rstd definition error < 1e-6, y relative error {rel:.2e} < 2^-7")
    # (d) padding: put D=4000 in a 4096-element tile. Zero padding does not change the sum.
    #     If the divisor is tile (4096), rstd grows by sqrt(4096/4000) (chapter section 6: "divide by the true D").
    row = h[0]
    good, wrong = padded_mean_sq(row, 4096)
    assert abs(good - float((row.astype(np.float64) ** 2).sum()) / 4000) < 1e-12, "padding changed the sum"
    ratio = math.sqrt(good / wrong)
    assert abs(ratio - math.sqrt(4096 / 4000)) < 1e-12, "the ratio for the wrong divisor does not match"
    checked.append(f"D=4000, tile 4096: padding with 0 values does not change the sum; with divisor 4096, rstd is {ratio:.5f} times larger (1.19 %)")
    return checked


# =====================================================================
# 2. Tool chooser: the ratings and weights of Panel A (Table 12.1) in section 12 of the chapter
# =====================================================================
# Each tool has a rating from 0 to 3 for each criterion. The GPU rating counts 3 times.
# A yes answer counts 3 times for its criterion and a no answer counts 1 time.
# Score = sum of (rating x weight). The chapter's Panel A uses the same numbers, so the two rank the tools the same way.
# Sort: highest score first; ties keep the TOOLS order (index 0 first).

TOOLS = [
    ("cutile", "cuTile"),
    ("helion", "Helion"),
    ("tilelang", "TileLang"),
    ("triton", "Triton"),
    ("cutedsl", "CuTe DSL"),
    ("cudacore", "cuda.core + CUDA C++"),
]

# Table 12.1 ratings (0 to 3). gpu: Blackwell B300 ("bw"), Hopper ("hop"), other vendors ("multi").
RATE = {
    "cutile":   {"gpu": {"bw": 3, "hop": 1, "multi": 0}, "ctrl": 1, "auto": 1, "torch": 2, "mature": 2, "cpp": 1},
    "helion":   {"gpu": {"bw": 3, "hop": 2, "multi": 2}, "ctrl": 2, "auto": 3, "torch": 3, "mature": 2, "cpp": 1},
    "tilelang": {"gpu": {"bw": 2, "hop": 2, "multi": 3}, "ctrl": 2, "auto": 2, "torch": 2, "mature": 1, "cpp": 1},
    "triton":   {"gpu": {"bw": 3, "hop": 2, "multi": 3}, "ctrl": 2, "auto": 2, "torch": 3, "mature": 2, "cpp": 1},
    "cutedsl":  {"gpu": {"bw": 3, "hop": 2, "multi": 0}, "ctrl": 3, "auto": 1, "torch": 2, "mature": 1, "cpp": 2},
    "cudacore": {"gpu": {"bw": 3, "hop": 2, "multi": 0}, "ctrl": 3, "auto": 0, "torch": 3, "mature": 3, "cpp": 3},
}

DEFAULT_INPUT = {"gen": "bw", "ctrl": True, "auto": True, "torch": True, "mature": False, "cpp": False}

PRESETS = [{'name': 'Default: Blackwell B300, TMA/Tensor Core control, autotuning, PyTorch (no existing .cu)',
  'in': {'gen': 'bw', 'ctrl': True, 'auto': True, 'torch': True, 'mature': False, 'cpp': False}},
 {'name': 'Hopper, direct Tensor Core control, C++ team',
  'in': {'gen': 'hop', 'ctrl': True, 'auto': False, 'torch': True, 'mature': False, 'cpp': True}},
 {'name': 'Ampere, needs TMA',
  'in': {'gen': 'ampere', 'ctrl': True, 'auto': True, 'torch': True, 'mature': True, 'cpp': False}}]


def choose(inp):
    """Take an input dict and return the ranked list of tools (highest score first).

    An input that no tool can meet is rejected before scoring: Panel A has no Ampere column, and Ampere has no TMA.
    Returns: [{"tool", "name", "score", "max", "parts"}, ...], or [] when rejected.
    """
    if inp.get("gen") == "ampere":
        return []
    w = {c: (3 if inp[c] else 1) for c in ("ctrl", "auto", "torch", "mature", "cpp")}
    max_score = 3 * (3 + sum(w.values()))
    rows = []
    for i, (key, name) in enumerate(TOOLS):
        r = RATE[key]
        parts = {"gpu": 3 * r["gpu"][inp["gen"]]}
        for c in w:
            parts[c] = w[c] * r[c]
        rows.append((-sum(parts.values()), i, {"tool": key, "name": name, "score": sum(parts.values()),
                                               "max": max_score, "parts": parts}))
    return [row for _, _, row in sorted(rows, key=lambda t: (t[0], t[1]))]


# =====================================================================
# 2b. K2P calculator: the arithmetic of Panel C (section 12) for the K2P kernel of section 6
# =====================================================================
B300_PEAK_GBS = 6720.7      # measured B300 HBM peak of this book (chapter 1)


def k2p_calc(D, M, regs, threads, us):
    """Panel C arithmetic for one tool. Bytes per call = 8*D*M + 2*D + 4*M (8 B per element, weight 2 B per column, rstd 4 B per row, section 6.7).
    Round each warp up to 256-register units before applying the SM limits. Occupancy = CTAs * warps / 64."""
    tile = 1
    while tile < D:
        tile *= 2                                   # next power of two at or above D
    bytes_per_call = 8 * D * M + 2 * D + 4 * M
    warps = threads // 32
    allocated = ((regs * 32 + 255) // 256) * 256 * warps
    ctas = min(32, 65536 // allocated, 64 // warps)
    gbs = bytes_per_call / (us * 1000)              # bytes per microsecond, then GB/s
    return {"tile": tile, "padded": (tile - D) / tile, "bytes": bytes_per_call, "gbs": gbs,
            "share": gbs / B300_PEAK_GBS, "ctas": ctas, "occ": ctas * warps / 64}


def check_k2p():
    """Check Panel C with its defaults: Triton 77 registers, 128 threads, 24.016 us; cuTile 255 registers, 256 threads, 72.418 us (section 6.9 and 6.10)."""
    tri = k2p_calc(4096, 4096, 77, 128, 24.016)
    ct = k2p_calc(4096, 4096, 255, 256, 72.418)
    assert tri["tile"] == 4096 and tri["padded"] == 0.0
    assert round(tri["bytes"] / 1e6, 2) == 134.24 and round(tri["gbs"]) == 5590
    assert tri["ctas"] == 6 and round(100 * tri["occ"], 1) == 37.5
    assert ct["ctas"] == 1 and round(100 * ct["occ"], 1) == 12.5 and round(ct["gbs"]) == 1854
    assert round(100 * k2p_calc(5000, 4096, 77, 128, 70.547)["padded"], 1) == 39.0    # D = 5000: tile 8192, 3192 padded (section 6.6)
    return [f"K2P defaults: {tri['bytes'] / 1e6:.2f} MB per call; Triton {tri['gbs']:.0f} GB/s, {tri['ctas']} CTAs, {100 * tri['occ']:.1f} %; "
            f"cuTile {ct['gbs']:.0f} GB/s, {ct['ctas']} CTA, {100 * ct['occ']:.1f} % (match Panel C)"]


HOP_EXPECTED = [("cudacore", 36), ("helion", 29), ("cutedsl", 29), ("triton", 28), ("tilelang", 24), ("cutile", 18)]


def check_chooser():
    """Check the scores against the hand-calculated values (Panel A numbers worked out by hand)."""
    top = choose(DEFAULT_INPUT)
    got = [(row["tool"], row["score"]) for row in top]
    assert got == [("helion", 36), ("triton", 33), ("cudacore", 33), ("cutedsl", 30), ("tilelang", 26), ("cutile", 24)], got
    hop = choose(PRESETS[1]["in"])
    assert [(r["tool"], r["score"]) for r in hop] == HOP_EXPECTED, hop
    amp = choose(PRESETS[2]["in"])
    assert amp == [], amp
    return [f"Default preset #1 {top[0]['name']} {top[0]['score']} of {top[0]['max']} points; Hopper preset #1 {hop[0]['name']} {hop[0]['score']} of {hop[0]['max']} points; "
            f"Ampere with TMA: rejected before scoring, no tool ranked (all match the hand calculation)"]


# =====================================================================
# 3. GPU translations of the same kernel (run only when the packages and a GPU are present)
# =====================================================================
# Shared input: M=64 rows, D=4096 columns, bf16. The reference comes from add_rmsnorm_ref.
# Pass criteria: h matches bit for bit, and y is within max absolute error 4e-2 of the reference (the B300 value in chapter section 10 is 3.125e-2).


def _have(*names):
    """Check that all packages are installed, without importing them. A missing parent package (cuda for cuda.tile) counts as missing."""
    for n in names:
        try:
            if importlib.util.find_spec(n) is None:
                return False
        except (ModuleNotFoundError, ValueError):
            return False
    return True


def _skip(tool, why):
    print(f"SKIP {tool}: {why}. The B300 measured results are in the chapter (sections 2, 3, 4, 6, 7, 8).")
    return False


def _gpu_inputs(m=64, d=4096, seed=0):
    """Round the inputs to bf16 values in advance. The GPU reads bf16, and the reference must use the same values for the comparison to work."""
    rng = np.random.default_rng(seed)
    x = to_bf16(rng.standard_normal((m, d)))
    r = to_bf16(rng.standard_normal((m, d)))
    w = to_bf16(0.5 + rng.random(d))
    return x, r, w


def _compare(tool, y_gpu, h_gpu, x, r, w):
    """Compare the GPU results y and h with the NumPy reference. Takes torch tensors (bf16)."""
    import torch
    y_np = y_gpu.float().cpu().numpy()
    h_np = h_gpu.float().cpu().numpy()
    y_ref, h_ref, _ = add_rmsnorm_ref(x, r, w)
    assert np.array_equal(h_np, h_ref), f"{tool}: h differs from the reference"
    err = float(np.max(np.abs(y_np - y_ref)))
    assert err <= 4e-2, f"{tool}: max absolute error of y {err:.3e} > 4e-2"
    print(f"OK {tool}: h matches bit for bit, max absolute error of y {err:.3e} (M=64, D=4096, bf16)")
    return True


def run_triton_part():
    if not _have("torch", "triton"):
        return _skip("Triton", "the torch or triton package is missing")
    import torch
    if not torch.cuda.is_available():
        return _skip("Triton", "no GPU")
    import triton
    import triton.language as tl

    # Copied from the Triton kernel of chapter section 6, k2p (_fused_add_rmsnorm_kernel in ch10).
    # origin: this book's labs/ch10_fused_rmsnorm_triton.py (written for this book), same body as
    # B300 kernel k2p_add_rmsnorm_pair.py, lines 14-27.
    @triton.jit
    def _fused_add_rmsnorm_kernel(X, R, W, Y, H, RSTD, D, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)                       # row index = program index (arch.block_idx()[0] in CuTe Python)
        cols = tl.arange(0, BLOCK)                   # column index vector
        m = cols < D                                 # read and write only the real columns (no padding)
        x = tl.load(X + row * D + cols, mask=m, other=0.0).to(tl.float32)
        r = tl.load(R + row * D + cols, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
        h = (x + r).to(H.dtype.element_ty).to(tl.float32)     # round to bf16, then store
        rstd = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) / D + eps)  # row sum of squares / real D
        y = h * rstd * w
        tl.store(H + row * D + cols, h.to(H.dtype.element_ty), mask=m)
        tl.store(Y + row * D + cols, y.to(Y.dtype.element_ty), mask=m)
        tl.store(RSTD + row, rstd)

    x, r, w = _gpu_inputs()
    xt, rt, wt = (torch.tensor(a, device="cuda").to(torch.bfloat16) for a in (x, r, w))
    y, h = torch.empty_like(xt), torch.empty_like(xt)
    rstd = torch.empty(xt.shape[0], device="cuda", dtype=torch.float32)
    _fused_add_rmsnorm_kernel[(xt.shape[0],)](xt, rt, wt, y, h, rstd, xt.shape[1], 1e-6,
                                              BLOCK=triton.next_power_of_2(xt.shape[1]))
    torch.cuda.synchronize()
    return _compare("Triton", y, h, x, r, w)


def run_cutile_part():
    if not _have("torch", "cuda.tile"):
        return _skip("cuTile", "the torch or cuda-tile package is missing (chapter: cuda-tile 1.7.0)")
    import torch
    if not torch.cuda.is_available():
        return _skip("cuTile", "no GPU")
    import cuda.tile as ct

    # cuTile kernel from chapter section 6, k2p (add_rmsnorm_cutile, B300 kernel k2p_add_rmsnorm_pair.py, lines 38-50).
    @ct.kernel
    def add_rmsnorm_cutile(X, R, W, Y, H, RSTD, D: ct.Constant[int], eps: ct.Constant[float], TILE_N: ct.Constant[int]):
        row = ct.bid(0)                             # row = block index (arch.block_idx()[0] in CuTe Python)
        x = ct.load(X, index=(row, 0), shape=(1, TILE_N), padding_mode=ct.PaddingMode.ZERO)  # pad with 0 (without padding_mode the values are undefined)
        r = ct.load(R, index=(row, 0), shape=(1, TILE_N), padding_mode=ct.PaddingMode.ZERO)
        w = ct.load(W, index=(0,), shape=(TILE_N,), padding_mode=ct.PaddingMode.ZERO)
        h = ct.astype(ct.astype(x, ct.float32) + ct.astype(r, ct.float32), H.dtype)
        hf = ct.astype(h, ct.float32)
        rstd = 1.0 / ct.sqrt(ct.sum(hf * hf, axis=1) / D + eps)   # divisor is the real D
        y = hf * rstd * ct.astype(w, ct.float32)
        ct.store(H, index=(row, 0), tile=h)          # store drops the padding columns
        ct.store(Y, index=(row, 0), tile=ct.astype(y, Y.dtype))
        ct.store(RSTD, index=(row,), tile=rstd)

    x, r, w = _gpu_inputs()
    xt, rt, wt = (torch.tensor(a, device="cuda").to(torch.bfloat16) for a in (x, r, w))
    y, h = torch.empty_like(xt), torch.empty_like(xt)
    rstd = torch.empty(xt.shape[0], device="cuda", dtype=torch.float32)
    d = xt.shape[1]
    ct.launch(torch.cuda.current_stream(), (xt.shape[0], 1, 1), add_rmsnorm_cutile,
              (xt, rt, wt, y, h, rstd, d, 1e-6, 1 << (d - 1).bit_length()))   # smallest power of two >= d, as an integer
    torch.cuda.synchronize()
    return _compare("cuTile", y, h, x, r, w)


def run_helion_part():
    global torch, hl   # Helion rejects closures, so the kernel must read torch and hl as module globals
    if not _have("torch", "helion"):
        return _skip("Helion", "the torch or helion package is missing (chapter: helion 1.6.1)")
    import torch
    if not torch.cuda.is_available():
        return _skip("Helion", "no GPU")
    import helion
    import helion.language as hl

    # Helion kernel from chapter section 4 (B300 kernel k2_rmsnorm_helion.py, lines 9-21; edited from the original example examples/rms_norm.py).
    @helion.kernel(static_shapes=True, autotune_effort="none")   # autotuning off, as in the measured run (default effort takes minutes)
    def add_rmsnorm(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
        m, n = x.size()
        y = torch.empty_like(x)
        h_out = torch.empty_like(x)
        for tile_m in hl.tile(m):                    # loop over row tiles. Block and stage sizes are chosen automatically.
            h = (x[tile_m, :].to(torch.float32) + r[tile_m, :].to(torch.float32)).to(x.dtype)
            hf = h.to(torch.float32)
            rstd = torch.rsqrt(torch.mean(hf * hf, dim=-1) + eps)
            y[tile_m, :] = (hf * rstd[:, None] * w[:].to(torch.float32)).to(y.dtype)
            h_out[tile_m, :] = h
        return y, h_out

    x, r, w = _gpu_inputs()
    xt, rt, wt = (torch.tensor(a, device="cuda").to(torch.bfloat16) for a in (x, r, w))
    y, h = add_rmsnorm(xt, rt, wt, 1e-6)
    torch.cuda.synchronize()
    return _compare("Helion", y, h, x, r, w)


def run_tilelang_part():
    if not _have("torch", "tilelang"):
        return _skip("TileLang", "the torch or tilelang package is missing (chapter: tilelang 0.1.12)")
    import torch
    if not torch.cuda.is_available():
        return _skip("TileLang", "no GPU")
    import tilelang
    import tilelang.language as T

    # TileLang kernel from chapter section 4 (B300 kernel k2_rmsnorm_tilelang.py, lines 7-31; edited from the original example examples/norm/rms_norm.py).
    @tilelang.jit
    def add_rmsnorm(X, R, W, blk_m, eps):
        M, N = T.const("M, N")
        dt = T.bfloat16
        X: T.Tensor((M, N), dt)
        R: T.Tensor((M, N), dt)
        W: T.Tensor((N,), dt)
        Y = T.empty((M, N), dt)
        H = T.empty((M, N), dt)
        with T.Kernel(T.ceildiv(M, blk_m), threads=256) as bx:
            h_frag = T.alloc_fragment((blk_m, N), dt)
            r_frag = T.alloc_fragment((blk_m, N), dt)
            sq = T.alloc_fragment((blk_m, N), T.float32)
            ssum = T.alloc_fragment((blk_m,), T.float32)
            T.copy(X[bx * blk_m: (bx + 1) * blk_m, :], h_frag)
            T.copy(R[bx * blk_m: (bx + 1) * blk_m, :], r_frag)
            for i, j in T.Parallel(blk_m, N):
                h_frag[i, j] = h_frag[i, j] + r_frag[i, j]
                sq[i, j] = T.cast(h_frag[i, j], T.float32) * T.cast(h_frag[i, j], T.float32)
            T.reduce_sum(sq, ssum, dim=1)
            for i in T.Parallel(blk_m):
                ssum[i] = T.rsqrt(ssum[i] / N + eps)
            T.copy(h_frag, H[bx * blk_m: (bx + 1) * blk_m, :])
            for i, j in T.Parallel(blk_m, N):
                r_frag[i, j] = T.cast(T.cast(h_frag[i, j], T.float32) * ssum[i] * T.cast(W[j], T.float32), dt)
            T.copy(r_frag, Y[bx * blk_m: (bx + 1) * blk_m, :])
        return Y, H

    x, r, w = _gpu_inputs()
    xt, rt, wt = (torch.tensor(a, device="cuda").to(torch.bfloat16) for a in (x, r, w))
    y, h = add_rmsnorm(xt, rt, wt, 1, 1e-6)
    torch.cuda.synchronize()
    return _compare("TileLang", y, h, x, r, w)


# CUDA C++ source (same body as B300 kernel k2_rmsnorm_cudacore_kernel.cu).
# One block of 256 threads handles one row. bf16 is handled as a 16-bit integer (bf16 -> float is a 16-bit left shift).
CUDACORE_SRC = r"""
__device__ __forceinline__ float bf2f(unsigned short u) { return __uint_as_float(((unsigned)u) << 16); }
__device__ __forceinline__ unsigned short f2bf(float f) {          // round to nearest even
    unsigned u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
extern "C" __global__ void add_rmsnorm(const unsigned short* __restrict__ X, const unsigned short* __restrict__ R,
                                       const unsigned short* __restrict__ W, unsigned short* __restrict__ Y,
                                       unsigned short* __restrict__ H, int D, float eps) {
    __shared__ float warp_sums[8];                       // 256 threads / 32 = 8 warps
    const int row = blockIdx.x, t = threadIdx.x;
    const size_t base = (size_t)row * D;
    float h[16];                                         // D = 4096 / 256 threads = 16 elements per thread
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int c = k * 256 + t;                             // consecutive threads read consecutive addresses (coalesced)
        float v = bf2f(f2bf(bf2f(X[base + c]) + bf2f(R[base + c])));
        h[k] = v; ss += v * v;
        H[base + c] = f2bf(v);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);   // sum within a warp
    if ((t & 31) == 0) warp_sums[t >> 5] = ss;
    __syncthreads();                                     // read warp_sums only after all writes finish
    float tot = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += warp_sums[i];
    float rstd = 1.0f / sqrtf(tot / D + eps);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int c = k * 256 + t;
        Y[base + c] = f2bf(h[k] * rstd * bf2f(W[c]));
    }
}
"""


def run_cudacore_part():
    if not _have("torch", "cuda.core", "numpy"):
        return _skip("cuda.core + CUDA C++", "the torch or cuda-core package is missing (chapter: cuda-core 1.2.2)")
    import torch
    if not torch.cuda.is_available():
        return _skip("cuda.core + CUDA C++", "no GPU")
    from cuda.core import Device, LaunchConfig, Program, ProgramOptions, launch

    dev = Device(0)
    dev.set_current()
    opts = ProgramOptions(std="c++17", arch=f"sm_{dev.arch}", lineinfo=True)
    prog = Program(CUDACORE_SRC, code_type="c++", options=opts)   # compile the CUDA C++ at run time
    kern = prog.compile("cubin").get_kernel("add_rmsnorm")
    stream = dev.create_stream(torch.cuda.current_stream())      # run on the same stream as torch

    x, r, w = _gpu_inputs()
    xt, rt, wt = (torch.tensor(a, device="cuda").to(torch.bfloat16) for a in (x, r, w))
    y, h = torch.empty_like(xt), torch.empty_like(xt)
    m, d = xt.shape
    launch(stream, LaunchConfig(grid=m, block=256), kern, xt.data_ptr(), rt.data_ptr(), wt.data_ptr(),
           y.data_ptr(), h.data_ptr(), np.int32(d), np.float32(1e-6))
    torch.cuda.synchronize()
    return _compare("cuda.core + CUDA C++", y, h, x, r, w)


def run_cutedsl_part():
    if not _have("torch", "cutlass"):
        return _skip("CuTe DSL", "the nvidia-cutlass-dsl package is missing")
    import torch
    if not torch.cuda.is_available():
        return _skip("CuTe DSL", "no GPU")
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch
    import cutlass.memory as cmem
    from cutlass.cute.runtime import from_dlpack

    # Thread-level CuTe Python baseline from labs/ch14_cute_twins_b300.py:
    # one 256-thread CTA per D=4096 BF16 row, 16 elements per thread in registers.
    @cute.kernel
    def add_rmsnorm_cute_kernel(
        gX: cute.Tensor, gR: cute.Tensor, gW: cute.Tensor,
        gY: cute.Tensor, gH: cute.Tensor, D: cutlass.Int32, eps: cutlass.Float32,
    ):
        t, _, _ = arch.thread_idx()
        row, _, _ = arch.block_idx()
        lane = arch.lane_idx()
        warp = arch.warp_idx()
        smem = cmem.SmemAllocator()
        warp_sums = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), byte_alignment=16)
        h_reg = cute.make_rmem_tensor(cute.make_layout(16), cutlass.Float32)
        ss = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr(16):
            c = k * 256 + t
            hq = cutlass.BFloat16(cutlass.Float32(gX[row, c]) + cutlass.Float32(gR[row, c]))
            v = cutlass.Float32(hq)
            h_reg[k] = v
            ss = ss + v * v
            gH[row, c] = hq
        ss = arch.warp_reduction_sum(ss)
        if lane == 0:
            warp_sums[warp] = ss
        arch.sync_threads()
        tot = cutlass.Float32(0.0)
        for i in cutlass.range_constexpr(8):
            tot = tot + warp_sums[i]
        rstd = cute.math.rsqrt(tot / cutlass.Float32(D) + eps)
        for k in cutlass.range_constexpr(16):
            c = k * 256 + t
            gY[row, c] = cutlass.BFloat16(h_reg[k] * rstd * cutlass.Float32(gW[c]))

    @cute.jit
    def launch_add_rmsnorm_cute(
        mX: cute.Tensor, mR: cute.Tensor, mW: cute.Tensor,
        mY: cute.Tensor, mH: cute.Tensor, M: cutlass.Int32, D: cutlass.Int32,
        eps: cutlass.Float32, stream: cuda.CUstream,
    ):
        add_rmsnorm_cute_kernel(mX, mR, mW, mY, mH, D, eps).launch(
            grid=(M, 1, 1), block=(256, 1, 1), stream=stream
        )

    x, r, w = _gpu_inputs()
    xt, rt, wt = (torch.tensor(a, device="cuda").to(torch.bfloat16) for a in (x, r, w))
    y, h = torch.empty_like(xt), torch.empty_like(xt)
    m, d = xt.shape
    mx = from_dlpack(xt, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mr = from_dlpack(rt, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mw = from_dlpack(wt, assumed_align=16).mark_layout_dynamic(leading_dim=0)
    my = from_dlpack(y, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    mh = from_dlpack(h, assumed_align=16).mark_layout_dynamic(leading_dim=1)
    st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = cute.compile(
        launch_add_rmsnorm_cute, mx, mr, mw, my, mh,
        cutlass.Int32(m), cutlass.Int32(d), cutlass.Float32(1e-6), st,
    )
    compiled(mx, mr, mw, my, mh, cutlass.Int32(m), cutlass.Int32(d), cutlass.Float32(1e-6), st)
    torch.cuda.synchronize()
    return _compare("CuTe DSL", y, h, x, r, w)


def main():
    print("ch14 lab: fused add + RMSNorm reference (NumPy) and tool chooser")
    for line in check_spine():
        print("OK spine:", line)
    for line in check_chooser():
        print("OK chooser:", line)
    for line in check_k2p():
        print("OK k2p:", line)
    print("GPU translations (only when the packages and a GPU are present):")
    ran = [run_cutedsl_part(), run_triton_part(), run_cutile_part(), run_helion_part(),
           run_tilelang_part(), run_cudacore_part()]
    print(f"Done: the reference function properties and the hand-calculated tool chooser checks all passed. GPU translations run {sum(bool(v) for v in ran)} / 6 (the rest are SKIP).")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
