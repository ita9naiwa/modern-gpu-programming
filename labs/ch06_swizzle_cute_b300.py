#!/usr/bin/env python3
"""Chapter 6 B300 lab (CuTe Python / cutlass.cute): plain vs padded vs XOR-swizzled SMEM.

Runs the Chapter 6 CuTe Python listings on NVIDIA B300 (SM103):
  [A]  4096x4096 FP32 transpose (tile 32x32, block 32x8):
       plain [32][32], padded stride=(33, 1), swizzled Swizzle(5, 0, 5)
  [A2] Pure SMEM column-read loop (592 blocks x 256 threads, 4096 x 4 reads)
  [C]  Swizzle<3,3,3> + ComposedLayout + tile_to_shape(atom, (128, 64), (0, 1))
       and Practice 11 ldmatrix.x4 swizzled offset verification

Environment: ~/.local/envs/carbon-b300 (nvidia-cutlass-dsl 4.9.0, PyTorch 2.13.0+cu130)
Run on B300:
  srun --qos=xhigh --gres=gpu:b300:1 --time=00:15:00 --job-name=gpu-bible-p2-ch06-swz \
      ~/.local/envs/carbon-b300/bin/python labs/ch06_swizzle_cute_b300.py
"""

import statistics
import sys
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.arch as arch
import cutlass.memory as cmem
from cutlass.cute.runtime import from_dlpack

TILE = 32
BLOCK_ROWS = 8


# ---------------------------------------------------------------------------
# Experiment A: 32x32 FP32 transpose (plain, padded +1, XOR Swizzle(5, 0, 5))
# ---------------------------------------------------------------------------
def make_transpose_runner(mode: str):
    @cute.kernel
    def transpose_kernel(gOut: cute.Tensor, gIn: cute.Tensor):
        tidx, tidy, _ = arch.thread_idx()
        bidx, bidy, _ = arch.block_idx()
        smem = cmem.SmemAllocator()
        if cutlass.const_expr(mode == "plain"):
            s_layout = cute.make_layout((TILE, TILE), stride=(TILE, 1))
        elif cutlass.const_expr(mode == "pad"):
            s_layout = cute.make_layout((TILE, TILE), stride=(TILE + 1, 1))
        else:
            base = cute.make_layout((TILE, TILE), stride=(TILE, 1))
            s_layout = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base)
        tile = smem.allocate_tensor(cutlass.Float32, s_layout, 128)

        x = bidx * TILE + tidx
        y = bidy * TILE + tidy
        for j in cutlass.range_constexpr(0, TILE, BLOCK_ROWS):
            tile[(tidy + j, tidx)] = gIn[(y + j, x)]
        arch.sync_threads()

        ox = bidy * TILE + tidx
        oy = bidx * TILE + tidy
        for j in cutlass.range_constexpr(0, TILE, BLOCK_ROWS):
            gOut[(oy + j, ox)] = tile[(tidx, tidy + j)]

    @cute.jit
    def launch(mOut: cute.Tensor, mIn: cute.Tensor):
        M = mIn.shape[0]
        N = mIn.shape[1]
        transpose_kernel(mOut, mIn).launch(
            grid=(N // TILE, M // TILE, 1),
            block=(TILE, BLOCK_ROWS, 1),
        )

    return launch


# ---------------------------------------------------------------------------
# Experiment A2: Pure SMEM column-read loop (592 blocks x 256 threads)
# ---------------------------------------------------------------------------
def make_colread_runner(mode: str, reps: int = 4096):
    @cute.kernel
    def colread_kernel(gOut: cute.Tensor):
        tidx, tidy, _ = arch.thread_idx()
        bidx, _, _ = arch.block_idx()
        smem = cmem.SmemAllocator()
        if cutlass.const_expr(mode == "plain"):
            s_layout = cute.make_layout((TILE, TILE), stride=(TILE, 1))
        elif cutlass.const_expr(mode == "pad"):
            s_layout = cute.make_layout((TILE, TILE), stride=(TILE + 1, 1))
        else:
            base = cute.make_layout((TILE, TILE), stride=(TILE, 1))
            s_layout = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base)
        tile = smem.allocate_tensor(cutlass.Float32, s_layout, 128)

        for j in cutlass.range_constexpr(0, TILE, BLOCK_ROWS):
            tile[(tidy + j, tidx)] = cutlass.Float32((tidy + j) * TILE + tidx)
        arch.sync_threads()

        acc = cutlass.Float32(0.0)
        r = cutlass.Int32(0)
        while r < reps:
            for j in cutlass.range_constexpr(0, TILE, BLOCK_ROWS):
                col = (tidy + j + r) & (TILE - 1)
                acc = acc + tile[(tidx, col)]
            r = r + 1
        gOut[bidx * 256 + tidy * 32 + tidx] = acc

    @cute.jit
    def launch(mOut: cute.Tensor):
        colread_kernel(mOut).launch(grid=(592, 1, 1), block=(TILE, BLOCK_ROWS, 1))

    return launch


# ---------------------------------------------------------------------------
# Experiment C: Listing 6 (smem_layouts.py) + Practice 11 ldsm_row_addr_sw
# ---------------------------------------------------------------------------
def run_layout_and_swizzle_checks():
    @cute.jit
    def build_layouts():
        # (a) Element-offset composition: Swizzle<3,3,3> on FP16 offsets (position-independent)
        sw = cute.make_swizzle(3, 3, 3)
        outer = cute.make_layout((8, 64), stride=(64, 1))
        atom = cute.make_composed_layout(sw, 0, outer)
        sA = cute.tile_to_shape(atom, (128, 64), (0, 1))
        print("  build_layouts sA =", sA)
        # (b) Byte-address composition: Swizzle<3,4,3> (SWIZZLE_128B on byte offsets = 2 * elem offset)
        sw_bytes = cute.make_swizzle(3, 4, 3)
        outer_bytes = cute.make_layout((8, 128), stride=(128, 1))
        sA_bytes = cute.tile_to_shape(cute.make_composed_layout(sw_bytes, 0, outer_bytes), (128, 128), (0, 1))
        print("  build_layouts sA_bytes =", sA_bytes)

    build_layouts()

    # Verify Swizzle(3,3,3) composed layout on GPU for (5, 18) and all 32 ldmatrix.x4 lanes
    @cute.kernel
    def swizzle_offset_kernel(gOut: cute.Tensor, gSpot: cute.Tensor, k0: cutlass.Int32):
        lane, _, _ = arch.thread_idx()
        sw = cute.make_swizzle(3, 3, 3)
        outer = cute.make_layout((16, 64), stride=(64, 1))
        comp = cute.make_composed_layout(sw, 0, outer)
        j = lane >> 3
        i = lane & 7
        r = (j & 1) * 8 + i
        c = k0 + (j >> 1) * 8
        gOut[lane] = cute.crd2idx((r, c), comp)
        if lane == 0:
            sA = cute.tile_to_shape(
                cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))),
                (128, 64), (0, 1),
            )
            sA_b = cute.tile_to_shape(
                cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout((8, 128), stride=(128, 1))),
                (128, 128), (0, 1),
            )
            gSpot[0] = cute.crd2idx((5, 18), sA)       # 378 FP16 elements
            gSpot[1] = cute.crd2idx((5, 2 * 18), sA_b) # 756 bytes = 2 * 378

    @cute.jit
    def launch_ldsm_offs(mOut: cute.Tensor, mSpot: cute.Tensor, k0: cutlass.Int32):
        swizzle_offset_kernel(mOut, mSpot, k0).launch(grid=(1, 1, 1), block=(32, 1, 1))

    out = torch.zeros(32, device="cuda", dtype=torch.int32)
    spot = torch.zeros(2, device="cuda", dtype=torch.int32)
    m_out = from_dlpack(out)
    m_spot = from_dlpack(spot)
    fn = cute.compile(launch_ldsm_offs, m_out, m_spot, cutlass.Int32(0))
    fn(m_out, m_spot, cutlass.Int32(0))
    torch.cuda.synchronize()
    offs_k0 = out.cpu().tolist()
    spot_vals = spot.cpu().tolist()
    expected_m1 = [512, 584, 656, 728, 800, 872, 944, 1016]
    assert offs_k0[8:16] == expected_m1, f"got {offs_k0[8:16]}, expected {expected_m1}"
    assert offs_k0[13] == 872, f"lane 13 expected 872, got {offs_k0[13]}"
    assert spot_vals == [378, 756], f"expected [378, 756], got {spot_vals}"
    print(f"  ldmatrix.x4 k0=0 matrix-1 swizzled offsets (lanes 8..15): {offs_k0[8:16]} (matches chapter)")
    print(f"  (5, 18) swizzled offsets: elem={spot_vals[0]}, byte={spot_vals[1]} (= 2 * {spot_vals[0]}) PASS")


def time_ms(fn, trials: int = 7):
    ev_a = torch.cuda.Event(enable_timing=True)
    ev_b = torch.cuda.Event(enable_timing=True)
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        ev_a.record()
        fn()
        ev_b.record()
        torch.cuda.synchronize()
        times.append(ev_a.elapsed_time(ev_b))
    times.sort()
    return statistics.median(times), times[0], times[-1]


def main():
    props = torch.cuda.get_device_properties(0)
    print(f"device: {props.name} cc {props.major}.{props.minor}, {props.multi_processor_count} SMs")
    print(f"env: python {sys.version.split()[0]}, torch {torch.__version__}, cutlass {cutlass.__version__}")

    # ---- [A] 4096x4096 FP32 transpose
    W, H = 4096, 4096
    x = torch.arange(W * H, device="cuda", dtype=torch.int64).remainder(9973).to(torch.float32).view(H, W).contiguous()
    ref = x.t().contiguous()
    y = torch.empty_like(x)
    mx, my = from_dlpack(x), from_dlpack(y)
    bytes_moved = 2 * W * H * 4

    print(f"\n[A] CuTe Python transpose {W}x{H} fp32 ({W*H*4/1048576:.1f} MiB read + {W*H*4/1048576:.1f} MiB written), tile 32x32, block 32x8, 7 trials after 1 warm-up")
    labels = [
        ("plain", "plain  stride=(32,1)"),
        ("pad",   "pad    stride=(33,1)"),
        ("swz",   "swz    Swizzle(5,0,5)"),
    ]
    for mode, label in labels:
        y.zero_()
        compiled = cute.compile(make_transpose_runner(mode), my, mx)
        med, lo, hi = time_ms(lambda: compiled(my, mx), trials=7)
        err = (y - ref).abs().max().item()
        assert err == 0.0, f"{mode} max_err={err}"
        gbps = bytes_moved / (med * 1e-3) / 1e9
        print(f"  {label:<24s} median {med:8.4f} ms   min {lo:8.4f}   max {hi:8.4f}   max|err|={err:.0f}   {gbps:6.0f} GB/s")

    # ---- [A2] Pure SMEM column-read loop
    print("\n[A2] CuTe Python colread: 592 blocks x 256 threads, each thread 4096 x 4 smem column reads")
    out_col = {}
    plain_med = None
    for mode, label in labels:
        buf = torch.zeros(592 * 256, device="cuda", dtype=torch.float32)
        mb = from_dlpack(buf)
        compiled = cute.compile(make_colread_runner(mode, reps=4096), mb)
        med, lo, hi = time_ms(lambda: compiled(mb), trials=7)
        out_col[mode] = buf.clone()
        if mode == "plain":
            plain_med = med
            extra = ""
        else:
            extra = f"(x{plain_med / med:.2f} vs plain)"
        print(f"  {label:<24s} median {med:8.4f} ms   min {lo:8.4f}   max {hi:8.4f}   {extra}")
    assert torch.equal(out_col["plain"], out_col["pad"])
    assert torch.equal(out_col["plain"], out_col["swz"])
    print("  colread results identical across layouts: yes")

    # ---- [C] Layout + Swizzle<3,3,3> verification
    print("\n[C] CuTe Python Swizzle<3,3,3> + ComposedLayout + ldmatrix.x4 offsets")
    run_layout_and_swizzle_checks()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
