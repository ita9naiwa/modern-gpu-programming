# origin: written for this book (ch13 K7), run with argument swz or noswz; stored line = harness source line + 1 (this line is prepended).
# origin: written for this book (ch13 K7). Layout algebra + Swizzle<5,0,5> on a 32x32 fp32 SMEM tile.
# usage: k7_layout_swizzle.py {swz|noswz}
import sys, torch, cutlass, cutlass.cute as cute
from cutlass import utils
from cutlass.cute.runtime import from_dlpack

@cute.kernel
def transpose_via_smem(gIn: cute.Tensor, gOut: cute.Tensor, use_swizzle: cutlass.Constexpr):
    lane, _, _ = cute.arch.thread_idx()
    smem = utils.SmemAllocator()
    base = cute.make_layout((32, 32), stride=(32, 1))                       # row-major 32x32 (word stride 32)
    lay = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base) if use_swizzle else base
    sX = smem.allocate_tensor(cutlass.Float32, lay, 128)
    for r in cutlass.range_constexpr(32):
        sX[(r, lane)] = gIn[(r, lane)]                                      # row write: lanes hit 32 consecutive words
    cute.arch.sync_threads()
    for c in cutlass.range_constexpr(32):
        gOut[(c, lane)] = sX[(lane, c)]                                     # column read: lanes hit words 32 apart

@cute.jit
def host(mIn: cute.Tensor, mOut: cute.Tensor, use_swizzle: cutlass.Constexpr):
    base = cute.make_layout((32, 32), stride=(32, 1))
    swz = cute.make_composed_layout(cute.make_swizzle(5, 0, 5), 0, base)
    print("base layout        :", base)
    print("swizzled layout    :", swz)
    print("local_tile (16,16) on gIn tensor, tile (1,0):", cute.local_tile(mIn, (16, 16), (1, 0)))
    print("composition        :", cute.composition(base, cute.make_layout((8, 4), stride=(4, 1))))
    transpose_via_smem(mIn, mOut, use_swizzle).launch(grid=(1, 1, 1), block=(32, 1, 1))

mode = sys.argv[1] if len(sys.argv) > 1 else "swz"; use = mode == "swz"
x = torch.randn(32, 32, device="cuda", dtype=torch.float32); y = torch.zeros_like(x)
mx, my = from_dlpack(x), from_dlpack(y)
fn = cute.compile(host, mx, my, use)
fn(mx, my); torch.cuda.synchronize()
err = (y - x.t()).abs().max().item(); print(f"k7_{mode}: max abs err vs x.T = {err}", "PASS" if err == 0 else "FAIL")
ts = []
for _ in range(7):
    a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True); a.record()
    for _ in range(200): fn(mx, my)
    b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) / 200 * 1e3)
ts.sort(); print(f"k7_{mode}: 32x32 fp32 1 CTA/32 threads, per launch us: median {ts[3]:.2f} min {ts[0]:.2f} max {ts[-1]:.2f} (7 trials x 200 launches, warmup 1, CUDA events)")
