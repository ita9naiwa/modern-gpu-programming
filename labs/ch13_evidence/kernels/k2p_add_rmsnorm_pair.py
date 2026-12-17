# Kernel id K2P: ch10's fused add + RMSNorm, Triton (exact) vs cuTile (port).
# origin: _fused_add_rmsnorm_kernel is copied unchanged from this book's labs/ch10_fused_rmsnorm_triton.py (written for this book);
#         the cuTile kernel `add_rmsnorm_cutile` is written for this book (same math, same input layout), using the API of
#         https://docs.nvidia.com/cuda/cutile-python/ (ct.kernel, ct.bid, ct.load/store, ct.sum, ct.sqrt, ct.astype, ct.PaddingMode.ZERO).
# usage: k2p_add_rmsnorm_pair.py --mode full|once|dump --D <row length> [--tool triton|cutile] [--M 4096]
import os, sys, argparse
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.environ.get("B300_CACHE", "/tmp"), "triton_k2p"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import torch, triton, triton.language as tl
import cuda.tile as ct
import b300lib as L

# ----------------------------- Triton: ch10 kernel, unchanged -----------------------------
@triton.jit
def _fused_add_rmsnorm_kernel(X, R, W, Y, H, RSTD, D, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    x = tl.load(X + row * D + cols, mask=m, other=0.0).to(tl.float32)
    r = tl.load(R + row * D + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
    h = (x + r).to(H.dtype.element_ty).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) / D + eps)
    y = h * rstd * w
    tl.store(H + row * D + cols, h.to(H.dtype.element_ty), mask=m)
    tl.store(Y + row * D + cols, y.to(Y.dtype.element_ty), mask=m)
    tl.store(RSTD + row, rstd)

STATE = {}
def run_triton(x, r, w, eps=1e-6):
    M, D = x.shape
    y, h = torch.empty_like(x), torch.empty_like(x)
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    STATE["c"] = _fused_add_rmsnorm_kernel[(M,)](x, r, w, y, h, rstd, D, eps, BLOCK=triton.next_power_of_2(D))
    return y, h, rstd

# ----------------------------- cuTile port -----------------------------
@ct.kernel
def add_rmsnorm_cutile(X, R, W, Y, H, RSTD, D: ct.Constant[int], eps: ct.Constant[float], TILE_N: ct.Constant[int]):
    row = ct.bid(0)                                                                   # one block per row (Triton: tl.program_id(0))
    x = ct.load(X, index=(row, 0), shape=(1, TILE_N), padding_mode=ct.PaddingMode.ZERO)   # tile (1, TILE_N); cols >= D read 0 (Triton: mask + other=0.0)
    r = ct.load(R, index=(row, 0), shape=(1, TILE_N), padding_mode=ct.PaddingMode.ZERO)
    w = ct.load(W, index=(0,), shape=(TILE_N,), padding_mode=ct.PaddingMode.ZERO)
    h = ct.astype(ct.astype(x, ct.float32) + ct.astype(r, ct.float32), H.dtype)       # round h to the stored dtype first
    hf = ct.astype(h, ct.float32)
    rstd = 1.0 / ct.sqrt(ct.sum(hf * hf, axis=1) / D + eps)                           # row reduction, divide by the true D, not TILE_N
    y = hf * rstd * ct.astype(w, ct.float32)
    ct.store(H, index=(row, 0), tile=h)                                               # cols >= D are ignored by the store (Triton: mask=m)
    ct.store(Y, index=(row, 0), tile=ct.astype(y, Y.dtype))
    ct.store(RSTD, index=(row,), tile=rstd)

def run_cutile(x, r, w, eps=1e-6):
    M, D = x.shape
    y, h = torch.empty_like(x), torch.empty_like(x)
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    ct.launch(torch.cuda.current_stream(), (M, 1, 1), add_rmsnorm_cutile, (x, r, w, y, h, rstd, D, eps, triton.next_power_of_2(D)))
    return y, h, rstd

def ref(x, r, w, eps=1e-6):
    h = x + r                                              # bf16 add
    hd = h.double()
    rstd = torch.rsqrt((hd * hd).mean(-1) + eps)
    y = hd * rstd[:, None] * w.double()
    return y, h, rstd

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full"); ap.add_argument("--D", type=int, default=4096)
    ap.add_argument("--M", type=int, default=4096); ap.add_argument("--tool", default="both")
    a = ap.parse_args(); M, D = a.M, a.D
    x, r, w = L.rmsnorm_inputs(M, D)
    tools = {"triton": run_triton, "cutile": run_cutile}
    if a.mode == "once":                       # ncu target: warm-up, then exactly one launch inside an NVTX range
        fn = tools[a.tool]
        for _ in range(3): fn(x, r, w)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(f"pair_{a.tool}"); fn(x, r, w); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop()
        sys.exit(0)
    yr, hr, sr = ref(x, r, w)
    res = {}
    for name, fn in tools.items():
        y, h, s = fn(x, r, w); torch.cuda.synchronize(); res[name] = (y, h, s)
        ey, eh, es = L.errs(y, yr), L.errs(h, hr), L.errs(s, sr)
        print(f"{name}: M={M} D={D} bf16, eps 1e-6 (tile/block {triton.next_power_of_2(D)}, padded columns {triton.next_power_of_2(D)-D})")
        print(f"  vs float64 reference: y max abs {ey[0]:.3e} rel(max|ref|) {ey[1]:.3e}; h max abs {eh[0]:.3e} rel {eh[1]:.3e}; rstd max abs {es[0]:.3e} rel {es[1]:.3e}")
    yt, ht, st = res["triton"]; yc, hc, sc = res["cutile"]
    dy = (yt.float() - yc.float()).abs().max().item(); dh = (ht.float() - hc.float()).abs().max().item(); ds = (st - sc).abs().max().item()
    print(f"triton vs cutile: y max abs diff {dy:.3e} (nonzero entries differ: {(yt != yc).sum().item()} of {yt.numel()}); h max abs diff {dh:.3e} (bit-identical: {bool((ht == hc).all())}); rstd max abs diff {ds:.3e}")
    if a.mode == "full":
        nb = (4 * M * D) * 2 + D * 2 + M * 4          # x,r read; y,h written (bf16); w read once (L2 hit after the first row); rstd (fp32) written
        flops = 6 * M * D
        for name, fn in tools.items():
            med, mn, mx, _ = L.bench(lambda: fn(x, r, w))
            print(L.fmt_bench(f"{name} time", med, mn, mx, 7, 20))
            print(f"  traffic model {nb/1e6:.2f} MB (= {nb/(M*D):.4f} B/element: x,r read 4 B + y,h written 4 B + w and rstd amortised) -> effective {nb/(med*1e-3)/1e9:.0f} GB/s; {flops/nb:.2f} FLOP/B (6 FLOP/element counted by hand)")
    if a.mode == "dump":
        c = STATE["c"]
        n = f"k2p_add_rmsnorm_triton_D{D}"
        for k in ("ttir", "ttgir", "llir"): L.save_text(n, k, c.asm[k])
        print("triton dump:", L.save(n, ptx=c.asm["ptx"], cubin=c.asm["cubin"]), "num_warps", c.metadata.num_warps, "shared", c.metadata.shared, "n_regs", getattr(c, "n_regs", None))
