# origin: kernel body copied from this book's labs/ch10_fused_rmsnorm_triton.py (written for this book, ch10 fused add+RMSNorm)
import os, sys, argparse
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.environ.get("B300_CACHE", "/tmp"), "triton_k2"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import torch, triton, triton.language as tl
import b300lib as L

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
def fused(x, r, w, eps=1e-6):
    M, D = x.shape
    y, h = torch.empty_like(x), torch.empty_like(x)
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    c = _fused_add_rmsnorm_kernel[(M,)](x, r, w, y, h, rstd, D, eps, BLOCK=triton.next_power_of_2(D))
    STATE["compiled"] = c
    return y, h

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="full"); a = ap.parse_args()
    M = D = 4096
    L.rmsnorm_report("k2_rmsnorm_triton", fused, M, D, ncu_once=(a.mode == "once"))
    c = STATE["compiled"]
    for k in ("ttir", "ttgir", "llir"): L.save_text("k2_rmsnorm_triton", k, c.asm[k])
    print("dump:", L.save("k2_rmsnorm_triton", ptx=c.asm["ptx"], cubin=c.asm["cubin"]), "num_warps", c.metadata.num_warps, "shared", c.metadata.shared, "n_regs", getattr(c, "n_regs", None))
