# origin: written for this book, in the style of NVIDIA's official cuTile sample samples/LayerNorm.py
#         (https://github.com/NVIDIA/cutile-python/blob/main/samples/LayerNorm.py)
import os, sys, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import torch, cuda.tile as ct
import b300lib as L

ConstInt = ct.Constant[int]

@ct.kernel
def add_rmsnorm(X, R, W, Y, H, eps: ct.Constant[float], TILE_N: ConstInt):
    row = ct.bid(0)                                                   # one block per row
    x = ct.load(X, index=(row, 0), shape=(1, TILE_N))                 # whole row as one tile
    r = ct.load(R, index=(row, 0), shape=(1, TILE_N))
    w = ct.load(W, index=(0,), shape=(TILE_N,))
    h = (x.astype(ct.float32) + r.astype(ct.float32)).astype(H.dtype) # round h to bf16 first
    hf = h.astype(ct.float32)
    ms = ct.sum(hf * hf, axis=1) / TILE_N                             # row reduction
    rstd = 1.0 / ct.sqrt(ms + eps)
    y = hf * rstd * w.astype(ct.float32)
    ct.store(H, index=(row, 0), tile=h)
    ct.store(Y, index=(row, 0), tile=y.astype(Y.dtype))

def fused(x, r, w, eps=1e-6):
    M, D = x.shape
    y, h = torch.empty_like(x), torch.empty_like(x)
    ct.launch(torch.cuda.current_stream(), (M, 1, 1), add_rmsnorm, (x, r, w, y, h, eps, D))
    return y, h

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="full"); a = ap.parse_args()
    L.rmsnorm_report("k2_rmsnorm_cutile", fused, 4096, 4096, ncu_once=(a.mode == "once"))
