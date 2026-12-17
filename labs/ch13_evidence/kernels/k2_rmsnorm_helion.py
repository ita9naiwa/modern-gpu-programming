# origin: written for this book, adapted from the official Helion example examples/rms_norm.py
#         (https://github.com/pytorch/helion/blob/main/examples/rms_norm.py) with a residual add and the saved bf16 h
import os, sys, argparse
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.environ.get("B300_CACHE", "/tmp"), "triton_k2_helion"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import torch, helion, helion.language as hl
import b300lib as L

@helion.kernel(static_shapes=True)
def add_rmsnorm(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    m, n = x.size()
    y = torch.empty_like(x)
    h_out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        h = (x[tile_m, :].to(torch.float32) + r[tile_m, :].to(torch.float32)).to(x.dtype)   # round to bf16 first
        hf = h.to(torch.float32)
        rstd = torch.rsqrt(torch.mean(hf * hf, dim=-1) + eps)
        y[tile_m, :] = (hf * rstd[:, None] * w[:].to(torch.float32)).to(y.dtype)
        h_out[tile_m, :] = h
    return y, h_out

def fused(x, r, w, eps=1e-6):
    return add_rmsnorm(x, r, w, eps)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="full"); a = ap.parse_args()
    x, r, w = L.rmsnorm_inputs(4096, 4096)
    bound = add_rmsnorm.bind((x, r, w, 1e-6))
    cfg = add_rmsnorm.config if getattr(add_rmsnorm, "config", None) else None
    fused(x, r, w); torch.cuda.synchronize()
    print("helion config used:", add_rmsnorm._bound_kernels if False else getattr(bound, "_config", None) or bound.config_spec)
    try:
        used = bound._config
    except Exception: used = None
    print("config object:", used)
    L.save_text("k2_rmsnorm_helion", "py", bound.to_triton_code(used) if used is not None else bound.to_triton_code(), sub="ir")
    L.rmsnorm_report("k2_rmsnorm_helion", fused, 4096, 4096, ncu_once=(a.mode == "once"))
    import glob
    cd = os.environ["TRITON_CACHE_DIR"]
    ptx = L.newest(f"{cd}/**/*.ptx"); cubin = L.newest(f"{cd}/**/*.cubin")
    print("triton cache ptx/cubin:", ptx, cubin)
    print("dump:", L.save("k2_rmsnorm_helion", ptx=open(ptx).read() if ptx else None, cubin=open(cubin, "rb").read() if cubin else None))
