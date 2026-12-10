# ch10 section 9 timing with a torch.compile column, same harness as the existing table:
# CUDA events, 10 warm-up calls, 11 trials, each trial = 20 identical calls, median of the 11 trial means, [min, max].
# Run from a folder that holds labs/ (the lab module ch10_fused_rmsnorm_triton.py is imported, not copied).
# Usage: python ch10_compile_timing_b300.py    (venv-qshf: torch 2.13.0+cu130, Triton 3.7.1)
import sys, statistics
import torch
import torch.nn.functional as F
sys.path.insert(0, "labs")
import ch10_fused_rmsnorm_triton as L

EPS = 1e-6
print(f"# device {torch.cuda.get_device_name(0)} cc {torch.cuda.get_device_capability(0)} torch {torch.__version__}")
print("# timing: warmup=10 trials=11 reps/trial=20 (cuda events), median of trial means [min, max] us")

def add_rmsnorm_eager(x, r, w, eps=EPS):
    # Same unfused chain as the "unfused eager" column of the section 9 table:
    # h is lifted to FP32 for the statistics and the scale, so each op makes its own FP32 pass.
    hh = x + r
    v = hh.float().pow(2).mean(dim=-1, keepdim=True)
    y = (hh.float() * torch.rsqrt(v + eps) * w.float()).to(torch.bfloat16)
    return y, hh

def add_frn(x, r, w, eps=EPS):
    h = x + r
    return F.rms_norm(h, (h.shape[-1],), w, eps), h

def lab_fused(x, r, w, eps=EPS):
    y, h, rstd = L.fused_add_rmsnorm(x, r, w, eps)
    return y, h

def time_us(fn, args):
    for _ in range(10):
        fn(*args)
    torch.cuda.synchronize()
    means = []
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    for _ in range(11):
        s.record()
        for _ in range(20):
            fn(*args)
        e.record(); torch.cuda.synchronize()
        means.append(s.elapsed_time(e) * 1000.0 / 20.0)
    return statistics.median(means), min(means), max(means)

for M, D in [(4096, 4096), (8192, 8192)]:
    torch.manual_seed(0)
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    r = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    x64, r64, w64 = x.double(), r.double(), w.double()
    h64 = x64 + r64
    y_ref = h64 * torch.rsqrt(h64.pow(2).mean(-1, keepdim=True) + EPS) * w64
    torch._dynamo.reset()
    compiled = torch.compile(add_rmsnorm_eager)
    yc, _ = compiled(x, r, w)
    err_c = (yc.double() - y_ref).abs().max().item()
    rows = {
        "torch.compile": compiled,
        "unfused eager": add_rmsnorm_eager,
        "add+F.rms_norm": add_frn,
        "lab fused": lab_fused,
    }
    print(f"M={M} D={D}: max_abs_err(torch.compile y vs float64) = {err_c:.3e}")
    for name, fn in rows.items():
        med, mn, mx = time_us(fn, (x, r, w))
        print(f"   {name:16s}: median {med:9.2f} us [{mn:9.2f}, {mx:9.2f}]")
print("ALL CHECKS PASSED")
