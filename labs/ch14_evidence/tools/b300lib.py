"""Shared helpers for the ch14 B300 kernels (written for this book).
Env: B300_OUT = output root (contains ptx/ sass/ raw/ ...)."""
import os, subprocess, shutil, statistics, glob, sys, time
OUT = os.environ.get("B300_OUT", "/tmp/gbe-ch14-out")

def bench(fn, warmup=10, trials=7, reps=20):
    """median/min/max of ms per call. each trial = reps back-to-back calls timed with CUDA events on the current stream."""
    import torch
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(trials):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps): fn()
        b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) / reps)
    return statistics.median(ts), min(ts), max(ts), ts

def errs(a, ref):
    import torch
    a = a.double(); ref = ref.double()
    d = (a - ref).abs()
    return d.max().item(), (d.max() / ref.abs().max().clamp_min(1e-30)).item()

def fmt_bench(label, med, mn, mx, trials, reps, extra=""):
    return f"{label}: median {med*1e3:.3f} us [min {mn*1e3:.3f}, max {mx*1e3:.3f}] per call (warmup 10, {trials} trials x {reps} reps, CUDA events, stream-synchronised) {extra}"

def find_tool(name):
    p = shutil.which(name)
    if p: return p
    import triton
    c = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", name)
    return c if os.path.exists(c) else None

def sass_from_cubin(cubin_path, sass_path):
    """nvdisasm -g (line info) -c (clean) : the full SASS text; falls back to cuobjdump -sass."""
    nv = find_tool("nvdisasm")
    cmds = []
    if nv: cmds.append([nv, "-g", "-c", cubin_path])
    co = find_tool("cuobjdump")
    if co: cmds.append([co, "-sass", cubin_path])
    for c in cmds:
        r = subprocess.run(c, capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            with open(sass_path, "w") as f:
                f.write("// " + " ".join(c) + "\n" + r.stdout)
            return " ".join(c)
        err = r.stderr
    with open(sass_path, "w") as f: f.write("// FAILED: " + err)
    return "FAILED " + err

def save(name, ptx=None, cubin=None):
    os.makedirs(f"{OUT}/ptx", exist_ok=True); os.makedirs(f"{OUT}/sass", exist_ok=True)
    note = []
    if ptx is not None:
        if isinstance(ptx, bytes): ptx = ptx.decode()
        open(f"{OUT}/ptx/{name}.ptx", "w").write(ptx); note.append("ptx saved")
    if cubin is not None:
        cp = f"{OUT}/sass/{name}.cubin"
        open(cp, "wb").write(cubin)
        note.append("sass via " + sass_from_cubin(cp, f"{OUT}/sass/{name}.sass"))
    return note

def newest(globpat):
    fs = glob.glob(globpat, recursive=True)
    return max(fs, key=os.path.getmtime) if fs else None

def save_text(name, ext, text, sub="ir"):
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
    open(f"{OUT}/{sub}/{name}.{ext}", "w").write(text if isinstance(text, str) else text.decode())

def rmsnorm_ref(x, r, w, eps=1e-6):
    import torch
    h = (x + r)                              # bf16 add (rounded), same as every kernel stores
    hf = h.float()
    y = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    return y.to(x.dtype), h

def rmsnorm_inputs(M=4096, D=4096, seed=0):
    import torch
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16, generator=g)
    r = torch.randn(M, D, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16, generator=g)
    return x, r, w

def rmsnorm_report(name, fn, M, D, ncu_once=False):
    """fn(x,r,w)->(y,h). prints correctness + timing + traffic."""
    import torch
    x, r, w = rmsnorm_inputs(M, D)
    y, h = fn(x, r, w); torch.cuda.synchronize()
    if ncu_once: return
    yr, hr = rmsnorm_ref(x, r, w)
    ey = errs(y, yr); eh = errs(h, hr)
    out = [f"{name}: M={M} D={D} bf16, eps 1e-6"]
    out.append(f"check y vs reference (float32 math, bf16 h): max abs {ey[0]:.3e}, rel(max|ref|) {ey[1]:.3e}; h: max abs {eh[0]:.3e}")
    med, mn, mx, _ = bench(lambda: fn(x, r, w))
    nbytes = 4 * M * D * 2   # read x, r ; write y, h  (w and rstd are tiny)
    flops = 6 * M * D        # counted by hand: add, square, sum-add, 2 muls (+ small per-row work)
    out.append(fmt_bench("time", med, mn, mx, 7, 20))
    out.append(f"traffic model {nbytes/1e6:.1f} MB (x,r read + y,h written, bf16) -> effective {nbytes/(med*1e-3)/1e9:.0f} GB/s; "
               f"~{flops/1e6:.0f} MFLOP (6 FLOP/element, counted by hand) -> arithmetic intensity {flops/nbytes:.2f} FLOP/B")
    print("\n".join(out))

def gemm_report(name, fn, M=4096, N=4096, K=4096, ncu_once=False, dtype=None, extra_ref=True):
    """fn(a,b)->c with a (M,K), b (K,N) bf16. correctness vs torch.matmul (float32 accumulate), timing, TFLOP/s, FLOP/B, beside torch.matmul."""
    import torch
    dtype = dtype or torch.bfloat16
    g = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randn(M, K, device="cuda", dtype=dtype, generator=g); b = torch.randn(K, N, device="cuda", dtype=dtype, generator=g)
    c = fn(a, b); torch.cuda.synchronize()
    if ncu_once: return
    ref = torch.matmul(a.double(), b.double())
    e = errs(c.float(), ref)
    flop = 2 * M * N * K; byt = (M * K + K * N + M * N) * a.element_size()
    out = [f"{name}: M=N=K={M} {dtype} (inputs randn), FLOP = 2MNK = {flop/1e9:.1f} GFLOP, minimum traffic {byt/1e6:.1f} MB -> arithmetic intensity {flop/byt:.0f} FLOP/B",
           f"check vs float64 matmul: max abs {e[0]:.3e}, rel(max|ref|) {e[1]:.3e}"]
    med, mn, mx, _ = bench(lambda: fn(a, b), warmup=10, trials=7, reps=20)
    out.append(fmt_bench("time", med, mn, mx, 7, 20) + f" -> {flop/(med*1e-3)/1e12:.1f} TFLOP/s (median), {flop/(mx*1e-3)/1e12:.1f}..{flop/(mn*1e-3)/1e12:.1f} TFLOP/s (min..max time)")
    if extra_ref:
        tm, tn, tx, _ = bench(lambda: torch.matmul(a, b), warmup=10, trials=7, reps=20)
        out.append(fmt_bench("torch.matmul (cuBLAS) same shape", tm, tn, tx, 7, 20) + f" -> {flop/(tm*1e-3)/1e12:.1f} TFLOP/s; this kernel = {tm/med*100:.0f} % of torch.matmul")
    print("\n".join(out))
