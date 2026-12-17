# origin: driver written for this book. It imports the unchanged official examples in kernels/official/ and times/dumps them.
# usage: k3_gemm_official_driver.py {triton|helion|cutile|tilelang|tilelang_tcgen05} [--mode full|once]
import os, sys, argparse, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools")); sys.path.insert(0, os.path.join(HERE, "official"))
tool = sys.argv[1]
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.environ.get("B300_CACHE", "/tmp"), f"triton_k3_{tool}"))
import torch, b300lib as L
def load(fn):
    spec = importlib.util.spec_from_file_location(fn[:-3], os.path.join(HERE, "official", fn)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
ap = argparse.ArgumentParser(); ap.add_argument("tool"); ap.add_argument("--mode", default="full"); a = ap.parse_args()
name = f"k3_gemm_{tool}"; once = a.mode == "once"
M = N = K = 4096
if tool == "triton":
    m = load("triton_03_matmul.py"); fn = lambda x, y: m.matmul(x, y)
elif tool == "helion":
    m = load("helion_matmul.py"); fn = lambda x, y: m.matmul(x, y)
elif tool == "cutile":
    import cuda.tile as ct
    m = load("cutile_MatMul.py")
    tm, tn, tk = 128, 256, 64
    def fn(x, y):
        c = torch.empty(x.shape[0], y.shape[1], device="cuda", dtype=x.dtype)
        grid = (ct.cdiv(x.shape[0], tm) * ct.cdiv(y.shape[1], tn), 1, 1)
        ct.launch(torch.cuda.current_stream(), grid, m.matmul_kernel, (x, y, c, tm, tn, tk)); return c
elif tool == "tilelang":
    m = load("tilelang_example_gemm.py")
    import tilelang
    fn = lambda x, y: m.matmul(x, y, 128, 256, 64)   # official kernel is @tilelang.jit and takes the tensors (fp16 default dtype)
elif tool == "tilelang_tcgen05":
    m = load("tilelang_gemm_tcgen5mma.py"); raise SystemExit("see script")
L.gemm_report(name, fn, M, N, K, ncu_once=once, dtype=torch.float16 if tool == "tilelang" else None)
