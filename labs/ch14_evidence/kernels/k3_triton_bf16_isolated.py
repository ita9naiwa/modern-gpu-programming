# origin: driver written for this book. The kernel and wrapper text is cut UNCHANGED from the official Triton tutorial 03
# (https://github.com/triton-lang/triton/blob/v3.7.1/python/tutorials/03-matrix-multiplication.py, tag v3.7.1, copy in kernels/official/triton_03_matmul.py):
# only the part before the tutorial's own unit test (which also runs an fp8 e5m2 512x512 problem and a sweep) is executed, so the
# only specialization compiled here is the bf16 4096^3 one. usage: k3_triton_bf16_isolated.py [full|once]
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import torch, triton, triton.language as tl, b300lib as L, tdump
mode = sys.argv[1] if len(sys.argv) > 1 else "full"
src = open(os.path.join(HERE, "official", "triton_03_matmul.py")).read()
cut = src.index("torch.manual_seed(0)")                       # the first top-level statement of the tutorial's unit test
import importlib.util, tempfile   # @triton.jit needs its source in a real file: write the cut text next to this driver and import it
part = os.path.join(os.environ.get("B300_CACHE", tempfile.gettempdir()), "triton_03_part.py"); open(part, "w").write(src[:cut])
spec = importlib.util.spec_from_file_location("triton_03_part", part); mod = importlib.util.module_from_spec(spec); sys.modules["triton_03_part"] = mod; spec.loader.exec_module(mod)
matmul, kern = mod.matmul, mod.matmul_kernel
M = N = K = 4096
g = torch.Generator(device="cuda").manual_seed(1)
a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g); b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16, generator=g)
c = matmul(a, b); torch.cuda.synchronize()                    # autotune happens here
best = kern.best_config
print("autotuner best config:", best)
if mode == "once":
    torch.cuda.nvtx.range_push("final4096"); c = matmul(a, b); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop(); raise SystemExit
BM, BN, BK = best.kwargs["BLOCK_SIZE_M"], best.kwargs["BLOCK_SIZE_N"], best.kwargs["BLOCK_SIZE_K"]
def is_timed_kernel(k):   # the specialization that ran: bf16 pointers, accumulator tile BMxBN fp32, the autotuner's warps/stages, and a K step of BK (the A tile in TTGIR is BMxBK bf16)
    t = k.asm["ttgir"]
    return ("!tt.ptr<bf16>" in t and f"tensor<{BM}x{BN}xf32" in t and f"{BM}x{BK}xbf16" in t
            and int(k.metadata.num_warps) == best.num_warps and int(k.metadata.num_stages) == best.num_stages)
k = tdump.dump(kern, "k3_gemm_triton_bf16", is_timed_kernel)
print("dumped kernel: BLOCK", BM, BN, BK, "shared", k.metadata.shared, "B (must be <= 233472 B/SM to launch)")
print("a/b element type in the dumped TTGIR:", [l.strip()[:120] for l in k.asm["ttgir"].split("\n") if "tt.func" in l][:1])
L.gemm_report("k3_gemm_triton_bf16", lambda x, y: matmul(x, y), M, N, K)
