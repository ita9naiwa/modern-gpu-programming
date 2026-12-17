# origin: driver written for this book around the UNCHANGED official Triton tutorial 06 fused attention
# (https://github.com/triton-lang/triton/blob/v3.7.1/python/tutorials/06-fused-attention.py, tag v3.7.1; copy kernels/official/triton_06_fused_attention.py).
# The online-softmax loop (m_i, l_i, acc update) is `_attn_fwd_inner` in that file. usage: k4_triton_attention_isolated.py [full|once]
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import torch, b300lib as L, tdump
mode = sys.argv[1] if len(sys.argv) > 1 else "full"
spec = importlib.util.spec_from_file_location("fa", os.path.join(HERE, "official", "triton_06_fused_attention.py")); fa = importlib.util.module_from_spec(spec); spec.loader.exec_module(fa)
Z, H, N, D = 4, 32, 4096, 64
torch.manual_seed(20)
q, k, v = (torch.empty((Z, H, N, D), dtype=torch.float16, device="cuda").normal_(0.0, 0.5) for _ in range(3))
sm = 0.5
f = lambda: fa.attention(q, k, v, False, sm, False)
o = f(); torch.cuda.synchronize()
if mode == "once":
    torch.cuda.nvtx.range_push("final_attn"); o = f(); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop(); raise SystemExit
ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=sm)
e = L.errs(o, ref); print(f"k4_triton_attention: Z={Z} H={H} N={N} d={D} fp16 non-causal: max abs err vs torch SDPA {e[0]:.3e}, rel {e[1]:.3e}")
kern = fa._attn_fwd; best = getattr(kern, "best_config", None); print("autotuner best config:", best)
tdump.dump(kern, "k4_triton_attention", (lambda kk: int(kk.metadata.num_warps) == best.num_warps and int(kk.metadata.num_stages) == best.num_stages) if best else (lambda kk: True))
flop = 4 * Z * H * N * N * D
for label, fn in (("triton tutorial 06", f), ("torch SDPA", lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=sm))):
    med, mn, mx, _ = L.bench(fn, warmup=5, trials=7, reps=10)
    print(L.fmt_bench(label, med, mn, mx, 7, 10, f"-> {flop/(med*1e-3)/1e12:.1f} TFLOP/s (FLOP = 4*Z*H*N^2*d = {flop/1e9:.1f} GFLOP)"))
