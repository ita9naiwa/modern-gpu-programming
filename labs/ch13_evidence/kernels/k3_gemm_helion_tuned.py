# origin: driver written for this book; imports the unchanged official helion matmul (kernels/official/helion_matmul.py) and
#         applies the config its autotuner printed in raw/h/k3_gemm_helion.log (so the tuned kernel runs without a new search).
import os, sys, argparse, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools")); sys.path.insert(0, os.path.join(HERE, "official"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.environ.get("B300_CACHE", "/tmp"), "triton_k3_helion_tuned"))
import torch, helion, b300lib as L
spec = importlib.util.spec_from_file_location("helion_matmul", os.path.join(HERE, "official", "helion_matmul.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="full"); a = ap.parse_args()
cfg = helion.Config(block_sizes=[256, 256, 32], epilogue_subtile=2, host_tensor_descriptors=True,
                    indexing=['tensor_descriptor', 'tensor_descriptor', 'tensor_descriptor'], l2_groupings=[64],
                    load_eviction_policies=['first', ''], loop_orders=[[1, 0]], num_stages=5, num_warps=8, pid_type='flat',
                    range_flattens=[None, True], range_multi_buffers=[None, None], range_num_stages=[0, 0],
                    range_unroll_factors=[0, 0], range_warp_specializes=[None, False])
M = N = K = 4096
A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
bound = m.matmul.bind((A, B)); bound.set_config(cfg)
print("helion config applied:", cfg)
if a.mode == "once":
    for _ in range(3): bound(A, B)
    torch.cuda.synchronize(); torch.cuda.nvtx.range_push("helion_tuned"); bound(A, B); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop()
else:
    L.gemm_report("k3_gemm_helion_tuned", lambda x, y: bound(x, y), M, N, K)
