#!/usr/bin/env python3
"""ch08_tcgen05_cute_dsl_b300.py -- the CuTe DSL (Python) tcgen05 / TMEM GEMM of Chapter 9 (`ch08` semantic ID), run on Blackwell B300.
Origin: official example, https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm.py
        (run unchanged by this wrapper; the wrapper only builds the command line and checks the result).
Verified on B300 (cc 10.3, sm_103a), driver 580.178.04, nvidia-cutlass-dsl 4.9.0 (+ libs-cu13 4.9.0), torch 2.13.0+cu130:
        logs in the B300 run record of the chapter.
    CUTLASS_DIR=/path/to/cutlass-checkout-at-that-commit python ch08_tcgen05_cute_dsl_b300.py [M N K]   (exit 0 and last line PASS)
What it shows: a 1-CTA tcgen05.mma GEMM (MMA tile 128x128, fp16 inputs, fp32 accumulator in TMEM) with TMA loads and an mbarrier
        pipeline, compared by the example itself against torch (--skip_ref_check is NOT passed); then the example's timing.
"""
import os
import subprocess
import sys

M, N, K = (int(x) for x in sys.argv[1:4]) if len(sys.argv) >= 4 else (4096, 4096, 4096)
root = os.environ.get("CUTLASS_DIR", "")
script = os.path.join(root, "examples/python/CuTeDSL/cute/blackwell/kernel/dense_gemm/dense_gemm.py")
if not os.path.exists(script):
    in_tree = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch17", "kernels", "cute_blackwell_dense_gemm.py")
    if os.path.exists(in_tree):
        script = in_tree
    else:
        sys.exit(f"missing {script}: set CUTLASS_DIR or keep labs/ch17/kernels/cute_blackwell_dense_gemm.py")
cmd = [sys.executable, script, "--ab_dtype", "Float16", "--c_dtype", "Float16", "--acc_dtype", "Float32",
       "--mma_tiler_mn", "128,128", "--cluster_shape_mn", "1,1", "--mnkl", f"{M},{N},{K},1",
       "--warmup_iterations", "10", "--iterations", "20", "--tolerance", "1e-01"]
print("$", " ".join(cmd), flush=True)
r = subprocess.run(cmd, capture_output=True, text=True)
out = (r.stdout or "") + (r.stderr or "")
print("\n".join(l for l in out.splitlines() if "DSLDeprecationWarning" not in l and not l.startswith("  ")))
ok = r.returncode == 0 and "PASS" in out
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
