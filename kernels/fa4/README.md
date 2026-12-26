# FlashAttention-4

Query 129 can see keys 0 through 129. Key 130 scores 32, higher than any visible key. Does it change the answer?

Read [the chapter](fa4.md) or open `index.html` in the download. Run these commands in this directory with standard Python.

```bash
python3 trace.py
python3 trace.py --future 1000
python3 trace.py --score 9
python3 check.py
```

**Exercise.** Predict which run changes the output. Raising the masked score to 1,000 leaves the result at 0.498941, or 0.499056 with FP16 weights. Raising the score of visible key 1 to 9 changes the latter to 0.499976.

For the optional array and gradient checks, install NumPy and run `python3 reference.py --check-arrays`.

## GPU setup

Use Linux with CUDA 13, CUDA-enabled PyTorch and the CUDA Toolkit on the path. The examples target an NVIDIA B300.

```bash
python3 -m pip install 'nvidia-cutlass-dsl[cu13]==4.9.0' apache-tvm-ffi
python3 fa4_simple.py
```

[The single-stage kernel](fa4_simple.py) runs both matrix products on Tensor Cores using TMEM. It supports SM100 and SM103. To check the pipelined implementation and backward pass, add the pinned package and run [the driver](fa4.py).

```bash
python3 -m pip install 'flash-attn-4==4.0.0b44'
python3 fa4.py --probe
python3 fa4.py --dense --seqlen 513
```

**Implementation notes.** For the underlying APIs and operand layouts see NVIDIA’s [CuTe DSL GEMM](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_1.py) and [FMHA](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/examples/python/CuTeDSL/cute/blackwell/kernel/attention/fmha/fmha.py#L993-L1028) ([BSD-3-Clause](https://github.com/NVIDIA/cutlass/blob/b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd/LICENSE.txt)). The reverse traversal, threshold and TMEM operand for PV follow the [FA4 forward implementation](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/flash_fwd_sm100.py) and [row update](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/flash_attn/cute/softmax.py#L378-L396) ([BSD-3-Clause](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/LICENSE)). Here S, P and U have separate TMEM ranges, all warps participate in softmax, and a block waits for each product before moving on.
