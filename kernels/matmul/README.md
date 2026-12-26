# Matmul

Only two products contribute to `C[17,2]`. The first adds `6 × 5` and the second adds `2 × 7`. A result of 14 tells us exactly which contribution went missing.

Read [the chapter](matmul.md) or open `index.html` in the download. Run these commands in this directory with standard Python.

```bash
python3 trace.py
python3 trace.py --k 128 --second 63
python3 trace.py --k 128 --second 64
python3 check.py
```

**Exercise.** Split the dot product into groups of 64 terms and reset the accumulator at the start of every group. Moving the second product from position 63 to 64 changes the wrong answer from 0 to 14. Keeping the running sum gives 44 both times.

## GPU setup

Use Linux with CUDA 13, CUDA-enabled PyTorch and the CUDA Toolkit on the path. The examples target an NVIDIA B300.

```bash
python3 -m pip install 'nvidia-cutlass-dsl[cu13]==4.9.0' apache-tvm-ffi
python3 gemm.py --probe
python3 gemm.py --size 2048 --bench
```

[The driver](gemm.py) checks the whole output matrix. It uses the kernels in [ladder.py](ladder.py) and two configurations of the bundled [NVIDIA dense GEMM](cute_blackwell_dense_gemm.py) for step 10. Keep these three files together.
