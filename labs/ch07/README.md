# 07 · GEMM thread mapping

A projection after [RMSNorm](../ch10/) computes `C = A @ B`. Give it two 512×512 matrices. Set `A[17,3] = 6`, `B[3,2] = 5`, `A[17,67] = 2` and `B[67,2] = 7`. With every other entry zero, the only nonzero result must be `C[17,2] = 44`.

In the final kernel, each input tile spans 64 positions along the dot product. The first tile contributes 30, the second adds 14 and the last six add zero. The input slots can be reused after each multiply finishes reading them. The output in tensor memory must survive until all eight updates are done.

## Follow the two products

Which lanes deliver the 2 and the 7 if both move one position to the right along the dot product? From the repository root, run the [CPU trace](trace.py) with Python 3.9 or later. The [tests](../../exercises/test_gemm_path.py) use the [exercise environment](../README.md#python).

```bash
python3 labs/ch07/trace.py
python3 labs/ch07/trace.py --k 128
python3 labs/ch07/trace.py --k 128 --second 68
python3 -m pytest -q exercises/test_gemm_path.py
```

At `k=3` and `k=67` the products are `6*5` and `2*7`. Expect `C[17,2]=44`. A reset every 64 elements leaves 14 at length 128, then zero at length 512. Moving the second product to 68 shifts the input lanes to 6 and 10 while leaving the output in lane 5. Shorter lengths and `--second` are CPU experiments.

| Step | Where to look | Check before moving on |
|---|---|---|
| 1, 2 | `launch_naive` and `launch_coalesced` in [cute.py](cute.py) | The owner changes from thread 81 to 546. Count the sectors with [lab.py](lab.py). |
| 3 | `sgemm_smem_kernel` | Which two threads write the values that thread 546 reads? What does each barrier protect? |
| 4, 5 | `sgemm_1d_blocktile_kernel` and `sgemm_2d_blocktile_kernel` | Find `res[1]` in thread 130, then `acc[1,2]` in thread 32. |
| 6 | `sgemm_2d_vec4_kernel` | Thread 34 writes the 6 to `sA[3,17]`. Verify offset 401. |
| 7 | `warp_tile` in [gemm.py](gemm.py) | Thread 8 owns columns 2 and 18 in the same row. Check `j=2` and `j=6`. |
| 8 | `sgemm_2d_dbuf_kernel` | Return to step 6’s 256 threads. A stays in row order. Look for slot 0 on tiles 0 and 8. |
| 9 | `bf16_warp_mma_kernel` | The same two contributions are now in slots 0 and 1. Trace the [swizzle](../ch06/), matrix load and warp MMA. |
| 10a, 10b | `DenseGemmKernel.kernel` and `epilogue_tma_store` in [the bundled kernel](cute_blackwell_dense_gemm.py) | Follow [slot release](../ch08/) separately from the [TMEM accumulator](../ch09/). |

## Compare all ten steps on B300

Does every mapping store the same 44 and all 262,143 zeros? Use the [GPU setup](../README.md#gpu-setup). Keep `gemm.py`, `cute.py` and `cute_blackwell_dense_gemm.py` together. The driver uses full square tiles, so choose a positive multiple of 256.

```bash
python3 labs/ch07/gemm.py --steps 1 2 3 --probe
python3 labs/ch07/gemm.py --steps 4 5 6 7 8 --probe
python3 labs/ch07/gemm.py --steps 9 10a 10b --probe
python3 labs/ch07/gemm.py --probe
```

The fourth command checks all the steps in one call. The 512 probe requires exact agreement everywhere. A correct run prints `max_abs=0.000e+00` in every row.

Which changes help on dense inputs? To repeat the [Chapter 9](../../chapters/ch09.md) procedure after the checks, time the larger problem.

```bash
python3 labs/ch07/gemm.py --size 2048 --bench
```

In the dense run, inputs round once to BF16. Steps 1–8 read FP32 expansions. Steps 9–10b read BF16 and a prepacked B. All write FP32. The absolute error limit is 0.001 with zero relative tolerance.

On the recorded B300 run, step 6 took 466.69 µs, step 7 took 654.78 µs and step 8 took 879.26 µs. Explain why neither comparison isolates a single change. For 9, 10a and 10b, the medians were 105.22, 27.71 and 24.48 µs. Each uses nine single-call event intervals after three warm-ups. Compilation, packing and the reference are outside the timer.

Continue with [FlashAttention-4](../ch11/). What would change if a second GEMM needed a softmax of the first result?

## Python

Which warp writes `C[17, 2]` when the lane index selects the row? What changes when it selects the column?

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch07/lab.py
python3 labs/ch07/lab.py --pitch 4097
```

The output moves from warp 2, lane 17 to warp 17, lane 2. With 4,096 FP32 words per row, the second warp reads 32 adjacent words of B in four 32-byte sectors. Padding shifts row 3 by three words within its first sector. Only five words fit there, so the last three land in a fifth sector.

## CuTe Python

On a B300, follow the [GPU setup](../README.md#gpu-setup) with `ptxas` on your path. Compare `sgemm_naive_kernel` and `sgemm_coalesced_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch07/cute.py
```

At `N=4096`, compare the median times of `1_naive` and `2_coalesced`. The mapping changes, but both kernels must keep `max_err` below 0.01 against the FP32 reference. This original driver skips step 7 and generates separate inputs and BF16 outputs for step 10. For matched FP32 stores use `gemm.py` above. Only step 10 needs the bundled NVIDIA [Blackwell GEMM](cute_blackwell_dense_gemm.py) beside `cute.py`.

## Exercises

Try Problem 2 in [Problems](../../exercises/problems/ex07_gemm_tiling.md). Implement `tile_ai` in the [solution file](../../exercises/solutions/ex07_gemm_tiling.py). Why do steps 1 and 2 have the same arithmetic intensity in this model despite the different sector counts?

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex07_tile_ai
```

[Chapter 7](../../chapters/ch07.md)
