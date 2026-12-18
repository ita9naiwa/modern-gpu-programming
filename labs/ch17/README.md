# 17 · Copy width and thread ownership

Which thread loads BF16 element 9 when a 128-bit load becomes eight scalar loads?

## Python

Run [lab.py](lab.py) from the repository root. Trace the first load of warp 0 in each layout.

```bash
python3 labs/ch17/lab.py
python3 labs/ch17/lab.py --div 1
python3 labs/ch17/lab.py --element 1023
```

Thread 1 reads elements 8–15 together in the wide layout. In the scalar layout, thread 9 reads element 9, then 137, then 265. Both layouts fill each 32-byte sector they touch. A full warp requests 16 sectors on its first wide load and two on its first scalar load.

## CuTe Python

After [GPU setup](../README.md#gpu-setup) on a B300, open `CuteAddRMSNorm.kern` in [cute.py](cute.py). This kernel chooses the copy width explicitly.

```bash
python3 labs/ch17/cute.py
```

The row now has 4,096 elements and 128 threads. Predict how many groups each thread copies at 128 bits and at 16 bits. Check for four groups of eight and 32 groups of one. Both runs must reproduce the BF16 residual exactly and pass the row scale and normalized output checks.

## Exercises

[Chapter 17](../../chapters/ch17.md) · [Problems](../../exercises/problems/ex17_gpu_compiler_internals.md) · [Solution](../../exercises/solutions/practice_ch17.py)

For problem 6, implement `p6_divisibility_vector_width` and predict the load instruction for each layout.

```bash
python3 -m pytest -q exercises/test_practice_ch17.py::test_practice_ch17_p6_divisibility
```
