# RMSNorm

How can changing the last input change the first output? In the row `[3, 0, 0, 0, 4]`, all five outputs use the same mean square, `(9 + 16) / 5`. The first output is about 1.34164, or 1.34375 after rounding to BF16.

Read [the chapter](rmsnorm.md) or open `index.html` in the download. Run these commands in this directory with standard Python.

```bash
python3 trace.py --stage naive
python3 trace.py --stage block --width 33 --other 31
python3 trace.py --stage block --width 33 --other 32
python3 check.py
```

**Exercise.** Moving the 4 one column to the right puts it in a different warp. Predict which two partial sums change. The first warp holds 25 in the first case and only 9 in the second. Both rows still need the full sum of 25.

## GPU setup

Use Linux with CUDA 13, CUDA-enabled PyTorch and the CUDA Toolkit on the path. The examples target an NVIDIA B300.

```bash
python3 -m pip install 'nvidia-cutlass-dsl[cu13]==4.9.0' apache-tvm-ffi
python3 rmsnorm.py --shape 7 2051 --check-only
python3 fused.py
python3 interleaved.py
```

[The driver](rmsnorm.py) compares six implementations. The last three columns of a 2,051-element row expose incorrect handling of a partial load. [The fused implementation](fused.py) also checks wider rows, gradients and graph replay. [The fixed-width kernel](interleaved.py) visits a row in 16 passes, with one scalar per thread at each step.
