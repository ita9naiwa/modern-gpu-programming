# 03 · Memory coalescing

Read the first channel of 64 pixels with eight FP32 channels each. The packed output should be the same as `pixels[::8]` for a flat input with all eight channels of each pixel together. That is 64 four-byte readings, or 256 useful bytes. Would you still request only 256 bytes from memory?

## Python

Start with the channel already packed. Each of two 32-lane warps reads one FP32 value per lane. A 32-byte sector holds eight values. How can the two loads request ten sectors while touching only nine? Sketch the two ranges of byte addresses, then run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch03/lab.py
python3 labs/ch03/lab.py --offset 1
python3 labs/ch03/lab.py --stride 8
```

An offset of one float moves the ranges to bytes 4–131 and 132–259. The first warp requests sectors 0–4 and the second requests 4–8. Both include sector 4, so the two instructions request **320 bytes** for 256 bytes of data. A cache hit can save a fetch.

With `--stride 8`, each reading begins 32 bytes after its neighbor. All 64 readings come from different sectors, so the requests now cover 2,048 bytes. Both calculations count sectors requested by the warps. HBM traffic depends on cache hits.

## CuTe Python

Does an eightfold increase in requested bytes give an eightfold increase in time? For the optional timing on a B300 with the [GPU setup](../README.md#gpu-setup), find `read_stride_pair_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch03/cute.py
```

Compare the two `stride_pair` rows. Both read 256 MiB of useful values. Changing the stride from 1 to 8 grows the allocation to 2,048 MiB and puts each lane in a separate sector. Use the median time in each row to recompute the useful bandwidth.

Divide 268,435,456 by the median in milliseconds and by one million to get GB/s. In the separate `filter_gt` check, look for `multiset-equal=1`. The script sorts both sets of passing readings so a different order of warp reservations still passes.

## Exercises

In [Problems](../../exercises/problems/ex03_coalescing_reduction.md), solve Problem 1. Implement `sectors_touched` and `lines_touched` in your copy of the [solution](../../exercises/solutions/ex03_coalescing_reduction.py). The last case starts 16 bytes into a line. Which `--offset` gives that address?

```bash
python3 -m pytest -q exercises/test_part1.py::test_ex03_sector_counts
```

[Chapter 3](../../chapters/ch03.md)
