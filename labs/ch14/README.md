# 14 · Ring all-reduce and communication overlap

Four GPUs contribute 2, 20, 200 and 2,000 at the same position of a gradient. Each GPU should get 2,222 back. If one reads 2,242, which contribution was counted twice? When does a rank stop adding values and start copying them?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch14/lab.py
python3 labs/ch14/lab.py --ranks 8
```

With four ranks, rank 0 starts the all-gather by sending chunk 1 with the complete sum 2222. Rank 1 already contributed 20. Adding again would give 2242. Now count the sends in each phase for eight ranks. Why does each rank send 3.5 GB to reduce a 2 GB buffer?

## CuTe Python

Can a GEMM slow down even when the competing kernel sends nothing to another GPU? On one B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch14/cute.py
```

This experiment isolates the cost of sharing SMs with a GEMM on one GPU. In `persistent_comm_cute_kernel`, find the two paths selected by `hbm_mode`. Compare their GEMM times for eight CTAs, then for 32. Check that `Uniq smid` equals the CTA count and that every GEMM matches the standalone result.

## Communication across GPUs

Does the same ring work on 240 elements per rank? Use `python3 labs/ch14/model.py` for a CPU estimate with NumPy. Look for 360 elements sent at four ranks and 420 at eight. The 86 and 122 ms timelines use eight gradient buckets. With four GPUs and a CUDA build of PyTorch, run the [collectives example](collectives.py) with one process per GPU.

```bash
python3 -m torch.distributed.run --standalone --nproc_per_node=4 labs/ch14/collectives.py
```

The group sums should be 10 and 20. Rank 0 receives the value 400 at index 0 from rank 3 in the separate peer-copy test. Check for a zero difference on both decode inputs before comparing replay times.

## Exercises

In Problem 2, use `ring_allreduce_bytes` to predict the bytes sent per rank, then use `ring_allreduce_time_s` to estimate the transfer time at 720 GB/s.

```bash
python3 -m pytest -q exercises/test_practice_ch14.py::test_ex14_ring_allreduce
```

For 2 GB on eight ranks, expect 3.5 GB sent per rank and about 4.86 ms with no startup delay.

[Problems](../../exercises/problems/ex14_parallelism_sizing.md) · [Solution](../../exercises/solutions/ex14_parallelism_sizing.py) · [Chapter 14](../../chapters/ch14.md)
