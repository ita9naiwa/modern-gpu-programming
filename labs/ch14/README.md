# 14 · Ring all-reduce and communication overlap

When does a rank stop adding values and start copying them?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch14/lab.py
python3 labs/ch14/lab.py --ranks 8
```

With four ranks, rank 0 starts the all-gather by sending chunk 1 with the complete sum 2222. Rank 1 already contributed 20. Adding again would give 2242. Now count the sends in each phase for eight ranks. Why does each rank send 3.5 GB to reduce a 2 GB buffer?

## CuTe Python

On one B300, follow the [GPU setup](../README.md#gpu-setup) and run [cute.py](cute.py).

```bash
python3 labs/ch14/cute.py
```

This experiment isolates the cost of sharing SMs with a GEMM on one GPU. In `persistent_comm_cute_kernel`, find the two paths selected by `hbm_mode`. Compare their GEMM times for eight CTAs, then for 32. Check that `Uniq smid` equals the CTA count and that every GEMM matches the standalone result.

## Communication across GPUs

Use `python3 labs/ch14/model.py` for a CPU estimate with NumPy. With four GPUs and a CUDA build of PyTorch, run the [collectives example](collectives.py) with one process per GPU.

```bash
python3 -m torch.distributed.run --standalone --nproc_per_node=4 labs/ch14/collectives.py
```

## Exercises

In Problem 2, use `ring_allreduce_bytes` to predict the bytes sent per rank, then use `ring_allreduce_time_s` to estimate the transfer time at 720 GB/s.

```bash
python3 -m pytest -q exercises/test_practice_ch14.py::test_ex14_ring_allreduce
```

[Problems](../../exercises/problems/ex14_parallelism_sizing.md) · [Solution](../../exercises/solutions/ex14_parallelism_sizing.py) · [Chapter 14](../../chapters/ch14.md)
