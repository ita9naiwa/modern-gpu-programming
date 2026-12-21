# 08 · TMA barrier completion

Suppose a multiply needs `A[17,3] = 6` and `B[3,2] = 5` to add 30 to an output. Two 64×64 BF16 tiles share one barrier. If only A has arrived, the 6 is ready but the 5 could still be missing. Which wait protects the multiply?

## Python

Run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch08/lab.py
python3 labs/ch08/lab.py --expect 8192
python3 labs/ch08/lab.py --expect 32768
python3 labs/ch08/lab.py --a-first
```

Each 64 × 64 BF16 tile delivers 8,192 bytes. The default promise of 16,384 bytes lets `wait(0)` succeed after B arrives. Halve the promise and A alone releases the reader. Double it and the barrier still expects 16,384 bytes after B arrives. With `--a-first`, 8,192 bytes arrive before the producer announces any. The counter goes to −8,192, then to 8,192 when the producer adds 16,384. The wait succeeds after B arrives.

## CuTe Python

Would 8,192 bytes ever be the right count? On a B300, follow the [GPU setup](../README.md#gpu-setup) and find `tma_2d_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch08/cute.py
```

Count the tiles passed to `cute.copy` in this kernel. It loads just one, so `tx_count = CTA_M * CTA_N * 2` correctly promises 8,192 bytes here. Check that `03_tma_cute_2d` reports zero mismatches across 4,096 elements. Keep experiments with incorrect byte counts in the CPU model.

## Exercises

Try Problem 3 in [Problems](../../exercises/problems/ex08_mbarrier_pipeline.md). Implement `simulate_full_barrier` in the [solution file](../../exercises/solutions/ex08_mbarrier_pipeline.py). Use `--a-first` in the Python lab to check your phase sequence when the first tile arrives before the producer.

```bash
python3 -m pytest -q exercises/test_part2.py::test_ex08_full_barrier_needs_pending_and_tx_zero
```

[Chapter 8](../../chapters/ch08.md)
