# 16 · Stream-K and work stealing

One entry of `C = A @ B` must keep `6 × 5 + 2 × 7 = 44`. Put the terms at `k = 3` and `k = 7744`. The second belongs to step 121 of tile 148 in the chapter's example. Worker 11 gets that step, plus some work on another output. Why does it need two partial sums for eleven extra steps?

## Python

Run [lab.py](lab.py) from the repository root. Predict the last wave for 160 tiles and 148 workers.

```bash
python3 labs/ch16/lab.py
python3 labs/ch16/lab.py --worker 56
python3 labs/ch16/lab.py --tiles 148
```

The last 12 tiles contain `12 × 128 = 1,536` steps. Each worker gets ten, and workers 0–55 get one more. Worker 11 finishes tile 148 with steps 121–127 and starts tile 149 with steps 0–3. The two sums go to different outputs. Worker 56 gets only steps 104–113 of tile 152. At 148 tiles, every worker has exactly one full tile.

## CuTe Python

Can the scheduler move a whole tile and still produce the same output exactly once? After [GPU setup](../README.md#gpu-setup) on a B300, open `clc_dynamic_telemetry_kernel` in [cute.py](cute.py). Cluster Launch Control (CLC) lets a block claim another whole tile when it finishes early.

```bash
python3 labs/ch16/cute.py
```

Change `NUM_TILES` from 512 to 592 to give each static block four tiles. The first 24 static blocks still get all the long tiles. Compare the stolen tile count across runs. Every tile must be visited once and the maximum difference from the static output must be zero.

## Exercises

[Chapter 16](../../chapters/ch16.md) · [Problems](../../exercises/problems/ex16_megakernels_persistent_scheduling.md) · [Solution](../../exercises/solutions/ex16_megakernels_persistent_scheduling.py)

For problem 1, implement `schedule_wave_vs_streamk` and `busy_sm_skew_completion`. Which scheduler can share the work inside a single tile?

```bash
python3 -m pytest -q exercises/test_practice_ch16.py::test_ex16_wave_and_busy_sm_skew
```

Look for 136 idle slots with whole tiles and a maximum of 139 steps per worker with Stream-K. The CPU model assumes equal step times and leaves out the cost of merging partial sums.
