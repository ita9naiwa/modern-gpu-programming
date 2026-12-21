# 04 · Asynchronous copy groups

A matrix multiply consumes eight input tiles in order, with room for four tiles at once. The first six results are right, but the last two sometimes use old data. Could removing a commit that moves no bytes cause this?

## Python

The CPU model checks readiness, without calculating any matrix products. A four-stage pipeline starts by committing three groups, one per tile. A wait allows the two newest groups to remain unfinished. Track the two newest groups at each wait, then run [lab.py](lab.py) from the repository root.

```bash
python3 labs/ch04/lab.py
python3 labs/ch04/lab.py --skip-empty
python3 labs/ch04/lab.py --skip-empty --wait 0
```

At tile 6 the default loop has nine commits. A wait that permits two pending groups guarantees seven complete groups, enough for tiles 0–6. Skip the empty commit and only six groups are guaranteed complete. Waiting for zero pending groups fixes the tail. That stricter wait drains all earlier groups. Only a fresh copy issued after the wait can overlap the current calculation.

## CuTe Python

If the input is 0 through 31, each lane adds one and reads the next lane’s result. What should lane 31 see? On a B300 with the [GPU setup](../README.md#gpu-setup), inspect `mbarrier_proxy_demo_kernel` in [cute.py](cute.py).

```bash
python3 labs/ch04/cute.py
```

Look for `mbarrier_proxy_demo_cute` and a maximum error of zero. Find `cp.async.commit_group` and `cp.async.wait_group` in the emitted PTX. This small kernel commits an empty group. The 32 lanes use a separate barrier before reading their neighbors. Trace lane 31 as it wraps to lane 0. It should read `0 + 1 = 1`, and the shift check should report zero error.

## Exercises

In [Problems](../../exercises/problems/ex04_ptx_proxy.md), solve Practice 4. Implement `async_pipeline_trace` in your copy of the [solution](../../exercises/solutions/practice_ch04.py). Predict the first unsafe tile for `--wait 3` and check the trace.

```bash
python3 -m pytest -q exercises/test_practice_ch04.py::test_practice_ch04_async_pipeline_bugs
```

[Chapter 4](../../chapters/ch04.md)
