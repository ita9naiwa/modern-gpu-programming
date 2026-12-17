# ex03 · Chapter 3 · Coalescing, vector copies and warp collectives

Write the byte addresses for lanes 0 through 7. Circle each group of addresses in the same 32-byte sector, then extend the pattern to all 32 lanes.

> [Chapter 3 · Reading one channel of an NHWC tensor](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p01)

For help interpreting sector counts in a profiler report, see [Chapter 5](../../chapters/ch05.md).

[Chapter 3](../../chapters/ch03.md) · [Core solutions](../solutions/ex03_coalescing_reduction.py) · [Practice solutions](../solutions/practice_ch03.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part1.py -k ex03`.

> Model: Each lane of a warp reads 4 B once. A lane is one of the 32 threads of a warp, numbered 0 to 31. Count the **32 B sectors** (the smallest transfer unit for global memory) and the **128 B cache lines** that the warp fetches from DRAM. This assumes aligned DRAM access.
> The number of sectors depends only on the address arithmetic, so you can check it on paper. Give each answer as an integer, or as a decimal with three digits after the point.

---

## Problem 1: Hand calculation of sectors (★)

A kernel reads `float a[]`, where each element is 4 B. Lane `t` reads `a[base + t*stride]`. The value `base` is aligned to 128 B.

(a) When `stride = 1`, (b) when `stride = 2`, and (c) when `stride = 32`, how many sectors (sectors/warp) and how many cache lines (lines/warp) does one warp touch?

(d) What changes if `stride = 1` but the start address is off by 16 B?

Hint: The byte address of lane t is `4 B × t × stride`. Divide the address by 32 B/sector to get the sector number. Divide it by 128 B/line to get the line number.

Answer format: `answer = [(sectors, lines), …]` for cases a to d, in order. Implementation: `sectors_touched`, `lines_touched`, and `warp_addresses`.

## Problem 2: Hand calculation of efficiency (★)

Efficiency is the useful bytes divided by the bytes moved. Write it as a ratio from 0 to 1, or as a percent. What is the bandwidth efficiency for cases (a), (b), and (c) of Problem 1?

Hint: The useful bytes are `32 lanes/warp × 4 B/lane = 128 B/warp`. The bytes moved are `number of sectors (sectors/warp) × 32 B/sector`.

Answer format: `answer = (eff_a, eff_b, eff_c)`. Implementation: `efficiency`.

## Problem 3: Hand calculation of the AoS trap (★★)

An array of structures (AoS) stores each element as one struct. Here, `struct P { float x, y, z; }; P p[N];`. Each struct is 12 B. Lane `t` reads only `p[t].x`.

What is the number of sectors (sectors/warp) and the bandwidth efficiency (%) for this layout?

Then change the layout to a structure of arrays (SoA), with `float x[N], y[N], z[N]`. In SoA, each field has its own array. How do the sectors (sectors/warp) and the efficiency (%) change?

Hint: The start byte address of lane `t` is `12 B × t`. So the last lane (`t = 31`) reads byte offsets 372 to 375.

Answer format: `answer = (sectors, eff)`. Implementation: `aos_field_addresses` plus the functions from Problems 1 and 2.

## Problem 4: Hand calculation of a transpose write (★★)

Consider a simple kernel that transposes an FP32 matrix with N = 1024. Each element is 4 B.

The 32 lanes of one warp handle the same row `y`. Each lane sets `x = lane_id` (0 to 31), reads `in[y*N + x]`, and writes `out[x*N + y]`. How many sectors (sectors/warp) does one warp touch in its **write**?

If you move a 32 × 32 tile into shared memory (SMEM, the on-chip memory shared by a block) and then write the transposed tile, how many sectors/warp does the write touch?

Hint: Each time the lane index goes up by 1, the write address jumps by `4 B/element × N = 4,096 B`.

Answer format: `answer = (naive_sectors, tiled_sectors)`. Implementation: `transpose_sector_counts(n_cols)`.

## Problem 5: Coding a shuffle reduction trace (★★★)

A warp shuffle passes register values directly between the lanes of one warp without using shared memory.

Implement `shfl_down_trace(vals)` by applying `v[i] += shfl_down(v[i], off)` to 32 values for `offset = 16, 8, 4, 2, 1`. A lane that reads past the end of the warp gets its own value back. Return a list of length 6 holding the initial state and the state after each of the 5 steps.

Also implement `shfl_xor_reduce(vals)`. It uses a butterfly pattern. Each lane swaps values with a partner lane, selected by an XOR of the lane number, and adds them. At the end, every lane holds the final sum.

Check: For the input `[1]*32`, the final value of lane 0 is 32. The per-step values of lane 0 are `1, 2, 4, 8, 16, 32`.

Hint: With `shfl_down`, the sum collects in lane 0. With `shfl_xor`, the sum reaches every lane. The number of steps is `log2(32) = 5`.

Answer format: A state list and a list of length 32. Implementation: `shfl_down_trace`, `warp_reduce_sum`, and `shfl_xor_reduce`.

## Problem 6: Find the bug and code a block reduction (★★★)

The kernel below sums the values inside a warp and writes the result. With the input `[1, 2, …, 32]`, the expected sum is 528. But the kernel returns a wrong value.

```python
tidx, _, _ = arch.thread_idx()
v = gX[tidx]
for off in (16, 8, 4, 2, 1):
    v = v + arch.shuffle_sync_down(v, off)
if tidx == 31:
    gOut[0] = v      # ← ???
```

(a) Find the error. Compare the value from `buggy_warp_result` with the value from `warp_reduce_sum`.

(b) Implement `block_reduce(vals)`. It sums the values of a CTA of 256 threads. Each warp first computes a partial sum with `arch.shuffle_sync_down` and writes it to SMEM. Then all threads in the CTA reach the barrier `arch.sync_threads()`. After the barrier, warp 0 adds the partial sums with shuffles again.

Hint: Which lane holds the sum after `arch.shuffle_sync_down`? A 256-thread CTA has only 8 warps, so the second step has only 8 inputs. Fill the other lanes with 0.

Answer format: (a) one sentence. (b) `block_reduce(list(range(256))) == 32640`.

## Problem 7: Coding a warp scan (★★★★)

Implement `warp_inclusive_scan(vals)`. It returns the running sum, and each element includes itself. Use the Hillis-Steele parallel scan algorithm. It uses `arch.shuffle_sync_up(v, off)` to read values from lower lanes, with offsets 1, 2, 4, 8, and 16.

Also implement `warp_exclusive_scan(vals)`. Each element sums only the elements before it, and lane 0 gets 0.

Check: The inclusive scan of `[1]*32` is `[1, …, 32]`. Also, `hillis_steele_adds(32)` counts the additions. Compare that count with the 31 additions of a sequential scan.

Hint: At offset `off`, only the threads with `lane >= off` run `v[i] += v[i - off]`. So each step does `32 − off` additions. If you remove the condition `lane >= off`, the threads with `lane < off` get their own value back from `arch.shuffle_sync_up`. Then `v += v` doubles the value. This is the same effect as the bug in lane 31 of Problem 6.

Answer format: A list. `hillis_steele_adds(32) == 129`. Implementation: the three functions above.

## Problem 8: Hand calculation of a memory-bound reduction (★★)

A reduction sums `2^30` float values at 4 B/element, which totals 4 GiB (4.295 × 10^9 B). The kernel runs on the B300 with a vendor HBM bandwidth of 8 TB/s per GPU (`1 TB/s = 10^12 B/s`).

What is the theoretical lower bound for the time, in ms? Check: `4.295 × 10^9 B ÷ (8 × 10^12 B/s) = 0.000537 s = 0.537 ms`.

Hint: Each element is read from memory once and added. The memory bandwidth sets the time. The arithmetic time hides inside the memory transfer time.

Answer format: `answer = ms`, with three digits after the point. Implementation: `reduction_time_ms`.

---

## Practice problems

> Each link below opens the matching drill or practice problem in Chapter 3. The reference calculations use Python and NumPy.
> All problems use the B300 (SM103) as the reference GPU, with 148 SMs/GPU and 8 TB/s per GPU of peak HBM bandwidth (vendor value). The BF16 vector copy in chapter 1 measured 6,221.7 GB/s per GPU, which is 77.8 % of the vendor peak. The profiler logs in these problems are illustrative values.

```
# Run from the book root. No GPU is needed.
python3 -m pytest -q exercises/test_practice_ch03.py
```

### Practice 1 (★★): Why is a kernel that extracts one channel from an NHWC tensor so slow?

[Worked solution in Chapter 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p01)

A vision team builds a mask map from a float tensor `x` in NHWC (batch, height, width, channel) layout, where all 64 channels of one pixel sit next to each other in memory. The image has 4,096 × 4,096 pixels and `C = 64` channels.

The kernel copies only channel 0 in a single line of work. The profiler summary below is illustrative.

```python
@cute.kernel
def extract_ch0_kernel(gX: cute.Tensor, gOut: cute.Tensor, npix: cutlass.Int32):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    p = bidx * bdim + tidx                              # pixel index
    if p < npix:
        gOut[p] = gX[cutlass.Int64(p) * 64 + 0]         # channel 0 of pixel p
```

```
Kernel extract_ch0   Grid 65536 x 256   Duration 97 us
L1/TEX Global Load : requests 524,288   sectors 16,777,216   sectors/request 32.0
L1/TEX Global Store: requests 524,288   sectors  2,097,152   sectors/request  4.0
DRAM Throughput    : 77.8 % of peak (8 TB/s)
```

Questions.

(a) Explain, using addresses, why the load shows 32 sectors per request. Then compute the efficiency.

(b) How many bytes does the kernel move, and how many bytes does it need?

(c) If the read ran at 100 % efficiency, what is the ideal time and the speedup?

(d) What do you do if you cannot change the layout?

### Practice 2 (★★): Why 7 of 8 rows are slow on a 1001-pixel-wide image, and how much padding fixes it

[Worked solution in Chapter 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p02)

An image service runs a filter on a grayscale float image with width `W = 1001` and 1,001 rows. For each row, one warp reads 32 pixels at a time.

One contiguous GPU allocation (`torch.empty((1001, 1001), device="cuda", dtype=torch.float32)`) holds the image, starting on a 256 B boundary with no gap between rows. The profiler output below is illustrative.

```
L1/TEX Global Load: sectors/request  avg 4.78   (W = 1001, tail requests included; the same filter on a W = 1000 image measured 3.906 on B300, 97,125 sectors / 24,864 requests)
```

Questions.

(a) Show, row by row, how the average of 4.78 comes out.

(b) What is the efficiency?

(c) If you round the row pitch (the byte stride from the start of one row to the start of the next) up to a multiple of 128 B, what is the pitch in B/row? By what percentage does memory usage grow?

(d) Write the CuTe Python / `torch.as_strided` pitched-row indexing code (noting how the underlying CUDA Runtime `cudaMallocPitch` pads row strides to hardware alignment).

### Practice 3 (★★★): A reduction that hangs only at n = 1000: hunt the tail-warp bug

[Worked solution in Chapter 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p03)

A colleague ships a sum kernel. The report says that `n = 1,000,000` passes 100 runs in a row, while the unit test with `n = 1000` fails from time to time. The kernel launches 256 threads per block (CTA, Cooperative Thread Array), with one thread per element.

```python
@cute.kernel
def sum_bug_kernel(gX: cute.Tensor, gPartial: cute.Tensor, n: cutlass.Int32):
    smem = cutlass.utils.SmemAllocator()
    sWarp = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), 16)
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    bdim, _, _ = arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:                                             # (A) divergent guard skips tail threads!
        v = gX[i]
        for off in (16, 8, 4, 2, 1):
            v = v + arch.shuffle_sync_down(v, off)        # (B)
        lane = arch.lane_idx()
        wid = arch.warp_idx()
        if lane == 0:
            sWarp[wid] = v
        arch.sync_threads()                               # (C) barrier inside divergent branch!
        if wid == 0:
            v = sWarp[lane] if lane < 8 else cutlass.Float32(0.0)
            for off in (16, 8, 4, 2, 1):
                v = v + arch.shuffle_sync_down(v, off)
            if lane == 0:
                gPartial[bidx] = v
```

Questions.

(a1) `shuffle_sync_down` uses the full 32-lane mask (`0xffffffff`), while lanes 8 to 31 of some warp skipped the `if i < n:` body. Which warp is that? What does the last CTA look like for n = 1000 and for n = 1,000,000?

(a2) How many entries of `sWarp` remain unwritten? How does `arch.sync_threads()` inside `if i < n:` fail for n = 1,000,000 and for n = 1000?

(b) Why does n = 1,000,000 look fine? Is it really fine?

(c) Write the fixed CuTe Python kernel.

(d) What must each CTA sum be after the fix when all inputs equal 1?

### Practice 4 (★★★): Copy 3 billion floats: 16 B alignment, tail, grid size and Int32 overflow

[Worked solution in Chapter 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p04)

A training data pipeline copies `N = 3,000,000,003` `Float32` elements (12,000,000,012 B, or about 11.2 GiB) inside the GPU. Both input and output come from standard PyTorch GPU allocations aligned to 256 B.

The code review proposes a grid-stride loop (where each thread steps through the array by the total number of threads in the grid) on the B300 (148 SMs/GPU) with 256 threads/CTA and 8 CTAs/SM. Is that design sound?

(a) Show with numbers why the element index must use `cutlass.Int64` rather than `cutlass.Int32`.

(b) How many floats does the 128-bit (`4×Float32`) vector body handle, and how many does the scalar tail handle?

(c) If the CTA count is fixed at 1184, how many 128-bit (`4×Float32`) vector iterations does each thread run? Compare this with the CTA count needed when each thread handles one 16 B vector only.

(d) What is the lower bound on the time, and the time at an assumed efficiency of 0.8?

(e) How should you design the copy if the output slice arrives as `out[1:]` (shifted by +4 B off the 16 B boundary)?

### Practice 5 (★★★★): A 28 B particle struct: decide between AoS and SoA with data

[Worked solution in Chapter 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p05)

A particle simulator stores one particle as `struct P { float x, y, z, vx, vy, vz, m; };`, which is 7 floats or 28 B/particle. The simulation holds `2^24 = 16,777,216` particles in total.

Each step runs two kernels where lane `t` handles `p[t]`. The `integrate` kernel reads six fields (`x, y, z, vx, vy, vz`), and `mass_hist` reads only `m`.

A senior engineer argues that AoS (array of structures, storing all fields of one particle together) helps caching, while a junior engineer proposes switching to SoA (structure of arrays, giving each field its own array). Decide between them with numbers.

Use this model: L1 serves repeated requests to the same sector, so only distinct sectors go to DRAM. Remember that this L1 hit rate is an assumption you must measure on a real GPU.

(a) For AoS, how many sectors per warp does each kernel touch, and what is the efficiency?

(b) Repeat (a) for SoA.

(c) For one pass over 2^24 particles, what is the traffic in MiB, and what is the time at the B300 peak of 8 TB/s?

(d) What happens if you pad the struct to 32 B?

(e) Which layout do you recommend?

### Practice 6 (★★★★): Compact the elements that pass a test: build a warp-aggregated atomic yourself

[Worked solution in Chapter 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p06)

A recommender post-processing step must copy the elements with `gX[i] > thr` into a contiguous array `gOut`. There are N = 2^20 elements, and about 25 % of them pass. The current CuTe Python kernel runs one global atomic per passing thread: `if gX[i] > thr: pos = arch.atomic_add(gCounter.iterator, cutlass.Int32(1)); gOut[pos] = gX[i]`. People call it slow.

(a) Compare the number of global atomics of this code with the expected number when each warp uses one atomic.

(b) For a warp where only lanes 1, 4, 5, and 9 pass, give the ballot result, the rank of each lane, the leader, and the reserved range. The counter is 100.

(c) Write the complete kernel, including the tail.

(d) What does this method guarantee about the order of the output?

### Practice 7 (★★★★): "The sums differ by 15 %": an honest comparison of three float summation orders

[Worked solution in Chapter 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch03.html#ch02:p07)

A CI job turned red. It compares the sum of 2^24 = 16,777,216 FP32 values, all equal to `0.1f`, from three implementations. The FP32 value `0.1f` is exactly 0.10000000149011612, the closest float32 value to 0.1.

```
A  single-thread sequential loop (float32 accumulator) : 1935089.0
B  arch.atomic_add per thread (float32)                 : 1935089.0 (same as A)
C  fixed binary tree (float32)                          : 1677721.625
R  float64 reference                                    : 1677721.625
```

(a) What is the exact sum, and by what percent is A wrong?

(b) Explain with the FP32 spacing (ulp) why A is wrong by so much.

(c) Why is C exactly right?

(d) How do you fix the comparison rule of the CI?
