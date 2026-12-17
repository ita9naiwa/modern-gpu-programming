# ex08 · Chapter 8 · Pipeline stages, barrier phases and deadlocks

Make one column for each buffer slot. As you move from iteration 3 to 4, record which slot is reused and which phase its reader expects.

> [Chapter 8 · Tracing missing bytes in an mbarrier wait](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p03)

[Chapter 8](../../chapters/ch08.md) · [Core solutions](../solutions/ex08_mbarrier_pipeline.py) · [Practice solutions](../solutions/practice_ch08.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part2.py -k ex08`.

Solve each problem on paper first. Then check yourself against the values that the functions return. Every simulation here is a simple CPU model of the hardware rules.

An **mbarrier** is a barrier object in shared memory (SMEM). It counts thread arrivals and the bytes that the Tensor Memory Accelerator (TMA, the hardware tile-copy engine) still has to deliver. Its **phase bit** flips each time a phase finishes, which happens when the pending arrival count is 0 and the **tx-count** (the number of bytes still to arrive) is 0 B.

---

## Problem 1 (easy): Stage number and phase bit

In a circular buffer with `S = 4` stages, the k-th iteration (counting from 0) uses one slot. Each slot is reused once every S iterations, and each reuse flips the phase bit once. Find the slot and the phase bit for each iteration.

(a) k = 11, (b) k = 13, (c) k = 4.

- Hint: The same slot is used again after S iterations, and the phase flips each time.
- Implementation: `stage_and_phase(k, stages) -> (stage, phase)`.
- Self-check format: A `(stage, phase)` tuple, such as `(2, 1)`. This example value is not the answer to (a) to (c).

## Problem 2 (easy): How many stages fit in SMEM?

An A tile is 128 × 64 BF16 (2 B per element), and a B tile is 256 × 64 BF16. The SMEM limit is 227 KiB/CTA (232,448 B/CTA). Reserve 32,768 B/CTA for the epilogue (the final step that writes output tiles out).

(a) Find the bytes per stage (B/stage). This is the `expect_tx` value, which tells the mbarrier how many bytes to expect. (b) Find the maximum number of stages per CTA (stages/CTA).

- Hint: Tile size (B) = rows × columns × 2 B/element.
- Implementation: `max_stages(a_tile_bytes, b_tile_bytes, smem_limit=232448, reserve=32768)`.
- Self-check format: One integer (the number of stages). Work out (a) by hand.

## Problem 3 (medium): Pending arrival count and tx-count of a full barrier

A full barrier is an mbarrier that tells the consumer that the producer has finished loading a tile. Its initial arrival count is `init_count = 1`. The following events happen in order:

`arrive_expect_tx(16384)` (16,384 B), then `complete_tx(8192)` (8,192 B), then `complete_tx(8192)` (8,192 B).

Write the phase bit right after each event.

- Hint: The phase flips only when the pending arrival count is 0 **and** the tx-count is 0 B. If only one of them is 0, the phase does not flip. The pending arrival count is the number of arrivals that are still missing, and the tx-count is the number of bytes that have not arrived yet.
- Implementation: `simulate_full_barrier(init_count, events) -> [phase, ...]`. The events are `("arrive_expect_tx", n)`, `("complete_tx", n)`, and `("arrive",)`.
- Self-check format: A list of three 0 or 1 values.

## Problem 4 (medium): When does `try_wait.parity` succeed?

Take a newly initialized barrier, whose current phase bit is 0.

(a) If the consumer waits on parity 0, does the wait pass or block? (b) If the producer waits on parity 1 for an empty barrier, what happens? An empty barrier tells the producer that the consumers have used the tile and freed the slot. (c) After the first phase finishes (the bit is now 1), what happens if you wait on parity 0?

Then explain in one sentence why the producer's first wait uses parity 1.

- Hint: Parity P asks whether the phase that had bit value P has finished. Once it finishes, the current bit is no longer P.
- Implementation: `wait_succeeds(current_phase, wait_parity) -> bool`.
- Self-check format: Three True or False values for (a), (b), and (c).

## Problem 5 (hard): Find the bug: deadlock and race

The function `simulate_pipeline(num_iters, stages, empty_count, consumer_arrivals, producer_parity_fix, consumer_parity_fix)` runs a producer and consumer circular buffer. It returns `{"status": "ok" | "deadlock" | "race", ...}`. For each of the four settings below, write the result and the **cause**. Use `num_iters=16, stages=4`.

1. All defaults.
2. The producer waits on the empty barrier with `parity = round & 1` (`producer_parity_fix=False`).
3. `empty_count=2`, but each consumer arrives only once per slot (`consumer_arrivals=1`).
4. The consumer waits on the full barrier with the opposite parity (`consumer_parity_fix=False`).

- Hint: A deadlock means both sides wait forever for each other. A race means a wait passes **too early**, so the consumer reads old data.
- Implementation: Read this function. Predict the result dict of each of the four calls as `status`, `producer_k`, and `consumer_k`. Then check your prediction.
- Self-check format: Four `(status, producer_k, consumer_k)` tuples.

## Problem 6 (hard): How much slower is the pipeline when there are too few stages?

Loading one tile takes `t_load = 8` abstract time units per tile. One matrix multiply-accumulate (MMA) takes `t_mma = 2` abstract time units per tile. There are 6 tiles in total.

(a) Find the time when the last MMA finishes if `stages = 2`. (b) Find the same time if `stages = 8`. (c) For 100 tiles, find the minimum number of stages that completely hides the load latency. Then check whether the total time is really `t_load + 100·t_mma` at that stage count.

- Hint: A slot is freed only after the MMA of its tile finishes. So `start_k = max(start_{k-1}, mma_done_{k-S})`.
- Implementation: `pipeline_total_time(num_tiles, stages, t_load, t_mma)` and `min_stages_to_hide_latency(t_load, t_mma)`.
- Self-check format: Two numbers for (a) and (b). For (c), one integer and the total time.

---

## Practice problems

> The eight problems below cover the five pipeline drills and three longer problems in Chapter 8. Use the links beside the problems to compare your reasoning with the worked solutions.
> The calculation functions are in `exercises/solutions/practice_ch08.py`. Tests: `python3 -m pytest -q exercises/test_practice_ch08.py` from the book root (the consistency test checks the key numbers of all 8 practices).

```bash
python3 -m pytest -q exercises/test_practice_ch08.py
```

The hardware values are for the B300. The problems use 148 SMs/GPU, 65,536 32-bit registers/SM, and 227 KiB/CTA (232,448 B/CTA) of SMEM, which is the opt-in maximum.

All capacities use 1 KiB = 1,024 B. The logs and reports are teaching examples, and the time values use abstract time units.

### Practice 1 (★★): A `cp.async.wait_group` value raised for more overlap: checking the numbers of a 4-stage cp.async loop

[Worked solution in Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p01)

A teammate turned the double-buffer loop from section 2 into a 4-stage loop. A stage is one buffer slot in the pipeline, and each stage holds one tile.

A commit group is the set of copies that one commit call closes. Before the loop starts, the prologue issues tiles 0, 1, and 2, with one commit group each. That makes 3 groups.

Each loop step runs three actions in order. First it calls `arch.cp_async_wait_group(N)`, which lowers to `cp.async.wait_group N` from section 2. Then it reads tile k. Then it issues and commits tile k + 3 (`arch.cp_async_commit_group()`). When no tiles are left, the step still commits a group, so the group count stays consistent. Tile t sits in group t + 1.

The teammate then raises N from 2 to 3 to get more overlap. After this change, the results are wrong from time to time.

(a) At the wait of iteration k, how many groups are committed? Which groups are guaranteed complete for N = 2 and for N = 3?

(b) Which value of N guarantees tile k?

(c) For a stage count S, find the largest safe N for two orders: "wait, then issue, then commit" and "issue, then commit, then wait" (section 2).

(d) Write a function that checks the safety.

### Practice 2 (★★★): A tensor map that fails at K = 4100: check the stride, the box, and expect_tx

[Worked solution in Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p02)

A CuTe Python launcher builds a 3D TMA atom with `cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mX, smem_layout, (1, 128, 64))` over an activation tensor `X` of shape `(batch = 8, M = 4096, K = 4100)` (BF16, row-major). Under the hood, the CUDA driver (`cuTensorMapEncodeTiled`) encodes a 128-byte tensor map in fastest-first order (`globalDim = [4100, 4096, 8]`, `boxDim = [64, 128, 1]`) and rejects the descriptor with an alignment error.

The tiler is `(1, 128, 64)` in outer-first CuTe order (64 elements along the contiguous `K` axis, 128 along `M`, and 1 along `batch`), using a 128 B swizzle (`make_swizzle(3, 4, 3)`, swizzle span 128 B).

Answer these five parts.

(a) Compute the non-innermost byte strides (`globalStrides` for `M` and `batch`) and find the hardware TMA alignment rule that is broken.

(b) How do you fix it? Give the fixed stride.

(c) On a 2D `(M = 4096, K = 4096)` tensor, a teammate tries tiler `(128, 128)` (`boxDim = [128, 128]`) and tiler `(300, 64)` (`boxDim = [64, 300]`). What hardware TMA rule does each one break?

(d) One stage loads an A tile of `128 × 64` and a B tile of `256 × 64` (BF16) onto the same `mbarrier` (`tx_count` / `expect_tx`). What is the byte count?

(e) Write a checking function.

### Practice 3 (★★★): Keep the mbarrier ledger by hand: an expect that counts only A, and a hang

[Worked solution in Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p03)

A full barrier is an mbarrier in shared memory that counts arrivals and bytes. This barrier has an expected arrival count of 1, so each phase needs one arrival.

A TMA pipeline stage uses this barrier, and two 8,192 B transfers (A and B) land on it. Each transfer reports its bytes through `complete_tx`, which subtracts them from the barrier's tx-count.

There are three producer versions.

- Version 1 calls `arrive.expect_tx(16384)`.
- Version 2 registers only A with `arrive.expect_tx(8192)`.
- Version 3 counts the multicast share twice, with `arrive.expect_tx(32768)`. Multicast means that one copy goes to more than one SM.

The consumer waits for phase 0 with `try_wait.parity(0)`.

Answer these five parts.

(a) For version 1, list the pending arrival count, the tx-count, the phase bit, and the value of `try_wait.parity(0)` after each event.

(b) For version 2, how many bytes have arrived when phase 0 first completes, assuming A arrives first? What happens with the late B arrival and with the next iteration (the same barrier, parity 1)?

(c) What symptom does version 3 show?

(d) What is the ledger when the data arrives before the expect call (A, then expect, then B)?

(e) Write a tracking function.

### Practice 4 (★★★★): Why one parity bug looks like a hang and also like a wrong result: a PipelineState simulation

[Worked solution in Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p04)

Simulate an S-stage producer and consumer pipeline on the CPU. An S-stage pipeline has S slots, called stages, that hold tiles. Each stage has a full barrier and an empty barrier, and each barrier has count 1.

Use the simulation to reproduce three bug reports from a virtual issue tracker.

- Report 1: "S = 4. It hangs right at the start."
- Report 2: "I started the consumer with parity 1. Sometimes it hangs, and sometimes it reads garbage values."
- Report 3: "In my persistent kernel, I create a new PipelineState for every output tile. It is wrong only when k_tiles = 3 and S = 2. k_tiles = 4 works."

Each side keeps a PipelineState, which holds its current stage index and phase (section 5.2). The value k_tiles is the number of K tiles in one output tile.

Answer these five parts.

(a) Build a table of (stage, consumer parity, producer parity) for S = 3 and iterations k = 0 to 6.

(b) Explain the cause of report 1 and the simulation result.

(c) Use the simulation to show why report 2 can show two different symptoms.

(d) Explain with numbers why report 3 depends on k_tiles.

(e) Write the core of the simulator code.

### Practice 5 (★★★★): Four stages are not enough: choose the tile with the SMEM budget and Little's law

[Worked solution in Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p05)

You design a GEMM kernel with BF16 inputs (2 B per element). The tile is bM = 128, bN = 256, and bK = 64. Here bM, bN, and bK are the tile sizes along the M, N, and K dimensions.

The kernel must also reserve 32,768 B/CTA of SMEM for the epilogue. The SMEM budget is 227 KiB/CTA (232,448 B/CTA) on B300, which is the opt-in maximum from section 6.3.

An example profile gives these abstract time values. Loading one stage takes `t_load = 1,800` abstract time units per stage, and one MMA on the Tensor Cores takes `t_mma = 500` abstract time units per tile.

There are N = 64 K tiles. The bandwidth transfer gap `t_xfer` (the minimum gap between tile arrivals) is 0 abstract time units.

Answer these five parts.

(a) How many bytes does one stage use, and how many stages does SMEM allow? Can you have 5 stages if the epilogue SMEM is 0 B per CTA?

(b) What is `S_min`, the minimum stage count that hides load latency? Find the total time (in abstract time units) for S = 1 to 6, and find the Tensor Core utilization for S = 4 and S = 5.

(c) Suppose bK = 32, so each stage uses 24,576 B/stage, `t_load = 1,700` abstract time units per stage, `t_mma = 250` abstract time units per tile, and N = 128 K tiles. What changes?

(d) Which design do you recommend, and which assumption is weak?

(e) Write the code.

### Practice 6 (★★★★): Read a spill report: find a setmaxnreg value that fits the register file

[Worked solution in Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p06)

You launch a cooperative warp-specialized kernel with 384 threads/CTA. It has one producer warpgroup and two consumer warpgroups, where one warpgroup is 4 warps (128 threads). In a cooperative kernel, both consumer warpgroups work on one tile together.

The tile is 128 × 256 with an FP32 accumulator, which is the register storage for the partial results of the matrix multiply. The build log shows spill stores. A spill store moves register values to local memory, because the registers ran out. (Example log.)

```
ptxas info : Used 168 registers  (no setmaxnreg, 384 threads/CTA)
ptxas info : 3912 bytes spill stores, 3720 bytes spill loads
```

Answer these five parts. setmaxnreg changes how many registers each warpgroup can use while the kernel runs.

(a) With an even split, how many registers does each thread get? How many registers does the accumulator need per thread, when the two consumer warpgroups share the tile?

(b) With 40 registers/thread for the producer warpgroup, what is the largest `setmaxnreg` value (in registers/thread, a multiple of 8) that each consumer warpgroup can get? What if the producer uses 24 registers/thread? What is the total register count per CTA in each case?

(c) A teammate proposes 256 registers/thread for the consumers and 40 registers/thread for the producer. What is wrong?

(d) Take one producer warpgroup and three consumer warpgroups with 32, 160, 160, and 160 registers/thread. What is the total register count per CTA? (This assumes the CTA grows to 128 × 4 = 512 threads/CTA.)

(e) Write the code.

### Practice 7 (★★★★★): Persistent kernel design review: wave efficiency, grid size, and the cluster empty count

[Worked solution in Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p07)

You review a persistent kernel for NVIDIA B300. A persistent kernel starts about one CTA per SM, and each CTA loops over many output tiles. The device has 148 SMs/GPU (measured in Chapter 1), and the output tile is 128 × 256. This is a hypothetical design document.

The design document says the following.

- The grid, which is the number of CTAs in the launch, equals the SM count.
- The cluster is 2 × 1. A cluster is a group of CTAs that run together.
- There are two consumer warpgroups.
- The empty barrier count equals the number of consumer warpgroups (2).

Answer these four parts.

(a) Find the number of tiles, the number of waves, and the efficiency for a 4096 × 4096 output and for a 1920 × 4096 output on B300.

(b) What is the correct empty count for cluster 2 × 1 with two consumer warpgroups? What problem does the document's value (2) cause? What is the count for a 2 × 2 cluster?

(c) The grid must be a multiple of the cluster size. What grid do you get for clusters of 2, 4, and 8 CTAs on B300?

(d) What do you do about a shape with low efficiency?

### Practice 8 (★★★): Copy speed on B300: bytes, time, and bytes per SM

[Worked solution in Chapter 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:p08)

The CuTe Python STAGES sweep of section 13 (`labs/ch08_tma_pipeline_cute_b300.py`) copies an 8192 × 8192 BF16 matrix. Each copy reads 128.0 MiB and writes 128.0 MiB, and the grid has 148 CTAs/GPU (one CTA/SM).

The measured rate counts the read bytes and the write bytes together. The 8-stage CuTe Python run reached 5020.1 GB/s per GPU.

Answer these three parts.

(a) How many bytes does one copy move? Use 1 MiB = 1,048,576 B.

(b) How long does one copy take at 5020.1 GB/s per GPU? Compare the answer with the median time in the log.

(c) How many GB/s does each SM move on average?
