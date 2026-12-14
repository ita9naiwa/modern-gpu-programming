# ex03 (Chapter 4): CuTe compile pipeline, PTX state spaces, SASS, and proxy fences

> Worked solution to read first: `chapters/ch04.html#ch03:p02` (Chapter 4, Quick Drill 2). Then solve the problems below.

> Related chapter: Chapter 4 (`ch03` semantic ID: the CuTe compile pipeline, PTX, SASS, and the proxy memory model). Solution module: `exercises/solutions/ex03_ptx_proxy.py`.
> The proxy rule table in this exercise (`REQUIRED`) summarizes the fences and synchronization you need when an ordinary thread and an asynchronous engine share one shared memory (SMEM) buffer. The asynchronous engine here is the TMA (Tensor Memory Accelerator, a copy engine for tiles).
>
> Check each step in order: whenever accesses cross from one proxy to the other, the right fence and synchronization must appear between them. In production code, verify every sequence against the `fence.proxy.async` section of the PTX ISA documentation.
>
> Here are the key terms. The **generic proxy** is the memory path that ordinary threads use, and the **async proxy** is the path that the TMA uses.
>
> Both paths share a buffer in **SMEM** (shared memory). An **mbarrier** (memory barrier) is the synchronization object that signals when an asynchronous copy finishes.
>
> The event tokens in this exercise are:
>
> - `G_ST` and `G_LD`: `st.shared` and `ld.shared` through the generic proxy.
> - `A_ST`: a TMA load writes SMEM (async proxy).
> - `A_LD`: a TMA store reads SMEM (async proxy).
> - `SYNC`: `bar.sync` or an mbarrier puts the threads in order.
> - `FENCE_PA`: `fence.proxy.async.shared::cta`.
> - `MBAR_TX`: a successful `try_wait` on the TMA mbarrier.
> - `WAIT_READ`: `cp.async.bulk.wait_group.read`.
>
> This model assumes that two different threads (or a thread and the TMA engine) perform the two accesses. A case where one thread writes a value and then reads its own value is outside the scope of this table.

---

## Problem 1: State spaces by hand (★)

Each PTX instruction below accesses a state space. A state space is a region of memory that PTX uses to separate kinds of memory. What is the state space of each instruction?

`ld.global.nc.v4.f32 {…}, [%rd1]`, `st.shared.u32 [%r2], %r3`, `ld.param.u64 %rd4, [p0]`, `ld.f32 %f1, [%rd5]`, `ld.local.f32`, and `ld.const.f32`.

Hint: Find the state space name among the qualifiers separated by dots (`.`). If no state space name is present, the state space is `generic`.

Answer format: `answer = ["global","shared","param","generic","local","const"]`. Implementation: `state_space(instr)`.

## Problem 2: Reading byte counts (★)

How many bytes does one `ld.global.nc.v4.f32` instruction move per thread (B/thread) and per warp (B/warp)? Also find the transfer per thread (B/thread) for `st.shared.b16` and for `ld.global.u64`.

The SASS instructions are the machine instructions that the GPU runs. What memory operation does each of these SASS instructions perform? The instructions are `LDG.E.128`, `LDS.U8`, and `LDGSTS.E.BYPASS.128`.

Hint: The PTX transfer is `vector width × element size (B)`. In a SASS suffix, the number is in bits, where 8 bits = 1 B.

Answer format: `answer = (16, 512, 2, 8)` and three descriptions of the SASS instructions. Implementation: `bytes_per_thread` and `sass_mem_op`.

## Problem 3: Does a data race occur in this order? (★★★)

For each event order below on one SMEM buffer, decide whether a data race occurs. If the order is unsafe, name the synchronization token that is missing.

1. `[A_ST, MBAR_TX, G_LD]` (TMA load, then wait, then thread read)
2. `[G_ST, SYNC, A_LD]` (thread write, then `bar.sync`, then TMA store)
3. `[G_ST, FENCE_PA, SYNC, A_LD]`
4. `[A_LD, SYNC, G_ST]` (the kernel issues a TMA store, then threads overwrite the same buffer at once)
5. `[A_LD, WAIT_READ, SYNC, G_ST]`
6. `[G_ST, G_LD]`

Hint: First check whether the two accesses go through **different proxies**, and whether a write is part of the pair. Then look at the rule table entry `REQUIRED[(first, second)]`.

Answer format: `answer = [False, True, False, True, False, True]`, where True means a data race. Implementation: `find_races(seq)`.

## Problem 4: Code the missing synchronization (★★★★)

Use `find_races` to find the unsafe pairs. Then implement `insert_missing_syncs(seq)`. Insert missing tokens before the second access. A required fence or read wait must precede the synchronization that communicates it. A TMA load followed by a generic read needs only MBAR_TX in this model. After the insertion, `find_races` must return an empty list.

For example, `[G_ST, A_LD]` becomes `[G_ST, FENCE_PA, SYNC, A_LD]`.

Hint: When you fix one pair, a new unsafe pair can appear. Repeat until no unsafe pair remains. The fence must come before the `SYNC`.

Answer format: The corrected list. Implementation: `find_races` and `insert_missing_syncs`.

## Problem 5: Find the bug in an epilogue (★★★★)

The epilogue is the final stage of a kernel, where threads write results back to memory after the main loop ends. Consider this epilogue sequence: `BUGGY_EPILOGUE = [A_ST, MBAR_TX, G_LD, G_ST, SYNC, A_LD, G_ST, SYNC, A_LD]`.

Each thread reads a tile that the TMA loaded, writes its result into the same SMEM buffer, and lets a TMA store send that result out. The threads then write the next tile's result into the same buffer, and a second TMA store sends it out.

(a) What are the indexes of the unsafe pairs, and what token is missing from each?

(b) Where do you put each fence or wait instruction, and each thread synchronization (`bar.sync`)? The instructions are `fence.proxy.async.shared::cta`, `cp.async.bulk.wait_group.read`, and `bar.sync`.

Hint: There are three places: `G_ST → A_LD` (twice) and `A_LD → G_ST` (once). For each, think about which proxy boundary it crosses.

Answer format: `answer = [(i, j, missing), …]`. Implementation: `find_races(BUGGY_EPILOGUE)`.

## Problem 6: Hand calculation of expect_tx and the parity (★★★)

Load a BF16 (2 B per element) A tile of `128×64` and a B tile of `128×64` into one stage with TMA. How many bytes per stage (B/stage) must you register with `mbarrier.arrive.expect_tx`?

To wait for the completion of the third phase (phase 2, counted from 0) of this barrier, which value goes in the parity bit? The parity bit flips between 0 and 1 each time a phase ends.

Hint: The bytes of one tile are `(rows × columns) elements × bytes per element (B/element)`. Add the A tile and the B tile to get B/stage. The parity is the lowest bit of the phase number (`phase & 1`).

Answer format: `answer = (32768, 0)`. Implementation: `expect_tx_bytes` and `mbarrier_parity`.

## Problem 7: Theory: why does the TMA load side need no fence? (★★★)

The first order in Problem 3 is safe even though the two accesses use different proxies. It needs no `FENCE_PA`. Explain why in two sentences, from the point of view of the mbarrier `complete_tx`.

Hint: Think about who tells the thread that the TMA write is complete, and what signal is used.

Answer format: Two sentences. The grader checks `REQUIRED[(A_ST, G_LD)] == {MBAR_TX}`.

---

## Practice problems

> These problems match the seven inline drills and end-of-chapter practice problems in Chapter 4 (`chapters/ch04.html`). The full step-by-step solutions ("Solution") are in the chapter. The calculation code is in `exercises/solutions/practice_ch03.py`. Solve the problems on paper first, then check your numbers with the test below.

```
# Run from the book root
python -m pytest -q exercises/test_practice_ch03.py
```

### Practice 1 (★★): A deployed binary fails on A100 with "no kernel image": a table of three build choices

Multi-architecture fatbin packaging (`-gencode` / `-arch`) is a CUDA driver binary-compatibility mechanism encountered when shipping precompiled extensions alongside CuTe Python's per-host `cute.compile(..., options="--gpu-arch sm_103a")`. The inference service team built a binary that contains GPU kernels and deployed it to servers with A100, RTX 4090, and H100 GPUs. One day, this error appeared in the log of the A100 server.

```
$ nvcc -O3 -arch=sm_90a app.cu -o app
$ ./app        # A100 server
CUDA error: no kernel image is available for execution on the device
```

Assume CUDA 13.0, a driver that understands the embedded PTX, and a working generic kernel path. Compare these three builds.

- A: `-gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90`
- B: `-arch=sm_90a`
- C: `-arch=sm_90`

A cubin is a binary of machine code for one specific GPU architecture. JIT (just-in-time) compilation means that the driver turns PTX into machine code when the program runs.

This problem uses six GPUs: T4 (compute capability 7.5), A100 (8.0), RTX 4090 (8.9), H100 (9.0), B200 (10.0), and B300 (10.3). The B300 is the reference GPU of this book.

(a) For each of the three builds, decide for each of the six GPUs whether the result is "runs from cubin," "runs by JIT," or "error."

(b) Explain why the log error appears.

(c) Which build covers the A100, RTX 4090, H100, B200 and B300? What happens on B300 if you package only the architecture-specific images from B?

(d) H100 must run the `sm_90a`-only feature (wgmma, the Warp Group Matrix Multiply-Accumulate instruction), and the same binary must also run on A100. How do you write the build line?

Check your answer: the step-by-step solution is in "Solution" in Quick Drill 1 (`chapters/ch04.html#ch03:p01`) of Chapter 4.

### Practice 2 (★★): Read a 16 B vectorized SAXPY PTX listing by hand: instruction count, bytes, AI, and why `.nc` is not on y

A teammate sent a review of a CuTe Python kernel lowered with `CUTE_DSL_KEEP=ptx`. It changes SAXPY (`y[i] = a·x[i] + y[i]`) to move 16 B four-FP32 vectors per thread (`CopyUniversalOp` with `assumed_align=16`, 16 B/vector). The PTX from the compiler is below. Assume that `n` is the number of 4-element vector groups.

```
.visible .entry saxpy4(.param .u64 px, .param .u64 py, .param .f32 pa, .param .u32 pn)
{
  .reg .pred %p<2>;
  .reg .f32  %f<14>;
  .reg .b32  %r<6>;
  .reg .b64  %rd<8>;
  ld.param.u64 %rd1, [px];
  ld.param.u64 %rd2, [py];
  ld.param.f32 %f1, [pa];
  ld.param.u32 %r1, [pn];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r5, %r2, %r3, %r4;
  setp.ge.s32 %p1, %r5, %r1;
  @%p1 bra EXIT;
  mul.wide.s32 %rd3, %r5, 16;
  add.s64 %rd4, %rd1, %rd3;
  add.s64 %rd5, %rd2, %rd3;
  ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd4];
  ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd5];
  fma.rn.f32 %f10, %f1, %f2, %f6;
  fma.rn.f32 %f11, %f1, %f3, %f7;
  fma.rn.f32 %f12, %f1, %f4, %f8;
  fma.rn.f32 %f13, %f1, %f5, %f9;
  st.global.v4.f32 [%rd5], {%f10, %f11, %f12, %f13};
EXIT:
  ret;
}
```

Questions.

(a) How many instructions are there in total, and how many are there of each kind?

(b) Find the global memory transfer per thread (B/thread) and per warp (B/warp). Find the computation per thread (FLOP/thread) and per warp (FLOP/warp). Then find the AI (arithmetic intensity, FLOP/B).

(c) Compared with scalar SAXPY, how many load and store instructions does it take to process the same four elements? What is the AI (FLOP/B)?

(d) In SASS, what would you look for to confirm that vectorization really happened?

(e) A reviewer asks, "x has `.nc`, but why does y not?" How do you answer?

(f) For a thread with `ctaid = 3` (block index), `ntid = 256` (threads per block), and `tid = 5` (thread index in the block), what is the byte offset (B) of the element it reads from x?

Check your answer: the step-by-step solution is in "Solution" in Quick Drill 2 (`chapters/ch04.html#ch03:p02`) of Chapter 4.

### Practice 3 (★★★): Find eleven bugs in an inline PTX helper

Raw GCC-style `asm volatile` stays in CUDA C++ here because `cute.arch.inline_ptx` in `nvidia-cutlass-dsl 4.9.0` rewrites `%` to `$` and abstracts register-width constraints (`r`, `l`, `f`, `n`) and `"memory"` clobbers. A developer wrote a TMA 1D copy helper using inline PTX; the helper sometimes returns wrong values, and in some builds `ptxas` reports a label error.

Inspect the code below. Here `smem_u32` wraps `__cvta_generic_to_shared`, which converts a generic pointer to a 32-bit SMEM address.

```
__device__ void issue_tile(float* smem_tile, const float* gsrc, uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "l"(bar), "n"(bytes));                                    // (A)
    asm("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(smem_tile), "l"(gsrc), "r"(bytes), "r"(bar));                  // (B)
}

__device__ void wait_phase(uint64_t* bar, uint32_t parity) {
    asm volatile("LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 "@!p bra LAB_WAIT;"
                 :: "r"(smem_u32(bar)), "r"(parity));                         // (C)
}

__device__ uint32_t lane_id() {
    uint32_t id;
    asm("mov.u32 %0, %laneid;" : "=r"(id));                                   // (D)
    return id;
}
```

Questions.

(a) Find all the problems and number them. There are eleven in total.

(b) Explain the symptom that each problem causes.

(c) Write the fixed code.

(d) After the fix, how do you verify the code?

Check your answer: the step-by-step solution is in "Solution" in Practice 5 (`chapters/ch04.html#ch03:p03`) of Chapter 4.

### Practice 4 (★★★): A four-stage cp.async pipeline: track the wait_group argument and empty commits in every iteration

A GEMM kernel reads 8 tiles (`T = 8`) through a four-stage (`STAGES = 4`) `cp.async` pipeline, which copies data asynchronously from global memory to SMEM without passing through registers. A bug report says that "only the sum of the last two tiles is sometimes wrong."

A senior engineer explains the design. In the prologue (the setup stage that fills the pipeline before the main loop), the kernel issues and commits tiles 0, 1, and 2 via `cute.arch.cp_async_commit_group()`. Then, in each iteration `k`, it waits, synchronizes, issues the next tile, and computes.

```python
# prologue: issue tiles 0..STAGES-2 and call cp_async_commit_group() after each (3 commits)
for k in range(T):
    cute.arch.cp_async_wait_group(STAGES - 1)    # (1) intended to wait until tile k arrives
    cute.arch.sync_threads()
    nxt = k + STAGES - 1
    if nxt < T:
        issue_tile(nxt)                          # issue tile nxt into slot (nxt % STAGES)
        cute.arch.cp_async_commit_group()        # (2) commits only when a tile was issued
    compute_tile(k)
```

Questions.

(a) What is the correct wait argument N? For each iteration k, make a table with three columns: the total number of commits, the number of groups that are guaranteed complete right after the wait, and the number of groups that are needed.

(b) What does `STAGES - 1` in line (1) do?

(c) Because line (2) commits only when the kernel issues a tile, which iteration first breaks the pipeline, and which tile does it corrupt?

(d) Why do you not use `cute.arch.cp_async_wait_group(0)`, which is the safe alternative?

(e) Write the fixed loop.

Check your answer: the step-by-step solution is in "Solution" in Quick Drill 3 (`chapters/ch04.html#ch03:p04`) of Chapter 4.

### Practice 5 (★★★★): Misaligned addresses only when K = 1004: alignment of cp.async and the src_size of a tail tile

A kernel copies a BF16 (2 B/element) matrix `A[M][K]` into SMEM with `cp.async.cg` in 16 B chunks. The matrix is row-major with no padding between rows, and its start address is aligned to 256 B. Each K tile holds 32 elements (64 B/row), which the kernel splits into four 16 B copies.

When the data team changed `K` from 1,000 to 1,004, the kernel hit a misaligned address error (an address that does not fall on the byte boundary the instruction requires), illustrated by the diagnostic excerpt below.

```
========= Invalid __global__ read of size 16 bytes
=========     Address 0x7f3a000007f8 is misaligned
=========     by thread (2,0,0) in block (0,1,0)  [cp.async.cg.shared.global 16 B]
```

Questions.

(a) Why is the kernel fine with K = 1000?

(b) With K = 1004, what is the remainder (B) when the start address of row 1 is divided by 16?

(c) For the last K tile when K = 1000, what is the src_size (B) of each of the four pieces in a row, and how many bytes (B) are filled with zeros?

(d) With K = 1004, 1002, and 1001, what is the largest cp.async size (B) that you can use?

(e) Compare two ways to fix the kernel.

Check your answer: the step-by-step solution is in "Solution" in Practice 6 (`chapters/ch04.html#ch03:p05`) of Chapter 4.

### Practice 6 (★★★★): The kernel hangs only when M = 1000: track expect_tx and the mbarrier state at a boundary tile

A BF16 (2 B/element) GEMM kernel has `BM = 128` and a K tile of 64. Each stage loads an A tile (128 × 64) and a B tile (128 × 64) with TMA. The code registers the number of bytes that will arrive with `mbarrier.arrive.expect_tx`, through the helper `expect_tx` below.

A recent pull request says that the last M tile contains fewer valid rows, so the `expect_tx` value should count only the valid rows. After that change, `M = 1024` and `M = 2048` still finish, but `M = 1000` hangs forever.

```python
m_valid = min(BM, M - tile_m * BM)                       # less than BM for the last M tile
tx_a = m_valid * BK * 2                                  # BF16 = 2 B: PR counts only valid rows
tx_b = BN * BK * 2                                       # B box stays 128 x 64 BF16
cute.arch.mbarrier_arrive_and_expect_tx(full_bar[stage], tx_a + tx_b)
tma_load_a(sA[stage], tile_m, k_tile, full_bar[stage])
tma_load_b(sB[stage], tile_n, k_tile, full_bar[stage])
```

Questions.

(a) When M = 1000, find the number of valid rows in the last M tile. Then find the correct expect_tx value for one stage (B/stage).

(b) What value (B/stage) does the PR register?

(c) Track the mbarrier state (remaining arrivals, tx-count, and the number of completed phases) for each event in a table.

(d) Why does the hang occur? Why did M = 1024 not show the problem?

(e) Fix the code. Then explain how you can find this kind of bug faster.

Check your answer: the step-by-step solution is in "Solution" in Quick Drill 4 (`chapters/ch04.html#ch03:p06`) of Chapter 4.

### Practice 7 (★★★★★): Design a double-buffered epilogue: check the SMEM budget, the N of wait_group.read, and the proxy order

Design the epilogue of a B300 (SM103) GEMM. One block (CTA) can use up to 232,448 B/CTA (227 KiB/CTA) of dynamic SMEM (`cutlass.memory.SmemAllocator` opts into this dynamic SMEM limit automatically at launch). Hopper uses the same 227 KiB/CTA opt-in limit.

The mainloop uses 4 stages. Each stage holds an A tile (`128 × 64` BF16, 16,384 B/stage) and a B tile (`256 × 64` BF16, 32,768 B/stage), for 49,152 B/stage in total.

The epilogue writes a partial tile (`64 × 128` BF16, 16,384 B/buffer) to SMEM and sends it out with a TMA store. You must decide how many epilogue SMEM buffers to allocate and how to reuse them.

Questions.

(a) Compute the total SMEM use (in B/CTA) for three cases: 2 epilogue buffers, 3 epilogue buffers, and 5 mainloop stages. Check each total against the 232,448 B/CTA limit.

(b) When you reuse 2 buffers, what is N in `cp.async.bulk.wait_group.read` before tile t is written? Check this in a table for each tile. Explain what happens when N = 0 and when N = 2.

(c) Write the event sequence for one buffer with the tokens from this exercise. Then check for races by hand with the proxy rule table. Which sequence is unsafe when you remove the fence, the SYNC, or the WAIT_READ?

(d) Write the complete epilogue loop code.

Check your answer: the step-by-step solution is in "Solution" in Practice 7 (`chapters/ch04.html#ch03:p07`) of Chapter 4.
