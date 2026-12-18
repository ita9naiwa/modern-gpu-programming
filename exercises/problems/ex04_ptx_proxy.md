# ex04 · Chapter 4 · PTX state spaces, machine code and proxy fences

Read one PTX instruction at a time. Separate the name of the memory region from the qualifiers that give the width and type of the data.

> [Chapter 4 · Reading vectorized SAXPY in PTX](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p02)

[Chapter 4](../../chapters/ch04.md) · [Lab](../../labs/ch04/) · [Core solutions](../solutions/ex04_ptx_proxy.py) · [Practice solutions](../solutions/practice_ch04.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part1.py -k ex04`.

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

> Try the seven Chapter 4 problems on paper before you run the checks below.

Run `python3 -m pytest -q exercises/test_practice_ch04.py` from the book root.

### Practice 1 (★★): Predict which kernel image a GPU can use

[Worked solution in Chapter 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p01)

An image set contains native machine code (cubins) and PTX that the driver can compile at run time. Represent each image by `(major, minor, architecture_specific)`. Assume the driver understands the embedded PTX. Check three image sets against T4, A100, RTX 4090, H100, B200 and B300, in that order.

```python
from exercises.solutions.practice_ch04 import arch_flag_images, resolve_kernel_image

gpus = [(7, 5), (8, 0), (8, 9), (9, 0), (10, 0), (10, 3)]
A = ([(8, 0, False), (9, 0, False)], [(9, 0, False)])
B = arch_flag_images("sm_90a")
C = arch_flag_images("sm_90")
for images in (A, B, C):
    print([resolve_kernel_image(cc, *images)[0] for cc in gpus])
```

(a) Predict the selected cubin, PTX fallback, or error for every pair. Why can the RTX 4090 use the first cubin in A?

(b) Inspect B and C. Which PTX image is common to both? What happens on B300 if you keep only the architecture-specific images from B?

(c) Design an image set with a specialized H100 kernel and a fallback that covers all the GPUs from A100 onward. Check it with `resolve_kernel_image`.

### Practice 2 (★★): Read a 16 B vectorized SAXPY PTX listing by hand: instruction count, bytes, AI, and why `.nc` is not on y

[Worked solution in Chapter 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p02)

For SAXPY (`y[i] = a * x[i] + y[i]`), one thread processes four FP32 elements in a 16 B vector. Let `n` count four-element groups. Read the sample PTX as data and predict the counts before running the parser.

```python
from exercises.solutions.practice_ch04 import SAXPY4_PTX, analyze_ptx

print(SAXPY4_PTX)
print(analyze_ptx(SAXPY4_PTX))
```

(a) How many instructions are there in total, and how many are there of each kind?

(b) Find the global memory transfer per thread (B/thread) and per warp (B/warp). Find the computation per thread (FLOP/thread) and per warp (FLOP/warp). Then find the AI (arithmetic intensity, FLOP/B).

(c) Compared with scalar SAXPY, how many load and store instructions does it take to process the same four elements? What is the AI (FLOP/B)?

(d) In SASS, what would you look for to confirm that vectorization really happened?

(e) A reviewer asks, "x has `.nc`, but why does y not?" How do you answer?

(f) For a thread with `ctaid = 3` (block index), `ntid = 256` (threads per block), and `tid = 5` (thread index in the block), what is the byte offset (B) of the element it reads from x?

### Practice 3 (★★★): Check operand widths and numbering in PTX

[Worked solution in Chapter 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p03)

A copy instruction takes a 32-bit shared address, a 64-bit global address and a 32-bit byte count. Each register constraint describes a type. The tags `h`, `r` and `l` describe 16-, 32- and 64-bit integer registers, `f` describes FP32, and `n` requires a compile-time integer. Number outputs first, then inputs, starting at zero.

(a) An operand table uses `l` for the shared address, `r` for the global address and `n` for the runtime byte count. Correct all three entries. Which tag could you use if the count were fixed at 16 B?

(b) A table with one output and two inputs names `%0` as its first input. Correct the mapping. What changes for a table with no outputs and three inputs?

(c) Check both answers in Python. Explain why a 16-bit bit pattern and an FP32 value need different tags.

```python
from exercises.solutions.practice_ch04 import asm_operand_map, constraint_for

print([constraint_for(t) for t in ("u32", "u64", "u32", "b16", "f32")])
print(constraint_for("u32", is_immediate=True))
print(asm_operand_map(1, 2), asm_operand_map(0, 3))
```
### Practice 4 (★★★): A four-stage cp.async pipeline: track the wait_group argument and empty commits in every iteration

[Worked solution in Chapter 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p04)

A GEMM kernel reads 8 tiles (`T = 8`) through a four-stage (`STAGES = 4`) `cp.async` pipeline, which copies data asynchronously from global memory to SMEM without passing through registers. A bug report says that "only the sum of the last two tiles is sometimes wrong."

Check the two mistakes in the pipeline with `python3 labs/ch04/lab.py --wait 3` and `python3 labs/ch04/lab.py --skip-empty`. In the prologue (the setup stage that fills the pipeline before the main loop), the kernel issues and commits tiles 0, 1, and 2 via `cute.arch.cp_async_commit_group()`. Then, in each iteration `k`, it waits, synchronizes, issues the next tile, and computes.

```python
from exercises.solutions.practice_ch04 import async_pipeline_trace

T, STAGES = 8, 4
wait_n = STAGES - 1   # (1) argument to cute.arch.cp_async_wait_group
commit_empty = False  # (2) commit only when there is a tile to issue
for row in async_pipeline_trace(T, STAGES, wait_n, commit_empty):
    print(row["k"], row["commits"], row["done"], row["need"])
```

Questions.

(a) What is the correct wait argument N? For each iteration k, make a table with three columns: the total number of commits, the number of groups that are guaranteed complete right after the wait, and the number of groups that are needed.

(b) What does `STAGES - 1` in line (1) do?

(c) Because line (2) commits only when the kernel issues a tile, which iteration first breaks the pipeline, and which tile does it corrupt?

(d) Why do you not use `cute.arch.cp_async_wait_group(0)`, which is the safe alternative?

(e) Write the fixed loop.

### Practice 5 (★★★★): Misaligned addresses only when K = 1004: alignment of cp.async and the src_size of a tail tile

[Worked solution in Chapter 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p05)

A kernel copies a BF16 (2 B/element) matrix `A[M][K]` into SMEM with `cp.async.cg` in 16 B chunks. The matrix is row-major with no padding between rows, and its start address is aligned to 256 B. Each K tile holds 32 elements (64 B/row), which the kernel splits into four 16 B copies.

Compare row 1 at `K = 1000` and `K = 1004`. Use `row_misalign(k, 2, 1)` and `max_cp_size(k, 2)` to check which rows and copy widths satisfy the alignment requirement.

(a) Why is the kernel fine with K = 1000?

(b) With K = 1004, what is the remainder (B) when the start address of row 1 is divided by 16?

(c) For the last K tile when K = 1000, what is the src_size (B) of each of the four pieces in a row, and how many bytes (B) are filled with zeros?

(d) With K = 1004, 1002, and 1001, what is the largest cp.async size (B) that you can use?

(e) Compare two ways to fix the kernel.

### Practice 6 (★★★★): The kernel hangs only when M = 1000: track expect_tx and the mbarrier state at a boundary tile

[Worked solution in Chapter 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p06)

A BF16 (2 B/element) GEMM kernel has `BM = 128` and a K tile of 64. Each stage loads an A tile (128 × 64) and a B tile (128 × 64) with TMA. The producer registers the number of bytes that will arrive with `cute.arch.mbarrier_arrive_and_expect_tx`. Each TMA copy contributes the bytes in its full box, including any zero-filled rows.

A recent pull request says that the last M tile contains fewer valid rows, so the `expect_tx` value should count only the valid rows. After that change, `M = 1024` and `M = 2048` still finish, but `M = 1000` hangs forever.

```python
from exercises.solutions.practice_ch04 import mbarrier_trace

M, BM, BN, BK = 1_000, 128, 128, 64
tile_m = (M - 1) // BM
m_valid = min(BM, M - tile_m * BM)
tx_a = m_valid * BK * 2  # PR counts only valid rows of A
tx_b = BN * BK * 2
events = [("arrive_expect_tx", tx_a + tx_b),
          ("complete_tx", BM * BK * 2),
          ("complete_tx", BN * BK * 2)]
for event in mbarrier_trace(1, events):
    print(event)
```

Questions.

(a) When M = 1000, find the number of valid rows in the last M tile. Then find the correct expect_tx value for one stage (B/stage).

(b) What value (B/stage) does the PR register?

(c) Track the mbarrier state (remaining arrivals, tx-count, and the number of completed phases) for each event in a table.

(d) Why does the hang occur? Why did M = 1024 not show the problem?

(e) Fix the code. Then explain how you can find this kind of bug faster.

### Practice 7 (★★★★★): Design a double-buffered epilogue: check the SMEM budget, the N of wait_group.read, and the proxy order

[Worked solution in Chapter 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p07)

Design the epilogue of a B300 (SM103) GEMM. One block (CTA) can use up to 232,448 B/CTA (227 KiB/CTA) of dynamic SMEM (`cutlass.memory.SmemAllocator` opts into this dynamic SMEM limit automatically at launch). Hopper uses the same 227 KiB/CTA opt-in limit.

The mainloop uses 4 stages. Each stage holds an A tile (`128 × 64` BF16, 16,384 B/stage) and a B tile (`256 × 64` BF16, 32,768 B/stage), for 49,152 B/stage in total.

The epilogue writes a partial tile (`64 × 128` BF16, 16,384 B/buffer) to SMEM and sends it out with a TMA store. You must decide how many epilogue SMEM buffers to allocate and how to reuse them.

Questions.

(a) Compute the total SMEM use (in B/CTA) for three cases: 2 epilogue buffers, 3 epilogue buffers, and 5 mainloop stages. Check each total against the 232,448 B/CTA limit.

(b) When you reuse 2 buffers, what is N in `cp.async.bulk.wait_group.read` before tile t is written? Check this in a table for each tile. Explain what happens when N = 0 and when N = 2.

(c) Write the event sequence for one buffer with the tokens from this exercise. Then check for races by hand with the proxy rule table. Which sequence is unsafe when you remove the fence, the SYNC, or the WAIT_READ?

(d) Write the complete epilogue loop code.
