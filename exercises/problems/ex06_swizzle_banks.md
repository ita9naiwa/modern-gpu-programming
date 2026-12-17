# ex06 · Chapter 6 · Shared memory banks, padding and swizzles

Convert each byte address to a word number first. Keep the word number beside the bank number so you can tell a broadcast from a conflict.

> [Chapter 6 · Finding the bank index in an address](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p01)

[Chapter 6](../../chapters/ch06.md) · [Core solutions](../solutions/ex06_swizzle_banks.py) · [Practice solutions](../solutions/practice_ch06.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_part1.py -k ex06`.

> Bank model: Shared memory has **32 banks × 4 B/bank**. When multiple lanes (threads in a 32-thread warp) read the same 4 B word, the hardware sends it to all of them in one wavefront (a **broadcast**, not a conflict).
>
> When lanes read *different* words in the same bank, a **bank conflict** occurs. The hardware then serializes those reads across separate wavefronts.
>
> In CuTe Python (`cutlass.cute`), `make_swizzle(B, M, S)` builds an address permutation that uses XOR (composable with an outer layout via `make_composed_layout`). It keeps the lowest `M` bits unchanged, so groups of `2^M` elements stay contiguous. It then takes `B` bits from higher up, shifts them right by `S` bits, and mixes them in with XOR: `swizzle(offset) = offset ^ ((offset & yyy_msk) >> S)`, where `yyy_msk = ((1 << B) - 1) << (M + max(0, S))` (for `S >= 0`; left-shift by `-S` when `S < 0`).
> The conflict checks in this exercise use address arithmetic only.

---

## Problem 1: Hand calculation of bank numbers (★)

What are the bank numbers of the byte addresses 0, 4, 128, and 132 B? Address 132 B (4 B per element × 33 elements) is the address of the first element of the next row in a `Float32` shared-memory tile (`SmemAllocator`) with row stride padded to 33 elements (`make_layout((32, 32), stride=(33, 1))`). Check why it falls in a different bank from 128 B, which is bank 0.

Hint: There are 32 banks of 4 B each. So compute the bank with `(addr // 4) % 32`.

Answer format: `answer = [0, 1, 0, 1]`. Implementation: `bank_of`.

## Problem 2: Hand calculation of the conflict degree for a column read (★★)

A 32 × 32 `Float32` tile (4 B per element) sits in shared memory via `SmemAllocator` with layout `(32, 32):(32, 1)`, and lane `r` (from `tx, ty, _ = arch.thread_idx()`) reads `tile[r, c]` for a fixed column `c`.

What is the **conflict degree** (the largest number of distinct 4 B words that hit one bank in one phase)? If the same lanes read `tile[c, r]` instead (a row read), what is the conflict degree?

Hint: The address is `4·(32r + c)`. Do all the lanes fall in the same bank?

Answer format: `answer = (32, 1)`. Implementation: `conflict_degree` and `column_read_addrs`.

## Problem 3: Hand calculation and coding of padding (★★★)

In a 32 × 32 `Float32` tile (4 B per element), find the smallest padding that removes bank conflicts on a column read. Give the padded row pitch (in elements) and the memory overhead (%).

Also explain why this padding breaks PTX `ldmatrix.sync.aligned.x4.m8n8.shared.b16` (the hardware warp-level matrix load instruction that feeds Tensor Cores) and `128-bit CopyUniversalOp` vector loads, both of which require 16 B alignment.

Hint: With a row pitch of 33 elements, `bank = (33r + c) % 32 = (r + c) % 32`. One padded row takes `33 elements × 4 B/element = 132 B`, which is not a multiple of 16 B.

Answer format: `answer = (33, 3.125 %)`, plus one sentence. Implementation: `padded_row_stride`.

## Problem 4: Hand calculation of make_swizzle(B, M, S) (★★★)

An FP16 (2 B per element) tile uses element offsets. Apply `make_swizzle(3, 3, 3)` to the element offsets 64, 192, and 448. What is the swizzled result of each? Also write `yyy_msk` in hexadecimal.

Hint: `yyy_msk = 7 << (3+3) = 0x1C0`. For 64: `64 & 0x1C0 = 64`, then `>> 3 = 8`, then `64 ^ 8 = 72`.

Answer format: `answer = (0x1C0, [72, 216, 504])`. Implementation: `swizzle_offset(B, M, S, offset)`.

## Problem 5: Coding whether a swizzle removes conflicts (★★★★)

(a) Apply `make_swizzle(5, 0, 5)` (via `make_composed_layout`) to a 32 × 32 tile of FP32 values (4 B per element). Find the bank conflict degree (n-way) of a column read, with logical column `c = 0, …`.

(b) Take an FP16 (2 B per element) tile with 64 elements per row (128 B per row) and 8 rows. Find the bank conflict degree of one PTX `ldmatrix` phase (hardware warp-matrix load: 8 rows × 16 B chunks served in one 128 B step). Do this for chunks 0 to 7, once with no swizzle and once with `make_swizzle(3, 3, 3)`.

Hint: For (b), each access is 16 B, which is 4 banks (4 B per bank), so `access_bytes = 16`. A chunk is 8 elements. Run the code over all 8 chunks.

Answer format: `answer = (1, [8]*8, [1]*8)`. Implementation: `swizzle_conflict_degree` and `ldmatrix_phase_degree`.

## Problem 6: Coding the properties of a swizzle (★★★★)

Check with code that `make_swizzle(3, 3, 3)` is a bijection on the addresses 0 to 511. A bijection maps each input to one output, with no overlaps. Also check that it is an involution, which means that applying it twice gives back the original address. Why does the involution property hold?

Hint: When `|S| >= B`, the bits that XOR changes (ZZZ) and the bits that supply the XOR value (YYY) do not overlap.

Answer format: `answer = (True, True)`, plus one sentence. Implementation: `swizzle_is_bijection` and `is_involution`.

## Problem 7: Find the bug: the tile changed, but the swizzle did not (★★★★)

The team verified `make_swizzle(3, 3, 3)` on an FP16 tile (2 B per element) with 64 elements per row (128 B per row). They then reused the same swizzle on a tile with 128 elements per row (256 B per row), and `ldmatrix` reads still hit bank conflicts.

What is the conflict degree, why does it happen, and how do you fix it?

Hint: The start offset of row `r` is `128·r` elements, so the row-number bits start at bit 7. Check which bits `yyy_msk` reads. A 256 B row already wraps the 32 banks × 4 B/bank = 128 B bank line twice.

Answer format: `answer = (2, "…")`. Fix hint: keep `M` at 3 (a 16 B chunk), and change only `S` from 3 to 4 (`make_swizzle(3, 3, 4)`). Implementation: `ldmatrix_phase_degree`.

---

## Practice problems

> These eleven problems follow Chapter 6 in order. The [extra set](ex06_extra_practice.md) revisits problems 1, 2, 3 and 11.

```bash
python3 -m pytest -q exercises/test_practice_ch06.py
```

The hardware constants match the B300 (SM103): 148 SMs/GPU, a maximum SM clock of 2.032 GHz, and a measured High Bandwidth Memory (HBM, the GPU's main off-chip memory) peak of 6,720.7 GB/s per GPU. The vendor peak is 8 TB/s per GPU.

Practice 4 uses real B300 Nsight Compute counters, and the other logs and profiler excerpts are teaching examples.

### Practice 1 (★): Read the bank of each address from its bits

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p01)

Shared memory has 32 banks, and each bank is 4 B wide. A byte address gives its bank with `bank = (address ÷ 4) mod 32`. Find the bank of these six byte addresses: 0, 4, 36, 128, 300, and 516.

(a) What is the bank of each address?

(b) If one warp reads all six addresses in one phase, and every address is a different word, what is the conflict degree?

(c) Write bits 6 to 2 of address 300. Do they give its bank?

### Practice 2 (★): A 4-bank toy tile: which row pitch removes the column conflict?

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p02)

Use a toy shared memory with 4 banks of 4 B words, where word `w` lives in bank `w mod 4`. Store a 4-row tile row by row.

The row pitch `P` is the number of words from one row start to the next, so element `(r, c)` sits at word `P · r + c`.

Lane r reads column c = 1. So lane 0 reads (0, 1), lane 1 reads (1, 1), and so on.

(a) Pitch P = 4. What is the bank of each lane, and what is the conflict degree?

(b) Pitch P = 5. Answer the same two questions.

(c) Pitch P = 6. Answer the same two questions.

### Practice 3 (★★): Paper swizzle: make_swizzle(1, 1, 2) on a 2 × 4 chunk tile

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p03)

Take a tile with 2 rows and 4 chunks per row, where each chunk holds 2 elements. The element offset is `o = 8r + 2k + e`, with row `r` in {0, 1}, chunk `k` in {0, 1, 2, 3}, and element `e` in {0, 1}.

This toy has 4 bank groups. The bank group of offset `o` is `(o ÷ 2) mod 4`, which equals `k` before the swizzle.

The swizzle is `make_swizzle(1, 1, 2)`. It XORs bit 3 (the row bit) into bit 1 (the low bit of k). In a formula, the result is `o ⊕ ((o AND 8) ÷ 4)`. The term `(o AND 8) ÷ 4` moves bit 3 down to bit 1.

(a) Column k = 0. Take the offsets of rows 0 and 1 (e = 0). Write the 4 bits, the XOR, and the bank group before and after.

(b) Row 1, all four chunks (k = 0 to 3). Are the bank groups still different after the swizzle?

(c) Column k = 1, rows 0 and 1. What is the conflict degree before and after?

### Practice 4 (★★): The Nsight report says 8.0: read the average conflict degree and fix the stride

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p04)

A teammate profiled the plain unswizzled transpose from section 13 (`mode="plain"` on a 4096 × 4096 element FP32 matrix, 32 × 32 `SmemAllocator` tiles, and a 32 × 8 thread block on B300). Each column read uses a stride of 32 words. The Nsight Compute counters for the shared memory loads appear below.

```
ncu excerpt · B300 · plain transpose · shared load counters
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum      : 16,902,669
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum  : 16,378,381
(ideal: a 4 B access takes 1 wavefront per request)
```

(a) Find the average conflict degree, the number of excessive wavefronts, and the share of all wavefronts that is wasted.

(b) If the stride is a whole number of words, which strides of 64 words or less cause a conflict degree of 8?

(c) What is the smallest change to a stride of 8 words that removes the bank conflict?

(d) In one phase, 8 lanes request the words 0, 0, 0, 0, 32, 64, 1, and 33. What is the conflict degree?

(e) Write code that finds the answer to (b).

### Practice 5 (★★★): Is two cells of padding enough? Padding size and stage count for an ldmatrix tile

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p05)

An FP16 tile has 128 rows and 64 columns, and one row is 128 B. A GEMM kernel reads the tile with PTX `ldmatrix.sync.aligned.x4.m8n8.shared.b16` (the hardware warp-level matrix load instruction). A teammate says, "We have conflicts, so add padding." The teammate suggests 1, 2, or 8 elements of padding.

In one phase, 8 rows read the same 16 B chunk. Each pipeline stage holds two tiles, A and B. A thread block can use up to 227 KiB of shared memory (227 × 1,024 B).

(a) What is the conflict degree of one ldmatrix phase with padding 0, 1, 2, and 8 elements? Write invalid if the ldmatrix address rule fails.

(b) What is the smallest padding that keeps 16 B alignment?

(c) Find the shared memory per stage without padding and with padding. Then compare how many stages fit in 227 KiB. How much space is left over?

(d) How strong is the case for switching to swizzle, based on this result?

### Practice 6 (★★★): A TMA buffer that fails without a crash: 128B swizzle physical addresses and the alignment bug

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p06)

TMA (Tensor Memory Accelerator, hardware that copies tiles asynchronously between global and shared memory via `cpasync.make_tiled_tma_atom`) writes a tile into shared memory in 128B swizzle mode (`SWIZZLE_128B`). A consumer then reads the tile at logical byte address `base + 128 · row + 16 · chunk`.

The consumer assumes the `SmemAllocator` buffer base is aligned to 1,024 B (`smem.allocate_tensor(..., 1024)`) and applies `make_swizzle(3, 4, 3)` to the offset from the base. The TMA hardware applies the same swizzle to the absolute shared memory byte address (section 8).

(a) With base = 0 B, what are the logical and physical addresses of row 13, chunk 5?

(b) With base = 1,024 B, what is the physical address of row 9, chunk 0?

(c) Take the 8 rows × 8 chunks = 64 positions. For bases of 0, 1,024, 2,048, 128, 256, and 512 B, how many positions do the consumer and TMA point to at different addresses?

(d) With base = 128 B, where does the consumer read and where does TMA write for row 0, chunk 0?

(e) How do you fix it?

### Practice 7 (★★★★): 8192×8192 transpose: is shared memory time or HBM time the bottleneck?

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p07)

A CuTe Python kernel transposes an 8192 × 8192 `Float32` matrix in 32 × 32 `SmemAllocator` tiles (synchronizing between the write and read phases with `arch.sync_threads()`). For one tile, a warp writes 32 rows (32 requests) and then reads 32 columns (32 requests). A request is one warp access.

Compare three layouts: row pitch 32 elements (plain), row pitch 33 elements (padded), and `make_swizzle(5, 0, 5)` composed via `make_composed_layout`.

This problem uses a simple performance model, not a B300 measurement. Assume 148 SMs/GPU on B300, a maximum SM clock of 2.032 GHz, and 1 wavefront/cycle/SM for shared memory.

Use the measured HBM peak of 6,720.7 GB/s per GPU from Chapter 1 (vendor peak: 8 TB/s per GPU). The transpose reads `8,192²` elements × 4 B/element and writes the same amount.

(a) What is the sum of wavefronts per tile for each of the three layouts?

(b) How many tiles are there, and what is the total wavefront count for plain?

(c) What are the shared memory times (plain and padded) and the HBM time, in µs?

(d) Which one is the bottleneck, and how does that change after padding?

(e) Where is this model least reliable?

### Practice 8 (★★★★): Code review: find the bugs in three swizzle implementations

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p08)

For an FP16 tile with 128 B rows (8 rows × 64 elements), the correct function is `offset ^ ((offset & 0x1C0) >> 3)`, which is `make_swizzle(3, 3, 3)`. The review found three implementations.

```python
def A(o): return o ^ ((o & 0x1C0) << 3)                # direction?
def B(o): return o ^ ((o & 0x038) >> 3)                # mask?
def C(byte_addr): return swizzle(byte_addr, 3, 3, 3)   # unit? (make_swizzle(3, 3, 3))
```

(a) On the inputs 0 to 511, are the three functions in range, one-to-one (bijection), and self-inverse (involution)?

(b) Where does A send offsets 64 and 448?

(c) What is the conflict degree of one FP16 ldmatrix phase (8 rows × chunk k) for each function? C takes a byte address.

(d) For each bug, write one sentence on its cause and one on its symptom. Then fix it.

### Practice 9 (★★★★): A new data type: derive make_swizzle(B, M, S) for FP16, FP32, and int8 tiles

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p09)

A 128 B row is one bank line. A warp reads a tile of these rows in 16 B vectors, which is the unit of `128-bit CopyUniversalOp` and PTX `ldmatrix`. Section 6 showed that FP16 uses `make_swizzle(3, 3, 3)`.

The team now adds FP32 tiles (4 B per element), with 32 elements per row, and int8 tiles (1 B per element), with 128 elements per row.

(a) Derive (B, M, S) for the three dtypes from first principles.

(b) Show that the derived swizzle gives conflict degree 1 in every phase of an 8-row × 8-chunk tile. Show that without a swizzle the conflict degree is 8.

(c) What happens if you copy `make_swizzle(3, 3, 3)`, which is in element units, to int8?

### Practice 10 (★★★★★): Write an ldmatrix.x4 address generator and count wavefronts

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p10)

Write a new CuTe Python address generator (using `lane, _, _ = arch.thread_idx()` and `make_composed_layout`) for PTX `ldmatrix.sync.aligned.x4.m8n8.shared.b16` (the hardware warp-level matrix load instruction) on an FP16 tile (2 B per element). The row pitch is 64 elements (128 B per row), and the lane rule from section 5 applies.

(a) For k0 = 0, what is the element offset of lane 13? For k0 = 16, what is it for lane 16?

(b) After `make_swizzle(3, 3, 3)`, what are the offsets of lanes 8 to 15?

(c) For k0 = 0, 16, 32, and 48, what is the total wavefront count for one warp under three cases: no swizzle, `make_swizzle(3, 3, 3)`, and 8-element padding (row pitch 72 elements)?

(d) Write the code.

### Practice 11 (★★★★★): Compose a layout with a swizzle: one swizzle, two layouts, two offsets

[Worked solution in Chapter 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch06.html#ch06:p11)

A tile of 8 rows and 64 columns of FP16 elements uses `make_swizzle(3, 3, 3)` via `make_composed_layout(make_swizzle(3, 3, 3), 0, outer)`. The team tests both row-major and column-major outer layouts to compare them.

Row-major is `(8, 64):(64, 1)` with offset `64r + c`, and column-major is `(8, 64):(1, 8)` with offset `r + 8c`.

CuTe Python applies the outer layout first and the swizzle second, so the physical offset is `swizzle(outer(r, c))` (section 9; Chapter 2 covers layout algebra and composition).

Answer these questions for the coordinates (1, 0), (3, 2), (5, 18), and (7, 63).

(a) For row-major, find the offset before the swizzle and the physical offset after it.

(b) Do the same for column-major.

(c) Which bits of the offset hold the row number in each layout? Use this to explain the different results.
