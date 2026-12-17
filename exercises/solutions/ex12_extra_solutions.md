# Chapter 12 · Extra practice solutions

[Problems](../problems/ex12_extra_practice.md) · Run `python3 -m pytest -q exercises/test_practice_ch12_extra.py` from the book root.

## Extra 1 solution · Size and cosize

The two rows cover offsets 0–3 and 4–7. There are **eight** logical elements and the last offset is 7, so `cosize` is also **eight**. All offsets are used.

Coordinate (1, 2) maps to $4+2=$ **6**. Linear index 3 splits into (1, 1) because $3=1+2\times1$. Its offset is $4+1=$ **5**.

## Extra 2 solution · Coalescing a layout with gaps

The first mode’s size times its stride is $2\times2=4$, the stride of the next mode. The modes therefore merge into **`8:2`**.

Both layouts produce offsets `0, 2, 4, 6, 8, 10, 12, 14`. The eight logical entries still span 15 slots. Coalescing leaves all seven gaps in place.

For example, index 6 gives $6\times2=12$. In B the same index has coordinate (0, 3), hence offset $0\times2+3\times4=12$.

## Extra 3 solution · Composing with a tiler

T selects indices 0, 2, 4 and 6. A has compact colex strides, so each linear index equals its offset. The composition is **`4:2`**, four elements at stride two.

These are the elements of row zero. The final index $c=3$ selects $T(3)=6$, coordinate **(0, 3)** of A.

## Extra 4 solution · Selecting a local tile

Tile (1, 1) starts at element (2, 4), offset $2\times8+4=$ **20**. It inherits the parent strides, giving `(2,4):(8,1)`. In colex order, alternate between the rows to get `20, 28, 21, 29, 22, 30, 23, 31`.

There are two tiles along each axis. Moving down one tile advances two rows (16 elements), and moving right advances four columns. Thus `zipped_divide` gives `((2,4),(2,2)):((8,1),(16,4))`.

## Extra 5 solution · Swizzling eight offsets

The result is **`0, 1, 2, 3, 5, 4, 7, 6`**. Bit 2 is clear for the first four offsets and set for the last four. Only the last four flip bit 0.

Bit 2 itself stays unchanged, so the second application flips exactly the same bits and restores the original order.

## Extra 6 solution · Swizzling an FP32 column

Without the swizzle, column zero starts at words `0, 8, 16, 24, 32, 40, 48, 56`. Banks 0, 8, 16 and 24 each serve two distinct words, giving **two wavefronts**.

In $8r$, bits 3–5 contain $r$. XOR them into bits 0–2 to get `0, 9, 18, 27, 36, 45, 54, 63`. The banks are `0, 9, 18, 27, 4, 13, 22, 31`. All eight are distinct, so **one wavefront** suffices.

For (3, 0), the layout gives 24 and the swizzle gives `24 ^ 3 = 27`.

## Extra 7 solution · Which thread owns an element?

Write $t=t_0+2t_1$ and $v=v_0+2v_1$. The layout puts those four bits in the order $t_0+2v_1+4v_0+8t_1$. Each has a distinct place, so the 16 pairs cover indices 0–15 exactly once.

Element (1, 2) has index $1+4\times2=9$. Only the 1 and 8 bits are set, so **thread 3, value 0** owns it.

Thread 0’s values map to indices 0, 4, 2 and 6. Take the remainder and quotient by four to get **(0, 0), (0, 1), (2, 0), (2, 1)**.

## Extra 8 solution · Shared memory for a BF16 GEMM

The A tile needs 16,384 bytes and B needs 32,768, giving **49,152 bytes per stage**. The two output buffers need $2\times128\times32\times2=16{,}384$ bytes.

The heuristic leaves $232{,}448-2(1{,}024+16{,}384)=197{,}632$ bytes, enough for **four stages**. The barrier region uses $16(4+1+1)=96$ bytes, rounded to 128. The actual allocation is $128+16{,}384+4\times49{,}152=$ **213,120 bytes**.

With the driver reservation, each CTA costs 214,144 bytes of the SM’s 233,472. TMEM could hold two 256-column accumulators, but shared memory limits residency to **one CTA per SM**.

## Extra 9 solution · Double-buffered accumulators

Round the combined request $2N$ up to a power of two. Divide 512 by the allocation to get the TMEM limit.

| $N$ | Required | Allocated | CTAs per SM |
|--:|--:|--:|--:|
| 64 | 128 | 128 | 4 |
| 96 | 192 | 256 | 2 |
| 160 | 320 | 512 | 1 |
| 224 | 448 | 512 | 1 |
| 320 | 640 | Too large | 0 |

For $N=320$, split the tile along N or keep a single accumulator. A single buffer would need all 512 columns after rounding.

## Extra 10 solution · Which counts belong at compile time?

The two inputs need 32,768 bytes per stage. The Extra 8 rule leaves $232{,}448-2\times1{,}024=230{,}400$ bytes, enough for **seven stages**. This kernel needs that count at compile time because it sets the shared array size.

For K values 4,096, 1,000, 4,096 and 64, the iteration counts are **64, 16, 64 and 1**. Specializing on the count produces three variants. A runtime bound lets one kernel handle all four calls.

## Extra 11 solution · A wrong row stride

Both layouts have 512 logical FP16 values (1,024 bytes). The compact layout ends at $63\times8+7=511$, so its `cosize` is 512.

The edited layout ends at $63\times64+7=4{,}039$. Its last store starts at byte 8,078 and needs an allocation of **8,080 bytes**. In fact, row 8 already starts at offset 512, one element past the original allocation.

Restore `tile = cute.make_layout((64, 8), stride=(8, 1))`.

## Extra 12 solution · A missing partial tile

`100 // 64` launches just one tile, covering rows 0–63. Use `num_row_tiles = cute.ceil_div(M, 64)` to launch **two**.

The second `local_tile` spans logical rows 64–127. Only rows 64–99 contain data. Predicate loads and stores on `row < M`, and supply a neutral value for masked lanes if they participate in a reduction. Forming the tile view does not guard its accesses.

## Extra 13 solution · A short transaction count

A contributes $128\times64\times2=16{,}384$ bytes and B contributes $192\times64\times2=24{,}576$. Set `self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size`. For one CTA the total is **40,960 bytes**.

With only A’s bytes registered, A can bring the transaction count to zero while B is still in flight. If all arrivals are in, the phase can end and consumers can read incomplete data.

## Extra 14 solution · Publishing a buffer to TMA

The output has $256/32=$ **eight subtiles**. Each holds $128\times32\times2=8{,}192$ bytes, so the full output is 65,536 bytes and two staging buffers occupy 16,384 bytes.

The writers use the generic proxy and TMA reads through the async proxy. Each writer must issue `cute.arch.fence_proxy("async.shared", space="cta")` after its copy and before `pipeline.sync(barrier_id=1)`. The barrier lets the issuing warp wait for every writer’s fence. Without those fences, visibility depends on timing.

## Extra 15 solution · Padding a column read

At pitch 16 the offsets are $0,16,32,\ldots,240$. Even rows hit bank 0 and odd rows hit bank 16. Each bank serves eight distinct words, giving **eight wavefronts**.

At pitch 17 the banks are `0, 17, 2, 19, 4, 21, 6, 23, 8, 25, 10, 27, 12, 29, 14, 31`. All are distinct, so the read takes **one wavefront**.

The last row starts at $15\times17=255$ and uses 16 words. The span grows from 256 to 271 words, a cost of **60 bytes**. Allocating 17 words for every row would also pay for padding after the last row.

## Extra 16 solution · Choosing a swizzle

Each 16-byte chunk spans four banks. Without a swizzle the rows start at word $32r$, so all eight threads use banks 0–3 and need **eight wavefronts**.

`S<2,3,3>` puts the low two bits of $r$ into the chunk index. Rows $r$ and $r+4$ still share a group of banks, giving **two wavefronts**.

Choose **`S<3,3,3>`**. All three row bits now select the chunk. The first banks are 0, 4, 8, 12, 16, 20, 24 and 28. Each thread uses four consecutive banks, so **one wavefront** serves all 128 bytes.
