# GPU programming cheat sheet {#app:cheatsheet}

::: chapterlead
The new kernel is faster, but `C[17,2]` fell from 44 to 14. Find the missing $6 × 5$ before interpreting a timer. Use these three checks to locate the first wrong value, then use the hardware table to estimate what a correct implementation could do.
:::

- **[Normalize a row](#rmsnorm-start).** For `[3, 0, 0, 0, 4]`, unit weights and epsilon $10^{-6}$, the sum of squares is $9+16=25$. Expect $3/\sqrt{25/5+10^{-6}}≈1.34164$ at column 0, or 1.34375 after BF16 rounding. An answer near 2.23607 suggests a missing 16. Try [a longer row](#rmsnorm-audit) that puts the 4 in a different warp.
- **[Multiply two matrices](#gemm-start).** In `C = A @ B`, keep the 30 from $k=3$ when the 14 from $k=67$ arrives. Initialize the accumulator once per output. A reset at every 64-wide tile leaves 14 for $K=128$ and zero for $K=512$.
- **[Attend to the prefix](#fa4-start).** With equal query and key lengths, query 129 can see keys 0–129. Key 130 gets zero weight even with score 32. When only this query supplies an output gradient, key 130 must also get zero key and value gradients.

**A useful second test.** Move the 4 to another column of the same RMSNorm row. Its square still counts, so the first output stays fixed as long as the 3 stays put. Move only the 2 in A from feature 67 to 68 and leave B alone. The 7 now meets a zero, so the answer falls to 30. Move a large future attention score inside the visible prefix and its value can dominate the result. In each case the first question is which inputs still meet at the output. [Try three more boundary cases](#kernel-exercises).

## B300 hardware limits {#blackwell-ultra-b300-sm103-quick-numbers}

The table uses the B300 SXM6 in [Chapter 1](#ch01). Peak rates are per GPU. Use the precision and memory level that match your kernel.

::: {.tablewrap widths="0,30,38"}
| **Quantity** | **Value** | **Note** |
|:-|:---|:---|
| Streaming Multiprocessors | 148 SMs | [Chapter 1](#ch01:device-limits) shows how to check the count on your GPU |
| Max Threads / SM | 64 warps = 2,048 threads | 32 threads per warp, 4 warp schedulers/SM |
| Registers per SM | 65,536 × 32 bits = 256 KiB | Up to 255 per thread, allocated in groups of 256 per warp |
| Shared memory per SM | 228 KiB | Allow 1 KiB per CTA for the driver. A single CTA can opt in to 227 KiB. |
| Tensor Memory per SM | 256 KiB | 128 rows × 512 columns × 32 bits |
| Shared memory banks | 32 × 4 B | Consecutive 32-bit words use consecutive banks |
| HBM3e bandwidth | 8 TB/s | Peak bandwidth across all HBM stacks on one GPU |
| Peak Dense BF16 | 2,250 TFLOP/s | Dense Tensor Core throughput per GPU |
| BF16 Ridge Point | 281.25 FLOP/B | 2,250 TFLOP/s ÷ 8 TB/s |
| NVLink 5 (Bidirectional) | 1.8 TB/s | 900 GB/s unidirectional per GPU |
:::

## Part I · Foundations & CuTe Layouts {#part-i-foundations-cute-layouts}

### GPU Hardware, SIMT & Roofline {#gpu-hardware-simt-roofline}

::: cardmeta
Ch01 · Part I · Foundations & CuTe Layouts
:::

- **Arithmetic intensity** is the work per byte transferred. Below the [ridge point](#ch01:roofline) (281.25 FLOP/B for dense BF16 on B300), the bandwidth bound is tighter. Above it, the compute bound is tighter.

- **Time bound.** Take the larger of `FLOP / peak FLOP per second` and `bytes / peak bytes per second`.

- **Little’s law** gives the average bytes in flight as bandwidth × latency. At 8 TB/s and 500 ns that is 4,000,000 B (3.81 MiB) across the GPU.

- **Occupancy.** Take the smallest block count allowed by threads, registers and shared memory, capped at 32 blocks per SM. Multiply by warps per block and divide by 64 to get the theoretical occupancy for these limits.

- **Allocation.** Round register use up to a multiple of 256 per warp. Allow 1 KiB of reserved shared memory per block, leaving 227 KiB with opt-in.

### CuTe Layout Algebra {#cute-layout-algebra}

::: cardmeta
Ch02 · Part I · Foundations & CuTe Layouts
:::

- **Find one value.** Thread 3 reads its third value at $9+2×2=13$ in the [complement example](#ch05:complement). At four bytes per element, the first byte is 52 from the base.

- **Offset.** Pair the shape and stride modes, then evaluate `dot(coord, stride)`.

- **Scalar index.** CuTe converts it to coordinates with the leftmost mode changing fastest (colexicographic order). The strides then determine the storage order.

- **Size.** `size(L)` counts logical positions. For a nonnegative, zero-based layout, `cosize(L)` is one plus the largest offset. Gaps count toward that span.

- **Coalescing.** Adjacent modes merge when `stride[i+1] == shape[i] * stride[i]`. A unit extent can be dropped.

- **[Complement](#ch05:complement).** For `4:2` and 24 slots, add each start in `[0, 1, 8, 9, 16, 17]` to the four offsets `[0, 2, 4, 6]`. The 24 sums cover the row once.

- **[Composition](#ch05:composition)** evaluates `A(B(x))`. [Logical divide](#ch05:divide) splits an existing layout into tiles. Logical product repeats one tile according to a second layout.

- **[Thread–value layout](#ch05:tv).** Fix the thread and vary the value index to check which cells one lane owns. Apply the storage layout to those cells before checking contiguity and alignment.

### Coalescing, TiledCopy, Collectives & Scan {#coalescing-tiledcopy-collectives-scan}

::: cardmeta
Ch03 · Part I · Foundations & CuTe Layouts
:::

- **Sectors.** Count distinct 32-byte sectors touched by one warp instruction. A 128-byte line contains four sectors.

- **Stride.** From a sector-aligned base, 32 adjacent FP32 reads touch four sectors. At stride 32 they touch 32 sectors, using 12.5% of the requested bytes. Cache hits can reduce the traffic to HBM.

- **Vector copies.** Four adjacent FP32 values per thread can fit one `LDG.E.128` if the address is 16-byte aligned. Verify the caller's alignment before setting `assumed_align=16`. Check the [generated load](#ch17:three-stacks).

- **Warp reduction.** In a full warp, use butterfly shuffles at distances 16, 8, 4, 2 and 1. Add the received value at each step and every lane ends up with the sum.

- **Block reduction.** Store one partial per warp in shared memory and synchronize the CTA. Warp 0 loads the partials, fills unused lanes with zero and repeats the shuffle reduction.

## Part II · Compile Pipeline, ISA & Profiling {#part-ii-compile-pipeline-isa-profiling}

### CuTe Compile Pipeline, PTX, SASS & Proxies {#cute-compile-pipeline-ptx-sass-proxies}

::: cardmeta
Ch04 · Part II · Compile Pipeline, ISA & Profiling
:::

- **Proxies.** Ordinary shared stores and TMA reads use different access paths. A CTA barrier by itself does not establish ordering across those proxies.

- **Before a TMA store.** Each writer calls `cute.arch.fence_view_async_shared()` after writing shared memory. Synchronize the writers with the issuing thread before it starts the transfer.

- **Ordering.** A compiler barrier can restrict the compiler’s reordering. Ordering accesses across hardware proxies requires the appropriate [proxy fence](#ch03:proxy).

- **Boundaries.** A zero-filled TMA load still accounts for the entire destination box. Include the padded elements in the expected transaction bytes.

- **Inspection.** Follow the [CuTe compilation pipeline](#ch03:pipeline) from the Python source to PTX and SASS. Check instruction width and register use in the final code.

### Profiling, Debugging & Determinism {#profiling-debugging-determinism}

::: cardmeta
Ch05 · Part II · Compile Pipeline, ISA & Profiling
:::

- **Scope.** Use the GPU timeline to locate gaps between launches. Check [throughput counters](#ch11:ncu) for a kernel that accounts for substantial time.

- **Throughput.** Compare SM, DRAM, L2 and L1 throughput separately. High memory throughput can come from an on-chip cache. Low utilization alone does not identify the cause.

- **Warp stalls.** Check the dependency behind `long_scoreboard` or `short_scoreboard`. A warp at `barrier` awaits other threads. A `not_selected` warp was eligible to issue.

- **Correctness.** Start with Compute Sanitizer's `memcheck` for invalid accesses, `racecheck` for shared hazards and `synccheck` for synchronization errors.

- **Tolerance.** Compare with a higher-precision reference and check for unexpected nonfinite outputs. Use an absolute bound near zero. Relative error alone can be misleading after cancellation.

## Part III · Shared Memory & the GEMM Ladder {#part-iii-shared-memory-the-gemm-ladder}

### Shared Memory Banks & Swizzling {#shared-memory-banks-swizzling}

::: cardmeta
Ch06 · Part III · Shared Memory & the GEMM Ladder
:::

- **Bank.** Compute `(byte_addr // 4) % 32`. Within one wavefront, reads of different words in the same bank conflict. Reads of the same word can broadcast.

- **Swizzle.** For positive `S`, `make_swizzle(B, M, S)` XORs the `B` bits starting at bit `M + S` into the `B` bits starting at bit `M`. The lowest `M` bits stay unchanged.

- **128-byte rows.** In 16-bit element units, `make_swizzle(3, 3, 3)` permutes eight 16-byte chunks per row. The first chunks of eight successive rows now occupy disjoint bank groups.

- **Units.** For BF16 row 1, column 0 at pitch 64, the unswizzled offset is 64 elements. The XOR changes it to 72 elements, or byte 144. That moves the first word from bank 0 to bank 4 for a 128-byte-aligned base.

- **Alignment.** For `ldmatrix.m8n8.b16`, each 16-byte row needs a 16-byte-aligned start.

- **Padding.** Adding one FP16 element changes the row pitch by two bytes and can break that alignment. A compatible XOR swizzle preserves the pitch.

### The GEMM Optimization Ladder {#the-gemm-optimization-ladder}

::: cardmeta
Ch07 · Part III · Shared Memory & the GEMM Ladder
:::

- **Work.** An $M\times N$ output with reduction depth $K$ takes $2MNK$ FLOP, counting a multiply and add separately.

- **Reuse.** One outer product reads $T_M+T_N$ values and performs $T_M T_N$ FMAs. Staging a tile lets multiple warps share inputs.

- **Two buffers.** For $n$ tiles, load time $L$ and compute time $C$, ideal overlap gives $L+C+(n-1)\max(L,C)$. The first load and last computation remain exposed.

- **BF16 throughput.** At $M=N=K=8192$, the [one-CTA and two-CTA paths](#ch04:b300-tc-ladder) both perform $2^{40}$ FLOP. At 2,250 TFLOP/s, the arithmetic time floor is about 489 µs.

- **L2 reuse.** Group nearby output tiles so CTAs can reuse A or B before eviction. Check the L2 hit rate and HBM bytes.

## Part IV · Asynchronous Pipelines & Blackwell tcgen05 {#part-iv-asynchronous-pipelines-blackwell-tcgen05}

### Hopper TMA, mbarrier & Pipelines {#hopper-tma-mbarrier-pipelines}

::: cardmeta
Ch08 · Part IV · Asynchronous Pipelines & Blackwell tcgen05
:::

- **Copy issue.** Each participating thread supplies addresses for `cp.async`. One elected thread can issue a TMA tensor transfer using a tensor map and coordinates.

- **Barrier phase.** The hardware advances the phase when both pending arrivals and outstanding transaction bytes reach zero. A wait observes completion. Several threads can wait for the same phase.

- **Stage count.** Estimate the time from claiming a buffer to its release. Divide by the target interval between successive tiles and round up. Check the resulting shared-memory footprint.

- **Warp specialization.** Producer warps issue copies and consumer warps issue MMA. If their register needs differ, budget both groups before using `setmaxnreg`.

- **Ring buffer.** The producer waits for an empty stage and sets the expected byte count on its full barrier. Consumers wait for the transfer to complete and release the stage only after the last asynchronous read finishes.

### Blackwell tcgen05, TMEM & CuTe DSL {#blackwell-tcgen05-tmem-cute-dsl}

::: cardmeta
Ch09 · Part IV · Asynchronous Pipelines & Blackwell tcgen05
:::

- **Issue.** One elected thread issues a `tcgen05.mma`. A Hopper WGMMA uses a 128-thread warpgroup.

- **TMEM.** Each SM holds 128 rows of 512 32-bit words. Moving accumulators there reduces register pressure, though the epilogue still needs registers.

- **Two CTAs.** A CTA pair cooperates on one MMA. Count multicast savings separately for A and B, according to which operand tiles the CTAs share.

- **Block scaling.** MXFP8 uses one E8M0 scale per 32 values. NVFP4 uses one UE4M3 scale per 16 values and a tensor-wide FP32 scale.

- **Allocation.** For standard non-exclusive TMEM allocation, request a power of two from 32 to 512 columns. Relinquish the permit after the last request. Free the columns after the last use.

## Part V · Fusion & FlashAttention {#part-v-fusion-triton-flashattention}

### Kernel Fusion and RMSNorm in CuTe Python {#triton-inductor-fusion-design}

::: cardmeta
Ch10 · Part V · Fusion & FlashAttention
:::

- **Traffic saved.** Eliminating an intermediate of $S$ bytes can remove a store and a later load, or $2S$ logical bytes. Measure how much of that traffic reached HBM.

- **RMSNorm.** In the [fused residual add](#ch10:cute-fusion), compute `h = BF16(x + r)` after adding in FP32. Square the widened `h`. Write `h` for the residual connection and `BF16(h * scale * w)` for the current layer. Zero any padded entries before the sum of squares and divide by the true row width.

- **Autograd.** The backward pass needs the reciprocal RMS and the residual. Account for the bytes needed to save them if the forward pass returns both.

- **Tuning.** Vary tile size, warp count and stage count. Test the tails for every candidate. A mask cannot fix a tile that leaves part of a row uncovered.

- **Fusion.** Compare the saved launches and memory traffic with any extra work, spills or loss of parallelism.

### FlashAttention (FA1 to FA4) & Block-Sparse {#flashattention-fa1-to-fa4-block-sparse}

::: cardmeta
Ch11 · Part V · Fusion & FlashAttention
:::

- **Online softmax.** When a finite row maximum rises from $m$ to $m'$, multiply the previous denominator and unnormalized output by $\exp(m-m')$. When the reference changes from 3 to 5 in natural-log units, the factor is $e^{-2}≈0.135335$. Skip empty tiles and guard the final division. For an entirely masked row the teaching convention returns zero output and a log sum of $-\infty$.

- **FA1 and FA2.** Tiling avoids writing the full score matrix to HBM. FA2 divides once at the end and parallelizes over query tiles.

- **FA3.** Hopper can overlap TMA, WGMMA and softmax across warpgroups. The FP8 path uses block quantization and a Hadamard transform.

- **FA4.** Blackwell keeps accumulators in TMEM and can shift part of the exponential work onto FMA pipelines.

- **Bottom-right causal mask.** Query row $i$ may attend to key column $j$ if $j\le i+n_k-n_q$. Skip a block if all its columns are too far right for every row. Mask individual entries in blocks that cross the boundary.

## Part VI · Python-Native GPU Compilers & DSLs {#part-vi-python-native-gpu-compilers-dsls}

### CuTe DSL Synthesis, MLIR & TVM-FFI {#cute-dsl-synthesis-mlir-tvm-ffi}

::: cardmeta
Ch12 · Part VI · Python-Native GPU Compilers & DSLs
:::

- **Decorators.** Use `@cute.jit` for host launch code and `@cute.kernel` for the device entry point.

- **Shared storage.** Put stages and barriers in `@cute.struct`. Count alignment gaps as well as the payload.

- **PyTorch interop.** `from_dlpack` can share tensor storage. Measure conversion and argument handling separately from GPU execution.

- **Specialization.** Mark fixed tile dimensions with `cutlass.Constexpr`. Keep dimensions dynamic when a new size should reuse the compiled kernel.

- **Inspection.** Check offsets for a small tile, then inspect the generated copy and MMA instructions at the production shape.

### Python GPU Programming with Threads and Tiles {#python-native-cuda-cutile-cuda.core-helion-tilelang}

::: cardmeta
Ch13 · Part VI · Python-Native GPU Compilers & DSLs
:::

- **Ownership.** For a row of 4,096 values split over 256 threads, each thread owns 16 columns. Write down the columns assigned to the first two lanes before counting sectors.

- **Interleaving.** With column `k * 256 + t`, neighboring threads read neighboring elements. With `t * 16 + k`, one thread owns a contiguous run.

- **Reduction.** Each of the eight warps contributes a partial sum of squares. Every warp needs the same row scale, even when all the nonzero values fall in one warp.

- **Rounding.** Check the dtype of the residual used in the sum of squares. Rounding it to BF16 before squaring can change the normalized result.

- **Comparison.** Hold the input, rounding convention and timing window fixed. Include compilation and tuning only when measuring first-call latency.

## Part VII · Multi-GPU Serving & MoE {#part-vii-multi-gpu-serving-moe}

### Multi-GPU Scaling & LLM Inference Serving {#multi-gpu-scaling-llm-inference-serving}

::: cardmeta
Ch14 · Part VII · Multi-GPU Serving & MoE
:::

- **Before squaring.** Partial dot products 2 and 3 for one entry give $(2+3)^2=25$. Two finished entries give $2^2+3^2=13$. Check which one each rank holds before selecting the collective.

- **Ring all-reduce.** For $p$ ranks and an $S$-byte tensor, each rank sends $2(p-1)S/p$ bytes and receives the same amount. In-switch reduction uses a different traffic model.

- **AdamW state.** BF16 weights and gradients plus FP32 master weights and two moments cost 16 bytes per parameter. Apply the sharding factor separately to each part.

- **Sequence parallelism.** Split normalization and dropout activations along the sequence. Replacing an all-reduce with reduce-scatter and all-gather can preserve total bytes while changing where communication occurs.

- **Long contexts.** Ring attention circulates KV blocks. Ulysses redistributes heads with all-to-all. Check how many heads each rank can own.

- **Decode.** At batch one, count weight and KV reads per generated token. Batching reuses weights across requests, while KV traffic grows with their context lengths.

### Mixture-of-Experts, NVFP4 & Grouped GEMM {#mixture-of-experts-nvfp4-grouped-gemm}

::: cardmeta
Ch15 · Part VII · Multi-GPU Serving & MoE
:::

- **Routing.** Routing $T$ tokens to $K$ experts each gives $TK$ assignments. Rounding each of $E$ experts up to a multiple of $b$ rows adds at most $b-1$ rows per expert. Reserve $TK+E(b-1)$ rows before graph capture.

- **Padded rows.** With eight [assignments](#ch15:histogram-scan), slot 10 can still hold assignment 7. Skip the sentinel 8 before computing `divmod(7, 2)`, which recovers token 3 and its second route.

- **NVFP4 storage.** Sixteen E2M1 values plus one UE4M3 scale take nine bytes. Count the tensor-wide FP32 scale and any layout padding separately.

- **SM103.** Eight K=96 instructions cover a reduction depth of 768. With one [NVFP4 block scale](#ch15:dual-scale) per 16 values, that spans 48 scales per row.

- **Grouped GEMM.** For small expert batches, try computing $(AB)^\mathsf{T}=B^\mathsf{T} A^\mathsf{T}$ to move tokens from the M axis to N. Compare the padded tile counts before and after the swap.

- **SwiGLU.** Fusing activation and requantization into the FC1 epilogue can avoid storing and reloading the two projections. Include routing and packing when reporting layer time.

## Part VIII · Megakernels, Compilers & Capstones {#part-viii-megakernels-compilers-capstones}

### Megakernels, CLC & Stream-K {#megakernels-clc-stream-k}

::: cardmeta
Ch16 · Part VIII · Megakernels, Compilers & Capstones
:::

- **CLC.** Launch the logical grid. On successful cancellation, read the canceled cluster’s ID and take over its work. On failure, skip the coordinates and stop issuing requests. Drain outstanding requests and honor any earlier successes. Fence shared memory before reusing the response buffer.

- **Stream-K.** CLC assigns whole tiles. Stream-K can split the K loop of a tail tile across workers at the cost of combining partial results.

- **Cross-CTA handoff.** A cooperative launch can guarantee residency for a grid that fits. Publish the flag with GPU-scope release and observe it with GPU-scope acquire. A delay between polls reduces contention but provides no ordering.

- **Register split.** In the 640-thread example, $128\times64+512\times104=61{,}440$ registers fit the CTA allocation. Check the initial allocation before redistributing registers.

- **Batch crossover.** If a kernel saves launch time but costs more per token, divide the time saved by the extra time per token to estimate the break-even batch size. Test a batch on each side of the estimate.

### GPU Compiler Internals & SASS Scoreboards {#gpu-compiler-internals-sass-scoreboards}

::: cardmeta
Ch17 · Part VIII · Megakernels, Compilers & Capstones
:::

- **Compiler output.** Trace the CuTe layout through MLIR and PTX to the generated SASS. With 128 threads, element 9 belongs to thread 1 in the eight-value layout and thread 9 in the scalar layout. In both, it starts at byte 18 relative to the BF16 row.

- **Layout conversion.** For bijective layouts, $L_{\mathrm{dst}}^{-1} L_{\mathrm{src}}$ maps source ownership to destination ownership over $\mathbb F_2$. Identify the widest exchange required, from register renaming to warp shuffles to cross-warp communication.

- **Address spaces.** A [scratch loop](#ch17:addrspacecast-hazard) may repeat a shared load if the compiler cannot rule out an intervening store to the same location. Keep the destination’s global address space visible.

- **Register limits.** An instruction with 128 distinct destination registers per thread cannot fit a budget of 64. A narrower operation helps only if the compiler can shorten the live ranges.

- **Scoreboards.** In `word1`, bits 46–48 assign a write barrier, 49–51 a read barrier and 52–57 a wait mask. If the producer finishes before the wait, the wait costs no stall cycles. Check the [producer and register](#ch17:sass-scoreboards) when tracing a stall.
