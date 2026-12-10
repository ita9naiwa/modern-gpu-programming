# Phase 2 Plan: CuTe Python (`cutlass.cute`) as Primary Kernel Language (ch01–ch17)

**Status:** Approved (20-minute fleet objection window closed with 0 objections in `notes/PHASE2-OBJECTIONS.md`).
**Target Repo:** `/mnt/home/hyunsungl/space/gpu-engineering-bible-src` (`master`)
**Environment:** `~/.local/envs/carbon-b300` — Python `3.13.5`, PyTorch `2.13.0+cu130` (CUDA `13.0`), `nvidia-cutlass-dsl 4.9.0`, GPU: **NVIDIA B300 SXM6 PC** (`cc 10.3`, `sm_103a`).
**Governing Rulings:** `phase2-cute-python-primary`, `turbo-speed` (Rule 26: HTML-only quick checks, no PDF/EPUB/pytest/Playwright), `no-review-researcher`, `math-display-and-no-dup` (Rule 28), `inline-drills` (Rule 25), `latex-prose-diet` (Rule 19), `no-corny-analogies` (Rule 20).

---

## 1. B300 Feasibility Results (Deliverable B — Executed on B300, Not Guessed)

Verified on B300 (`sm_103a`) with `nvidia-cutlass-dsl 4.9.0` (scripts `docs/phase2_feasibility_b300.py` and `docs/phase2_feasibility_k08_k12.py`, plus existing B300-verified `labs/ch13_evidence/kernels/k2_dense_gemm_1cta.py` and `labs/ch08_tcgen05_cute_dsl_b300.py`):

| # | Kernel Kind | Chapters | B300 Result | Exact 4.9.0 API & Gotchas |
|---|---|---|---|---|
| K01 | Hello / 1D thread indexing (`scale`) | ch01, ch02 | **PASS** (0.0 err) | `@cute.kernel`, `@cute.jit`, `cute.arch.thread_idx/block_idx/block_dim`, `from_dlpack`, `cute.compile` |
| K02 | Vectorized 128-bit I/O + tail predication | ch02, ch04 | **PASS** (0.0 err) | `make_ordered_layout`, `make_layout_tv`, `zipped_divide`, `CopyUniversalOp`, `make_tiled_copy_tv`, `make_identity_tensor`, `elem_less`, `cute.copy(..., pred=...)` |
| K03 | Warp shuffle + reduction + `atomic_add` | ch02, ch09, ch11 | **PASS** (0.0 err) | `arch.lane_idx()`, `arch.shuffle_sync_down/bfly`, `arch.warp_reduction_sum`, `arch.atomic_add(gOut.iterator, val)` |
| K04 | SMEM tiled GEMM + `sync_threads` | ch04, ch05 | **PASS** (0.0 err) | `cutlass.memory.SmemAllocator()` (replaces deprecated `utils.SmemAllocator`), `allocate_tensor`, `cutlass.range_constexpr`, `arch.sync_threads()` |
| K05 | Swizzle + `ComposedLayout` SMEM transpose | ch05, ch06 | **PASS** (0.0 err) | `cute.make_swizzle(B, M, S)`, `cute.make_composed_layout(swz, 0, base)` |
| K06 | Layout algebra (`@cute.jit`) | ch05 | **PASS** | `make_layout`, `size`, `cosize`, `logical_divide`, `composition`, `complement`, `coalesce`, `crd2idx`, `idx2crd` |
| K07 | `cp.async` 128-bit G2S copy | ch04, ch07 | **PASS** (0.0 err) | `cpasync.CopyG2SOp()`, `arch.cp_async_commit_group()`, `cp_async_wait_group(0)`. **Gotcha:** caller MUST pass `from_dlpack(x, assumed_align=16)` or MLIR rejects 32-bit default ptr alignment! |
| K08 | TMA + `mbarrier` pipeline | ch07 | **PASS (via `PipelineTmaUmma`)** | `cpasync.make_tiled_tma_atom(CopyBulkTensorTileG2SOp(), ...)`, `tma_partition` returns `(tAsA, tAgA)` (**SMEM first, GMEM second**). **Gotcha:** use `cutlass.pipeline.PipelineTmaAsync`/`PipelineTmaUmma` with staged SMEM `(M,N,STAGES)` (verified in `labs/ch13_evidence/kernels/k2_dense_gemm_1cta.py`), NOT raw `smem.allocate(8)`! |
| K09 | `tcgen05` + TMEM | ch08, ch15 | **PASS** | `arch.alloc_tmem`, `retrieve_tmem_ptr`, `relinquish_tmem_alloc_permit`, `dealloc_tmem`, `tcgen05.MmaF16BF16Op` (use `cute.nvgpu.OperandMajorMode`, not deprecated `tcgen05.OperandMajorMode`), `SM103MmaMXF4NVF4Op`, `cutlass.memory.TmemAllocator`. Full GEMM verified in `ch08_tcgen05_cute_dsl_b300.py`. |
| K10 | Cluster launch + cluster barrier | ch07, ch08 | **PASS** | `.launch(..., cluster=(2,1,1))`, `arch.block_idx_in_cluster()`, `arch.cluster_arrive()`, `arch.cluster_wait()`, `cute.dsmem.store_to_peer` |
| K11 | Persistent scheduler + `clock64` | ch07, ch16 | **PASS** (0.0 err) | Grid-stride `while tile < num_tiles`, `arch.grid_dim()`, `arch.clock64()`, `arch.smid()`, `cutlass.utils.ClcDynamicPersistentTileScheduler` |
| K12 | Zero-overhead TVM-FFI & `arch.smid()` | ch13, ch17 | **PASS** | `cute.compile(..., options="--enable-tvm-ffi")` accepts raw `torch.Tensor` directly (no `from_dlpack` per call). **Limit:** `arch.inline_ptx` rewrites `%`→`$`, breaking `%smid`/`%clock64` in `ptxas`. |
| K13 | Grouped / ragged expert indexing | ch15 | **PASS** (0.0 err) | Dynamic `while row < end:` with `gOffsets[expert_id]` handles empty experts cleanly. |

**Explicit "Stays CUDA C++ / PTX" Boundaries (with 1-sentence chapter explanation):**
1. **Inline PTX with special registers / `asm volatile` constraints (ch03, ch04 Step 9a, ch06 `ldmatrix`, ch08 PTX anatomy):** `cute.arch.inline_ptx` in `4.9.0` rewrites `%` to `$` and does not expose raw C++ `asm volatile` register-constraint teaching; keep short CUDA C++ / PTX snippets and state why in one sentence.
2. **CUDA Driver / Runtime / Comm C APIs without CuTe DSL wrappers:** `cudaMallocPitch` (ch02), `CUtensorMap` driver struct anatomy (ch07), `cudaEvent_t` (ch11 comparison), `ncclAllReduce` / `nvshmem_float_put` / `cudaGraph_t` (ch12).
3. **Hopper `wgmma` (ch04 Step 9b, ch13):** `wgmma` is unsupported on B300 (`sm_103a`); keep as historical PTX comparison only.

---

## 2. Binding Construct Map (Deliverable C — Progressive First-Use Schedule)

**Rule:** Every CuTe Python construct gets a gentle 1–2 sentence introduction at its **first use** below. **No chapter may use a construct before its introducing chapter** (and later chapters may assume all earlier constructs without re-explaining them).

| Order | Construct / API | First Chapter & Section | Binding 1–2 Sentence Introduction |
|---|---|---|---|
| 1 | `@cute.kernel`, `@cute.jit`, `.launch(grid=..., block=...)` | **ch01** §2 (SM, warp, SIMT) | `@cute.kernel` marks a Python function that compiles to GPU machine code and runs on every thread of a grid; `@cute.jit` marks the host-side launcher that computes grid/block dimensions and invokes `.launch(grid=..., block=...)`. |
| 2 | `cute.arch.thread_idx()`, `block_idx()`, `block_dim()`, `grid_dim()` | **ch01** §2 (SM, warp, SIMT) | `cute.arch.thread_idx()` and `block_idx()` return each thread's `(x, y, z)` coordinates inside its CTA and grid, directly mirroring CUDA's `threadIdx` and `blockIdx` hardware registers. |
| 3 | `cute.Tensor`, `from_dlpack`, `cute.compile`, `cutlass.Float32` / `Int32`, `cute.math.*` | **ch01** §2 (SM, warp, SIMT) | `from_dlpack(t)` wraps a PyTorch GPU tensor as a zero-copy `cute.Tensor` view, and `cute.compile(fn, ...)` JIT-compiles the launcher once for those argument types so subsequent calls execute with minimal Python overhead. |
| 4 | `cutlass.Constexpr`, `cutlass.range_constexpr` | **ch01** §4 (Occupancy) | `cutlass.Constexpr` marks a compile-time constant (like a C++ template parameter), and `cutlass.range_constexpr(N)` unrolls a fixed-trip loop at compile time so indices fold into immediate offsets. |
| 5 | `cute.make_ordered_layout`, `cute.make_layout_tv`, `cute.zipped_divide` | **ch02** §3 (Vectorized I/O) | `make_ordered_layout` and `make_layout_tv` pair a thread grid with a per-thread vector shape, and `zipped_divide(mA, tiler)` splits a global tensor into `((tile_elements), (tile_coords))` so each CTA grabs one tile by index. |
| 6 | `cute.make_copy_atom(CopyUniversalOp())`, `make_tiled_copy_tv`, `cute.copy(..., pred=...)`, `make_identity_tensor`, `cute.elem_less`, `make_rmem_tensor` / `make_fragment_like`, `assumed_align=16`, `.mark_layout_dynamic()` | **ch02** §3 (Vectorized I/O; 2D tile fragments in **ch04** §5; recompilation rules in **ch13** §7.2) | A `CopyAtom` describes one hardware load/store instruction and `make_tiled_copy_tv` replicates it across a CTA; `make_rmem_tensor` / `make_fragment_like` allocate thread-private value and predicate registers so `cute.copy(..., pred=pred)` guards uneven tails while `from_dlpack(x, assumed_align=16).mark_layout_dynamic()` certifies 16 B alignment across variable lengths. |
| 7 | `cute.arch.lane_idx()`, `warp_idx()`, `shuffle_sync_down/up/bfly`, `warp_reduction_sum`, `sync_warp` | **ch02** §4–§5 (Warp shuffle & scan) | `lane_idx()` returns a thread's `0..31` slot within its warp, and `shuffle_sync_*` / `warp_reduction_sum` exchange register values directly across lanes in one warp without touching shared memory. |
| 8 | `cutlass.memory.SmemAllocator`, `allocate_tensor`, `cute.arch.sync_threads()` | **ch02** §4 (Block reduction; 2D SMEM tiling in **ch04** §4) | `SmemAllocator().allocate_tensor(dtype, layout, align)` reserves a typed shared-memory buffer inside the CTA, and `cute.arch.sync_threads()` is the CTA-wide barrier (`bar.sync`) ensuring all threads finish writing before any thread reads. |
| 9 | `cute.arch.atomic_add` (and `atomic_max`/`atomic_cas`), `vote_ballot_sync`, `lanemask_lt`, `popc` | **ch02** §6 (Atomics & warp aggregation) | `cute.arch.atomic_add(ptr, val)` performs a hardware read-modify-write at a memory pointer (`tensor.iterator`), while `vote_ballot_sync` and `popc` aggregate active-lane updates inside a warp before issuing one atomic per warp. |
| 10 | `CUTE_DSL_KEEP=ptx,sass` / `cute.compile(..., options=...)` | **ch03** §1 (Compile pipeline) | Setting `CUTE_DSL_KEEP=ptx,sass` (or passing compiler options to `cute.compile`) saves the exact PTX and SM103 SASS emitted from a `@cute.kernel` so you can inspect the generated instructions directly. |
| 11 | 2D `make_rmem_tensor` (`.fill`, `.load`, `.store`) for outer-product accumulators | **ch04** §5 (Steps 4–5: Register tiling) | `make_rmem_tensor` allocates a 1D/2D thread-private register tile (initialized with `.fill(0.0)`), keeping outer-product operands and accumulators in registers across the $K$-loop. |
| 12 | `cute.nvgpu.cpasync.CopyG2SOp`, `arch.cp_async_commit_group()`, `cp_async_wait_group(N)` | **ch04** §8 (Step 8: Double buffering) | `CopyG2SOp` issues asynchronous global-to-shared copies (`cp.async`) that bypass registers; `cp_async_commit_group` seals a batch and `cp_async_wait_group(N)` stalls until at most `N` batches remain in flight (requires `from_dlpack(..., assumed_align=16)`). |
| 13 | `cute.make_layout`, `size`, `cosize`, `crd2idx`, `idx2crd`, `coalesce`, `composition`, `complement`, `logical_divide`, `local_tile`, `local_partition`, `make_tensor` | **ch05** §2–§11 (Layout algebra & Tensors) | `cute.make_layout(shape, stride)` constructs a first-class mathematical map from coordinates to offsets; `composition`, `complement`, `logical_divide`, and `local_tile` transform layouts algebraically at compile time with zero runtime overhead. |
| 14 | `cute.make_swizzle(B, M, S)`, `cute.make_composed_layout(swz, 0, base)`, `cute.tile_to_shape` | **ch06** §7–§9 (Swizzle & Composition) | `cute.make_swizzle(B, M, S)` creates an XOR bit-permutation over shared-memory addresses, and `make_composed_layout(swz, 0, base)` composes it onto a base tile layout so every access automatically avoids SMEM bank conflicts. |
| 15 | `arch.mbarrier_*`, `arch.elect_one()`, `cpasync.CopyBulkTensorTileG2SOp`, `make_tiled_tma_atom`, `tma_partition`, `cute.group_modes` | **ch07** §3–§4 (mbarrier & TMA) | `arch.mbarrier_*` tracks arrival counts, expected bytes (`tx_count`), and phase parity; `make_tiled_tma_atom` builds a host TMA tensor-map descriptor and `tma_partition` slices `(smem_view, gmem_view)` so one elected thread (`arch.elect_one()`) launches a bulk tile copy. |
| 16 | `cutlass.pipeline.PipelineTmaAsync` / `PipelineTmaUmma`, `CooperativeGroup`, `make_pipeline_state` | **ch07** §4–§5 (TMA & S-stage ring) | `PipelineTmaAsync` wraps an `S`-stage circular buffer of hardware `mbarrier` pairs and `PipelineState` phase bits, tracking producer byte-counts and consumer releases so TMA loads overlap cleanly with compute. |
| 17 | `.launch(..., cluster=...)`, `arch.block_idx_in_cluster()`, `cluster_arrive()`, `cluster_wait()`, `cute.dsmem.store_to_peer` | **ch07** §9 / **ch08** §6 (Cluster & 2-CTA) | Passing `cluster=(cx, cy, 1)` to `.launch` co-schedules CTAs on neighboring SMs; `cluster_arrive`/`cluster_wait` synchronize the cluster and `cute.dsmem` transfers data directly between peer CTAs' shared memories. |
| 18 | `cute.nvgpu.tcgen05` (`MmaF16BF16Op`, `MmaFP8Op`, `SM103MmaMXF4NVF4Op`, `CtaGroup`), `cute.make_tiled_mma`, `cute.gemm`, `cutlass.range` | **ch08** §2 (Anatomy of `tcgen05.mma`) | `tcgen05.Mma*Op` and `cute.make_tiled_mma` describe a Blackwell 5th-generation Tensor Core instruction (1-CTA or 2-CTA), and `cute.gemm(tiled_mma, acc, A, B, acc)` lowers directly to `tcgen05.mma` without writing PTX. |
| 19 | `cutlass.memory.TmemAllocator`, `arch.alloc_tmem`, `retrieve_tmem_ptr`, `tcgen05.make_tmem_copy`, `tcgen05.Ld32x32bOp`, `tcgen05.commit`, `fence_view_async_tmem_load`, `NamedBarrier`, `autovec_copy` | **ch08** §3–§5 (TMEM, completion & pipelined UMMA) | `TmemAllocator` reserves columns of Blackwell's `256 KiB/SM` Tensor Memory (TMEM) for MMA accumulators, `tcgen05.commit` signals an `mbarrier` when asynchronous MMA finishes, and `make_tmem_copy(Ld32x32bOp())` moves results back to registers for the epilogue. |
| 20 | `cute.compile(..., options="--enable-tvm-ffi")`, `@cute.struct`, MLIR dump hooks (`CUTE_DSL_KEEP=ir`) (plus `mark_layout_dynamic()` recompilation rules) | **ch13** §2 & §7 (MLIR, DLPack, TVM-FFI, `@cute.struct`) | `@cute.struct` packs aligned SMEM/mbarrier storage layouts, `mark_layout_dynamic()` avoids shape-driven recompilation, and `--enable-tvm-ffi` exports a C-ABI entrypoint that accepts `torch.Tensor` directly with sub-microsecond launch overhead. |
| 21 | `arch.clock64()`, `arch.smid()`, `cutlass.utils.ClcDynamicPersistentTileScheduler` | **ch16** §2 (CLC & Persistent scheduling) | `arch.clock64()` and `arch.smid()` read hardware cycle counters and SM IDs for persistent-kernel telemetry, while `ClcDynamicPersistentTileScheduler` wraps Blackwell's Cluster Launch Control (`clusterlaunchcontrol.try_cancel`) work-stealing loop. |

---

## 3. Measurement & Quality Rules (Deliverable D)

1. **Preserve all existing B300 logs & numbers.** Never delete an existing CUDA C++ or Triton B300 log.
2. **New B300 run per ported benchmark.** Any ported CuTe Python listing that carries a performance number (bandwidth, TFLOP/s, latency) MUST be executed on B300 (`1` GPU, `--qos=xhigh`, `<=20 min`) with its own kept log under `labs/`. Report the CuTe Python number beside the C++ number if they differ; **never relabel a C++ number as CuTe Python**.
3. **Every new listing runs once on B300** (Turbo rule 26c) and its runnable source is committed under `labs/`.
4. **Turbo HTML-only checks (Rule 26):** No `tectonic`, no `make chapter`, no `make all`, no PDF/EPUB, no `pytest`, no Playwright. Render ONLY your chapter to HTML and grep for raw TeX, missing assets, broken labels, and duplicate Unicode+LaTeX math (Rule 28).
5. **Prose & drills:** Keep prose diet (Rule 19), no corny analogies (Rule 20), and inline drills (Rule 25 — port code inside drills to CuTe Python where the chapter's listings were ported).

---

## 4. ch13 Rewrite Outline & ch14 Touch List (Deliverable E)

### ch13: Synthesis & Deep Dive (MLIR Compilation, Advanced CuTe DSL, Zero-Overhead PyTorch Integration)
**Moves OUT to ch01–ch12 (do NOT re-teach from scratch in ch13):**
- Basic `@cute.jit` / `@cute.kernel` / `.launch` syntax and K1 elementwise add line-by-line (now taught in ch01–ch02).
- Basic `make_layout`, `size`, `cosize`, `composition`, `coalesce` warm-ups and swizzle bit trace (now taught in ch05–ch06).
- Basic TMA, `mbarrier`, `PipelineTmaAsync`, and `tcgen05` / TMEM first-use introductions (now taught in ch07–ch08).

**STAYS in ch13 (sharpened):**
- Compact 1-page **Concept Synthesis Table** mapping ch01–ch12 CuTe Python constructs to their exact MLIR ops, PTX, and SM103 SASS.
- **The Compile Path (`Python → MLIR → PTX → SASS`):** 5 stages, `CUTE_DSL_KEEP=ir,ptx,sass`, exact Python-line-to-MLIR-to-SASS traceability.
- **Worked Example A (End-to-End Blackwell GEMM):** K2a/K4 warp-specialized 1-CTA & 2-CTA GEMM synthesis, SMEM/TMEM budgets, Roofline & `ncu` triage.
- **Worked Example B (FlashAttention-4 in CuTe DSL):** K6 online softmax + asymmetric `tcgen05` pipeline + `ncu` report.
- **PyTorch Integration:** `from_dlpack` vs `mark_layout_dynamic` recompilation rules, `--enable-tvm-ffi` zero-overhead dispatch, CUDA stream/device propagation, `torch.library.custom_op` + autograd bridge.

**NEW in ch13:**
- **Advanced CuTe DSL Patterns:** compile-time metaprogramming (`Constexpr`, `range_constexpr`, `@cute.struct` for `SharedStorage`), `SmemAllocator` vs `TmemAllocator` lifetime invariants, `assumed_align` MLIR verification, and debugging `DSLRuntimeError` / `CompilerDiagnosticError` diagnostics.
- **Zero-Overhead Launch Benchmark on B300:** measured `from_dlpack` vs `--enable-tvm-ffi` vs CUDA Graph launch latency on B300.

### ch14 Touch List (Tile-Level Python Ecosystem Comparison)
`ch14` **stays** the tile-level Python ecosystem comparison (`cuda.core`, `cuTile`, `Helion`, `TileLang`, `Triton`, `CuTe DSL`). Only 3 small touches:
1. **§Anchors (`CuTe DSL`):** replace any "introduced in ch13" phrasing with "used as the primary kernel language across ch01–ch13, synthesized in ch13".
2. **§Translate CUDA C++ into each tool:** ensure the CuTe DSL snippet uses `nvidia-cutlass-dsl 4.9.0` conventions (`cutlass.memory.SmemAllocator`, `from_dlpack(..., assumed_align=16)` where needed) matching ch01–ch13.
3. **Cross-references & Rule 28 check:** verify `\xref` pointers into ch01–ch13 still match and fix any duplicate Unicode+LaTeX math pairs.

---

## 5. Per-Listing Decision Table (Deliverable A — All 395 Listings in ch01–ch15 + ch16–ch17 Policy)

**Summary counts (ch01–ch15):**
- **KEEP-NON-KERNEL:** 239
- **PORT:** 56
- **TRIM/SYNTHESIZE:** 42
- **KEEP-CPP-PTX:** 32
- **KEEP-CUTE-PY:** 19
- **BOTH:** 7

**In-flight chapters (ch16 owned by T170, ch17 owned by T171 — `.tex` not yet on `master`):**
- **ch16 (Megakernels & Persistent Scheduling):** Port all persistent-scheduler, CLC (`ClcDynamicPersistentTileScheduler`), and megakernel skeleton listings to CuTe Python; keep short CUDA C++/PTX snippets ONLY for SM103 CLC PTX/SASS (`UGETNEXTWORKID.BROADCAST`), `setmaxnreg`, and GPU-scope `.release.gpu`/`.acquire.gpu` memory-ordering PTX.
- **ch17 (GPU Compiler Internals: MLIR / Triton / NVPTX):** Keep MLIR (TTIR/TTGIR/CuTe MLIR/LLVM IR), PTX, SASS, and Triton/cuTile IR-comparison listings as-is (compiler IR is the subject); ensure any CuTe DSL input-kernel listing uses the exact 4.9.0 API from the Construct Map.

### ch01 (16 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L100 | CUDA-C++ | yes | **PORT** | §SM, warp, SIMT: the units a GPU real — Port first GPU kernel / strided-access drill to CuTe Python |
| 2 | L274 | C++ | yes | **KEEP-CPP-PTX** | §The memory hierarchy: the fastest le — Short CUDA runtime device-query comparison next to PyTorch query |
| 3 | L299 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §The memory hierarchy: the fastest le — Shell/CLI command or terminal output |
| 4 | L430 | CUDA-C++ | yes | **PORT** | §Occupancy: how full is the SM? — Port occupancy/first kernel to CuTe Python (@cute.kernel, @cute.jit) |
| 5 | L470 | plain | yes | **KEEP-NON-KERNEL** | §Occupancy: how full is the SM? [PRAC] — Log output / profiler trace / pseudocode |
| 6 | L618 | Python | yes | **KEEP-NON-KERNEL** | §Arithmetic intensity and the Rooflin — Python CPU roofline / PyTorch host script |
| 7 | L655 | plain | yes | **KEEP-NON-KERNEL** | §Arithmetic intensity and the Rooflin [PRAC] — Log output / profiler trace / pseudocode |
| 8 | L706 | Python | yes | **KEEP-NON-KERNEL** | §Arithmetic intensity and the Rooflin [PRAC] — Python CPU roofline / PyTorch host script |
| 9 | L852 | bash | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 10 | L863 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 11 | L904 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 12 | L922 | Python | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Python CPU roofline / PyTorch host script |
| 13 | L945 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 14 | L961 | Python | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Python CPU roofline / PyTorch host script |
| 15 | L1039 | CUDA-C++ | yes | **PORT** | §Practice problems [PRAC] — Port first GPU kernel / strided-access drill to CuTe Python |
| 16 | L1101 | Python | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python CPU roofline / PyTorch host script |

### ch02 (20 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L36 | CUDA-C++ | no | **PORT** | §Starting point: how a thread finds i — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 2 | L155 | CUDA-C++ | no | **PORT** | §Memory transactions: 128 B, 32 B, an [PRAC] — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 3 | L162 | plain | yes | **KEEP-NON-KERNEL** | §Memory transactions: 128 B, 32 B, an [PRAC] — Log output / profiler trace / pseudocode |
| 4 | L311 | plain | yes | **KEEP-NON-KERNEL** | §Memory transactions: 128 B, 32 B, an [PRAC] — Log output / profiler trace / pseudocode |
| 5 | L408 | CUDA-C++ | yes | **KEEP-CPP-PTX** | §Memory transactions: 128 B, 32 B, an [PRAC] — CUDA runtime cudaMallocPitch API (no CuTe DSL wrapper; 1-sentence note) |
| 6 | L617 | CUDA-C++ | yes | **PORT** | §Vectorized I/O: \texttt{float4 — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 7 | L633 | C++ | yes | **PORT** | §Vectorized I/O: \texttt{float4 — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 8 | L648 | C++ | yes | **PORT** | §Vectorized I/O: \texttt{float4 — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 9 | L722 | CUDA-C++ | yes | **PORT** | §Warp shuffle: lanes read each other’ — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 10 | L828 | CUDA-C++ | yes | **PORT** | §Scan: parallel work with an order — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 11 | L894 | CUDA-C++ | yes | **PORT** | §Atomics: simple, but updates to one  — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 12 | L1040 | CUDA-C++ | no | **PORT** | §Atomics: simple, but updates to one  [PRAC] — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 13 | L1203 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 14 | L1219 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 15 | L1248 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 16 | L1290 | CUDA-C++ | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — B300 benchmark log output |
| 17 | L1323 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems — Shell/CLI command or terminal output |
| 18 | L1336 | CUDA-C++ | no | **PORT** | §Practice problems [PRAC] — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 19 | L1635 | C++ | no | **PORT** | §Practice problems [PRAC] — Port indexing, coalescing, vectorized I/O, warp shuffle, scan, atomic, drills to CuTe Python |
| 20 | L1669 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |

### ch03 (21 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L189 | CUDA-C++ | no | **BOTH** | §The compile pipeline: CUDA C++, NVVM — Show CuTe Python alongside short C++ snippet that generates the PTX shown right below |
| 2 | L327 | CUDA-C++ | no | **BOTH** | §PTX anatomy: state spaces, types, an — Show CuTe Python alongside short C++ snippet that generates the PTX shown right below |
| 3 | L336 | CUDA+PTX | no | **KEEP-CPP-PTX** | §PTX anatomy: state spaces, types, an — Hardware-level PTX / inline asm (arch.inline_ptx rewrites %reg -> $reg in 4.9.0; 1-sentence note) |
| 4 | L472 | Shell/CLI | no | **KEEP-NON-KERNEL** | §Reading SASS: what the compiler real — Shell/CLI command or terminal output |
| 5 | L533 | PTX/SASS | yes | **KEEP-CPP-PTX** | §Reading SASS: what the compiler real — Hardware-level PTX/SASS dump or instruction anatomy |
| 6 | L670 | CUDA+PTX | no | **KEEP-CPP-PTX** | §Inline PTX: doing what the compiler  — Hardware-level PTX / inline asm (arch.inline_ptx rewrites %reg -> $reg in 4.9.0; 1-sentence note) |
| 7 | L1176 | CUDA+PTX | no | **KEEP-CPP-PTX** | §mbarrier: a completion signal that c — Hardware-level PTX / inline asm (arch.inline_ptx rewrites %reg -> $reg in 4.9.0; 1-sentence note) |
| 8 | L1448 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 9 | L1464 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 10 | L1500 | PTX/SASS | yes | **KEEP-CPP-PTX** | §Labs \& Exercises — Hardware-level PTX/SASS dump or instruction anatomy |
| 11 | L1595 | Shell/CLI | no | **KEEP-NON-KERNEL** | §Practice problems — Shell/CLI command or terminal output |
| 12 | L1609 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Shell/CLI command or terminal output |
| 13 | L1796 | PTX/SASS | no | **KEEP-CPP-PTX** | §Practice problems [PRAC] — Hardware-level PTX/SASS dump or instruction anatomy |
| 14 | L1977 | CUDA+PTX | yes | **KEEP-CPP-PTX** | §Practice problems [PRAC] — Hardware-level PTX / inline asm (arch.inline_ptx rewrites %reg -> $reg in 4.9.0; 1-sentence note) |
| 15 | L1998 | plain | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 16 | L2082 | CUDA+PTX | yes | **KEEP-CPP-PTX** | §Practice problems [PRAC] — Hardware-level PTX / inline asm (arch.inline_ptx rewrites %reg -> $reg in 4.9.0; 1-sentence note) |
| 17 | L2165 | C++ | no | **KEEP-CPP-PTX** | §Practice problems [PRAC] — C++/PTX pipeline & mbarrier/cp.async low-level drill |
| 18 | L2288 | C++ | no | **KEEP-CPP-PTX** | §Practice problems [PRAC] — C++/PTX pipeline & mbarrier/cp.async low-level drill |
| 19 | L2335 | plain | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 20 | L2474 | C++ | no | **KEEP-CPP-PTX** | §Practice problems [PRAC] — C++/PTX pipeline & mbarrier/cp.async low-level drill |
| 21 | L2752 | CUDA+PTX | no | **KEEP-CPP-PTX** | §Practice problems [PRAC] — Hardware-level PTX / inline asm (arch.inline_ptx rewrites %reg -> $reg in 4.9.0; 1-sentence note) |

### ch04 (27 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L132 | CUDA-C++ | yes | **PORT** | §Steps 1 and 2: naive and coalescing, — Port GEMM ladder Steps 1-6 & drills to CuTe Python (keep existing C++ B300 logs, add new CuTe Python logs) |
| 2 | L171 | CUDA-C++ | yes | **PORT** | §Steps 1 and 2: naive and coalescing, — Port GEMM ladder Steps 1-6 & drills to CuTe Python (keep existing C++ B300 logs, add new CuTe Python logs) |
| 3 | L220 | CUDA-C++ | yes | **PORT** | §Step 3: Shared Memory Tiling, 32 Tim — Port GEMM ladder Steps 1-6 & drills to CuTe Python (keep existing C++ B300 logs, add new CuTe Python logs) |
| 4 | L293 | CUDA-C++ | yes | **PORT** | §Steps 4 and 5: Register Tiling, So E — Port GEMM ladder Steps 1-6 & drills to CuTe Python (keep existing C++ B300 logs, add new CuTe Python logs) |
| 5 | L351 | CUDA-C++ | yes | **PORT** | §Steps 4 and 5: Register Tiling, So E — Port GEMM ladder Steps 1-6 & drills to CuTe Python (keep existing C++ B300 logs, add new CuTe Python logs) |
| 6 | L415 | CUDA-C++ | no | **PORT** | §Steps 4 and 5: Register Tiling, So E [PRAC] — Port GEMM ladder Steps 1-6 & drills to CuTe Python (keep existing C++ B300 logs, add new CuTe Python logs) |
| 7 | L543 | plain | yes | **KEEP-NON-KERNEL** | §Steps 4 and 5: Register Tiling, So E — Log output / profiler trace / pseudocode |
| 8 | L568 | CUDA-C++ | yes | **PORT** | §Step 6: Vectorize loads to cut the i — Port GEMM ladder Steps 1-6 & drills to CuTe Python (keep existing C++ B300 logs, add new CuTe Python logs) |
| 9 | L704 | CUDA+PTX | yes | **PORT** | §Step 8: Double buffering and cp.asyn — Port Step 8 cp.async 2-stage double buffer to CuTe Python (CopyG2SOp + assumed_align=16) |
| 10 | L802 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Step 8: Double buffering and cp.asyn [PRAC] — Shell/CLI command or terminal output |
| 11 | L894 | plain | no | **PORT** | §Step 8: Double buffering and cp.asyn [PRAC] — Pseudocode/C++ snippet -> port to CuTe Python |
| 12 | L979 | plain | yes | **PORT** | §Step 8: Double buffering and cp.asyn [PRAC] — Pseudocode/C++ snippet -> port to CuTe Python |
| 13 | L992 | plain | yes | **KEEP-NON-KERNEL** | §Step 8: Double buffering and cp.asyn [PRAC] — Log output / profiler trace / pseudocode |
| 14 | L998 | plain | yes | **KEEP-NON-KERNEL** | §Step 8: Double buffering and cp.asyn [PRAC] — Log output / profiler trace / pseudocode |
| 15 | L1138 | CUDA+PTX | no | **KEEP-CPP-PTX** | §Step 9: Tensor Cores raise the compu — Step 9a mma.sync PTX instruction anatomy |
| 16 | L1176 | PTX/SASS | yes | **KEEP-CPP-PTX** | §Step 9: Tensor Cores raise the compu — Hardware-level PTX/SASS dump or instruction anatomy |
| 17 | L1188 | PTX/SASS | no | **KEEP-CPP-PTX** | §Step 9: Tensor Cores raise the compu — Hardware-level PTX/SASS dump or instruction anatomy |
| 18 | L1286 | C++ | yes | **BOTH** | §Comparing with cuBLAS: how to read t — Direct comparison: C++ vs CuTe Python vs Triton GEMM loop |
| 19 | L1300 | C++ | no | **BOTH** | §Comparing with cuBLAS: how to read t — Direct comparison: C++ vs CuTe Python vs Triton GEMM loop |
| 20 | L1315 | Triton | no | **KEEP-NON-KERNEL** | §Comparing with cuBLAS: how to read t — Direct comparison: Triton GEMM alongside CuTe Python |
| 21 | L1613 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 22 | L1620 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 23 | L1632 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 24 | L1655 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 25 | L1801 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems — Shell/CLI command or terminal output |
| 26 | L1985 | Python | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python CPU occupancy/padding helper |
| 27 | L2290 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python CPU occupancy/padding helper |

### ch05 (18 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L993 | CUDA-C++ | yes | **PORT** | §Tensor = Engine + Layout — Port layout/tensor/tiling examples & drills to CuTe Python |
| 2 | L1213 | CUDA-C++ | yes | **BOTH** | §Layout Algebra in Code: C++, CuTe DS — Direct comparison: CuTe C++ vs CuTe Python layout algebra |
| 3 | L1239 | CuTe-Python | yes | **KEEP-CUTE-PY** | §Layout Algebra in Code: C++, CuTe DS — Already CuTe Python (verify against 4.9.0 API & Construct Map) |
| 4 | L1257 | Python | yes | **KEEP-NON-KERNEL** | §Layout Algebra in Code: C++, CuTe DS — Python CPU oracle / drill helper |
| 5 | L1281 | CUDA-C++ | yes | **PORT** | §Layout Algebra in Code: C++, CuTe DS — Port layout/tensor/tiling examples & drills to CuTe Python |
| 6 | L1445 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 7 | L1454 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 8 | L1508 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 9 | L1514 | CUDA-C++ | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — B300 lab output log |
| 10 | L1544 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 11 | L1548 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 12 | L1598 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems — Shell/CLI command or terminal output |
| 13 | L1636 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 14 | L1678 | CUDA-C++ | no | **PORT** | §Practice problems [PRAC] — Port layout/tensor/tiling examples & drills to CuTe Python |
| 15 | L1708 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python CPU oracle / drill helper |
| 16 | L1737 | PTX/SASS | no | **KEEP-CPP-PTX** | §Practice problems [PRAC] — Hardware-level PTX/SASS dump or instruction anatomy |
| 17 | L1790 | plain | no | **PORT** | §Practice problems [PRAC] — Pseudocode/C++ snippet -> port to CuTe Python |
| 18 | L1928 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |

### ch06 (16 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L274 | CUDA-C++ | no | **PORT** | §The first fix: padding and its cost — Port SMEM padding, Swizzle<B,M,S>, bank-conflict-free transpose & drills to CuTe Python |
| 2 | L469 | CUDA+PTX | no | **KEEP-CPP-PTX** | §\texttt{ldmatrix — Inline PTX ldmatrix (SM75_U32x4_LDSM_N) hardware instruction anatomy |
| 3 | L632 | CUDA-C++ | yes | **PORT** | §CuTe \texttt{Swizzle<B,M,S> — Port SMEM padding, Swizzle<B,M,S>, bank-conflict-free transpose & drills to CuTe Python |
| 4 | L844 | C++ | no | **PORT** | §\texttt{Swizzle<3,3,3> — Port SMEM padding, Swizzle<B,M,S>, bank-conflict-free transpose & drills to CuTe Python |
| 5 | L1083 | C++ | no | **BOTH** | §Composing Swizzle with a Layout — Direct comparison: C++ Swizzle composition vs CuTe Python make_composed_layout |
| 6 | L1102 | CuTe-Python | no | **KEEP-CUTE-PY** | §Composing Swizzle with a Layout — Already CuTe Python (verify against 4.9.0 API & Construct Map) |
| 7 | L1122 | CUDA-C++ | no | **KEEP-NON-KERNEL** | §Composing Swizzle with a Layout — Pure Python bit-level swizzle reference |
| 8 | L1336 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 9 | L1350 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 10 | L1358 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 11 | L1431 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems — Shell/CLI command or terminal output |
| 12 | L1442 | plain | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 13 | L1529 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python swizzle verifier / drill |
| 14 | L1683 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python swizzle verifier / drill |
| 15 | L1893 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python swizzle verifier / drill |
| 16 | L1915 | CUDA-C++ | no | **PORT** | §Practice problems [PRAC] — Port SMEM padding, Swizzle<B,M,S>, bank-conflict-free transpose & drills to CuTe Python |

### ch07 (25 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L187 | CUDA-C++ | yes | **PORT** | §Starting point: Ampere cp.async doub — Port cp.async, TMA producer-consumer pipeline, persistent scheduler to CuTe Python |
| 2 | L214 | PTX/SASS | yes | **KEEP-CPP-PTX** | §Starting point: Ampere cp.async doub — Hardware-level PTX/SASS dump or instruction anatomy |
| 3 | L380 | C++ | yes | **KEEP-CPP-PTX** | §TMA: coordinates instead of addresse — Short CUDA Driver CUtensorMap anatomy (note CuTe Python make_tiled_tma_atom wraps this) |
| 4 | L402 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §TMA: coordinates instead of addresse — Shell/CLI command or terminal output |
| 5 | L408 | CUDA+PTX | yes | **PORT** | §TMA: coordinates instead of addresse — Port TMA 3D box load + mbarrier to CuTe Python (make_tiled_tma_atom + PipelineTmaAsync) |
| 6 | L435 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §TMA: coordinates instead of addresse — Shell/CLI command or terminal output |
| 7 | L441 | CUDA-C++ | yes | **PORT** | §TMA: coordinates instead of addresse — Port cp.async, TMA producer-consumer pipeline, persistent scheduler to CuTe Python |
| 8 | L706 | PTX/SASS | yes | **KEEP-CPP-PTX** | §mbarrier anatomy: arrivals, bytes, a — Hardware-level PTX/SASS dump or instruction anatomy |
| 9 | L728 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §mbarrier anatomy: arrivals, bytes, a — Shell/CLI command or terminal output |
| 10 | L801 | plain | yes | **PORT** | §S-stage circular buffer: full and em — Pseudocode/C++ snippet -> port to CuTe Python |
| 11 | L906 | CUDA-C++ | no | **PORT** | §S-stage circular buffer: full and em — Port cp.async, TMA producer-consumer pipeline, persistent scheduler to CuTe Python |
| 12 | L1432 | CUDA-C++ | no | **PORT** | §Persistent kernel and tile scheduler — Port cp.async, TMA producer-consumer pipeline, persistent scheduler to CuTe Python |
| 13 | L1785 | bash | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 14 | L1807 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 15 | L1834 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 16 | L1842 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 17 | L1990 | Shell/CLI | no | **KEEP-NON-KERNEL** | §Practice problems — Shell/CLI command or terminal output |
| 18 | L2108 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python simulator / practice helper |
| 19 | L2236 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python simulator / practice helper |
| 20 | L2396 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python simulator / practice helper |
| 21 | L2594 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python simulator / practice helper |
| 22 | L2640 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 23 | L2827 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python simulator / practice helper |
| 24 | L2866 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 25 | L2976 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python simulator / practice helper |

### ch08 (18 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L97 | PTX/SASS | yes | **KEEP-CPP-PTX** | §Anatomy of \texttt{tcgen05.mma — Hardware-level PTX/SASS dump or instruction anatomy |
| 2 | L119 | CUDA+PTX | no | **KEEP-CPP-PTX** | §Anatomy of \texttt{tcgen05.mma — Hardware-level tcgen05 PTX / C++ template trait anatomy |
| 3 | L212 | C++ | no | **PORT** | §Anatomy of \texttt{tcgen05.mma [PRAC] — Port MMA accumulator loop & first-tile predication drills to CuTe Python |
| 4 | L299 | C++ | no | **PORT** | §Anatomy of \texttt{tcgen05.mma [PRAC] — Port MMA accumulator loop & first-tile predication drills to CuTe Python |
| 5 | L406 | PTX/SASS | no | **PORT** | §TMEM: 128 lanes × 512 columns, and a [PRAC] — Kernel logic snippet -> port to CuTe Python (keep PTX instruction names in prose) |
| 6 | L502 | PTX/SASS | no | **PORT** | §TMEM: 128 lanes × 512 columns, and a [PRAC] — Kernel logic snippet -> port to CuTe Python (keep PTX instruction names in prose) |
| 7 | L591 | CUDA+PTX | yes | **PORT** | §Completion signal: \texttt{tcgen05.c — Port TMEM alloc + tcgen05.commit completion signal to CuTe Python (TmemAllocator + tcgen05) |
| 8 | L724 | PTX/SASS | yes | **KEEP-CPP-PTX** | §2-CTA MMA and cluster multicast: two — Hardware-level PTX/SASS dump or instruction anatomy |
| 9 | L1021 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §SM100 (B200) vs SM103 (B300): archit [PRAC] — Shell/CLI command or terminal output |
| 10 | L1182 | Python | yes | **KEEP-NON-KERNEL** | §FP8 · MXFP8 · NVFP4: quantize one nu — Python quantization oracle / B300 log |
| 11 | L1208 | Python | yes | **KEEP-NON-KERNEL** | §FP8 · MXFP8 · NVFP4: quantize one nu — Python quantization oracle / B300 log |
| 12 | L1239 | CUDA+PTX | yes | **KEEP-CPP-PTX** | §FP8 · MXFP8 · NVFP4: quantize one nu — Hardware-level tcgen05 PTX / C++ template trait anatomy |
| 13 | L1267 | CuTe-Python | yes | **KEEP-CUTE-PY** | §CuTe DSL (Python): Writing the Same  — Already CuTe Python (verify against 4.9.0 API & Construct Map) |
| 14 | L1352 | plain | yes | **PORT** | §CuTe DSL (Python): Writing the Same  — Pseudocode/C++ snippet -> port to CuTe Python |
| 15 | L1505 | PTX/SASS | yes | **KEEP-CPP-PTX** | §Labs \& Exercises — Hardware-level PTX/SASS dump or instruction anatomy |
| 16 | L1527 | PTX/SASS | yes | **KEEP-CPP-PTX** | §Labs \& Exercises — Hardware-level PTX/SASS dump or instruction anatomy |
| 17 | L1547 | Python | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Python quantization oracle / B300 log |
| 18 | L1561 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |

### ch09 (13 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L160 | Python | yes | **KEEP-NON-KERNEL** | §Online softmax: a softmax that eats  — Python NumPy reference / B300 log / practice helper |
| 2 | L183 | Triton | yes | **BOTH** | §Online softmax: a softmax that eats  — Add CuTe Python online-softmax kernel as primary; keep short Triton comparison if helpful |
| 3 | L241 | Python | yes | **KEEP-NON-KERNEL** | §FlashAttention-1: tiling and recompu — Python NumPy reference / B300 log / practice helper |
| 4 | L428 | PTX/SASS | yes | **KEEP-CUTE-PY** | §FlashAttention-4: Blackwell and asym — Already CuTe Python tcgen05 snippet |
| 5 | L549 | Python | yes | **KEEP-NON-KERNEL** | §Block-Sparse Attention: The Same Ker — Python NumPy reference / B300 log / practice helper |
| 6 | L711 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 7 | L746 | Python | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Python NumPy reference / B300 log / practice helper |
| 8 | L757 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 9 | L873 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems — Shell/CLI command or terminal output |
| 10 | L883 | plain | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 11 | L1033 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python NumPy reference / B300 log / practice helper |
| 12 | L1536 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 13 | L1626 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |

### ch10 (21 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L111 | Python | yes | **KEEP-NON-KERNEL** | §The core of fusion: remove the HBM r [PRAC] — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 2 | L374 | Triton | no | **PORT** | §The core of fusion: remove the HBM r [PRAC] — Port fused RoPE / fusion example to CuTe Python as primary |
| 3 | L635 | Triton | yes | **KEEP-NON-KERNEL** | §The Triton programming model: think  — Section explicitly teaches Triton & TorchInductor generated Triton code (add CuTe Python fusion comparison in §1) |
| 4 | L656 | Python | yes | **KEEP-NON-KERNEL** | §The Triton programming model: think  — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 5 | L671 | Python | yes | **KEEP-NON-KERNEL** | §The Triton programming model: think  — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 6 | L714 | Triton | no | **KEEP-NON-KERNEL** | §The Triton programming model: think  — Section explicitly teaches Triton & TorchInductor generated Triton code (add CuTe Python fusion comparison in §1) |
| 7 | L768 | Python | yes | **KEEP-NON-KERNEL** | §torch.compile: TorchDynamo → AOTAuto — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 8 | L798 | Triton | yes | **KEEP-NON-KERNEL** | §torch.compile: TorchDynamo → AOTAuto — Section explicitly teaches Triton & TorchInductor generated Triton code (add CuTe Python fusion comparison in §1) |
| 9 | L860 | Python | yes | **KEEP-NON-KERNEL** | §Custom ops and the autograd bridge:  — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 10 | L956 | Python | yes | **KEEP-NON-KERNEL** | §Custom ops and the autograd bridge:  — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 11 | L1145 | bash | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 12 | L1151 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 13 | L1193 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 14 | L1212 | Python | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 15 | L1239 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems — Shell/CLI command or terminal output |
| 16 | L1257 | Triton | no | **PORT** | §Practice problems [PRAC] — Port practice kernel to CuTe Python where not specifically testing Triton autotune |
| 17 | L1360 | Triton | no | **PORT** | §Practice problems [PRAC] — Port practice kernel to CuTe Python where not specifically testing Triton autotune |
| 18 | L1410 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 19 | L1549 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 20 | L1620 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — PyTorch eager / torch.compile / autograd bridge (update custom-op example to also wrap CuTe Python) |
| 21 | L1807 | Triton | yes | **PORT** | §Practice problems [PRAC] — Port practice kernel to CuTe Python where not specifically testing Triton autotune |

### ch11 (22 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L51 | Python | yes | **KEEP-NON-KERNEL** | §Make the timing trustworthy first — Python timing / determinism / practice helper |
| 2 | L70 | C++ | yes | **KEEP-CPP-PTX** | §Make the timing trustworthy first — Short cudaEvent_t C++ timing snippet alongside PyTorch torch.cuda.Event |
| 3 | L85 | Python | no | **KEEP-NON-KERNEL** | §Make the timing trustworthy first — Python timing / determinism / practice helper |
| 4 | L121 | plain | yes | **KEEP-NON-KERNEL** | §Make the timing trustworthy first [PRAC] — Log output / profiler trace / pseudocode |
| 5 | L244 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Which tool shows what: three levels — Shell/CLI command or terminal output |
| 6 | L571 | CUDA-C++ | yes | **PORT** | §compute-sanitizer: A Wrong Answer Is — Port sanitizer bug, determinism atomic vs tree, AoS vs SoA kernels & drills to CuTe Python |
| 7 | L592 | CUDA-C++ | yes | **KEEP-NON-KERNEL** | §compute-sanitizer: A Wrong Answer Is — compute-sanitizer CLI output log |
| 8 | L706 | plain | no | **KEEP-NON-KERNEL** | §Numerical Verification: Define What  [PRAC] — Log output / profiler trace / pseudocode |
| 9 | L758 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Determinism: Why the Same Input Give — Shell/CLI command or terminal output |
| 10 | L772 | Python | yes | **KEEP-NON-KERNEL** | §Determinism: Why the Same Input Give — Python timing / determinism / practice helper |
| 11 | L792 | CUDA-C++ | yes | **PORT** | §Determinism: Why the Same Input Give — Port sanitizer bug, determinism atomic vs tree, AoS vs SoA kernels & drills to CuTe Python |
| 12 | L931 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 13 | L950 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 14 | L979 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 15 | L1017 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Log output / profiler trace / pseudocode |
| 16 | L1033 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — Shell/CLI command or terminal output |
| 17 | L1151 | CUDA-C++ | no | **PORT** | §Practice problems [PRAC] — Port sanitizer bug, determinism atomic vs tree, AoS vs SoA kernels & drills to CuTe Python |
| 18 | L1227 | CUDA-C++ | yes | **PORT** | §Practice problems [PRAC] — Port sanitizer bug, determinism atomic vs tree, AoS vs SoA kernels & drills to CuTe Python |
| 19 | L1262 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python timing / determinism / practice helper |
| 20 | L1386 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Python timing / determinism / practice helper |
| 21 | L1430 | CUDA-C++ | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — compute-sanitizer CLI output log |
| 22 | L1513 | CUDA-C++ | no | **PORT** | §Practice problems [PRAC] — Port sanitizer bug, determinism atomic vs tree, AoS vs SoA kernels & drills to CuTe Python |

### ch12 (24 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L204 | plain | yes | **KEEP-NON-KERNEL** | §Collective communication and the cos — Log output / profiler trace / pseudocode |
| 2 | L234 | plain | no | **KEEP-NON-KERNEL** | §Collective communication and the cos [PRAC] — Log output / profiler trace / pseudocode |
| 3 | L406 | Python | yes | **KEEP-NON-KERNEL** | §NCCL and NVSHMEM: two programming mo — PyTorch distributed / estimator / CLI |
| 4 | L431 | CUDA-C++ | yes | **KEEP-CPP-PTX** | §NCCL and NVSHMEM: two programming mo — NCCL / NVSHMEM C++ API (not wrapped by CuTe DSL; 1-sentence note) |
| 5 | L451 | CUDA-C++ | yes | **KEEP-CPP-PTX** | §NCCL and NVSHMEM: two programming mo — NCCL / NVSHMEM C++ API (not wrapped by CuTe DSL; 1-sentence note) |
| 6 | L900 | Python | no | **KEEP-NON-KERNEL** | §Overlapping communication and comput — PyTorch distributed / estimator / CLI |
| 7 | L968 | Python | yes | **KEEP-NON-KERNEL** | §Inference systems: decode is memory- — PyTorch distributed / estimator / CLI |
| 8 | L1025 | C++ | yes | **KEEP-CPP-PTX** | §Inference systems: decode is memory- — Short CUDA Graph C++ capture snippet (note torch.cuda.CUDAGraph in Python) |
| 9 | L1241 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 10 | L1284 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 11 | L1298 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 12 | L1307 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 13 | L1316 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 14 | L1322 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 15 | L1331 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 16 | L1340 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 17 | L1346 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 18 | L1352 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 19 | L1359 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Drills and exercises — Shell/CLI command or terminal output |
| 20 | L1587 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — PyTorch distributed / estimator / CLI |
| 21 | L1917 | plain | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 22 | L2007 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — PyTorch distributed / estimator / CLI |
| 23 | L2030 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Log output / profiler trace / pseudocode |
| 24 | L2066 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — Shell/CLI command or terminal output |

### ch13 (60 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L95 | plain | yes | **TRIM/SYNTHESIZE** | §Why write kernels in Python: what Cu — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 2 | L105 | plain | yes | **TRIM/SYNTHESIZE** | §Why write kernels in Python: what Cu — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 3 | L171 | CuTe-Python | yes | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 4 | L207 | CUDA-C++ | no | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 5 | L229 | CUDA-C++ | no | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 6 | L250 | plain | yes | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 7 | L343 | plain | no | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 8 | L353 | PTX/SASS | no | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 9 | L388 | plain | yes | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 10 | L397 | plain | no | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 11 | L459 | CuTe-Python | yes | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 12 | L495 | Python | yes | **TRIM/SYNTHESIZE** | §\texttt{@cute.jit — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 13 | L539 | CuTe-Python | yes | **KEEP-CUTE-PY** | §The compile path: Python → MLIR → PT — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 14 | L560 | plain | yes | **KEEP-CUTE-PY** | §The compile path: Python → MLIR → PT — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 15 | L616 | CuTe-Python | yes | **TRIM/SYNTHESIZE** | §Layout and Tensor in Python — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 16 | L770 | CuTe-Python | yes | **TRIM/SYNTHESIZE** | §Layout and Tensor in Python — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 17 | L918 | CuTe-Python | yes | **TRIM/SYNTHESIZE** | §Layout and Tensor in Python — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 18 | L947 | plain | no | **TRIM/SYNTHESIZE** | §Layout and Tensor in Python — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 19 | L956 | PTX/SASS | no | **TRIM/SYNTHESIZE** | §Layout and Tensor in Python — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 20 | L1009 | CuTe-Python | no | **TRIM/SYNTHESIZE** | §Layout and Tensor in Python — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 21 | L1020 | plain | no | **TRIM/SYNTHESIZE** | §Layout and Tensor in Python — Basics moved to ch01-ch06; condense to synthesis table / deep-dive MLIR lowering |
| 22 | L1268 | PTX/SASS | yes | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 23 | L1306 | plain | no | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 24 | L1320 | PTX/SASS | no | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 25 | L1362 | Python | yes | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 26 | L1383 | plain | yes | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 27 | L1394 | PTX/SASS | yes | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 28 | L1414 | Python | yes | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 29 | L1481 | Python | yes | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 30 | L1505 | plain | yes | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 31 | L1519 | PTX/SASS | no | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 32 | L1549 | plain | no | **TRIM/SYNTHESIZE** | §TMA, mbarrier, pipeline, and warp sp [PRAC] — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 33 | L1600 | plain | yes | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 34 | L1626 | plain | yes | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 35 | L1640 | PTX/SASS | yes | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 36 | L1682 | CuTe-Python | yes | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 37 | L1710 | plain | no | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 38 | L1724 | PTX/SASS | yes | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 39 | L1749 | PTX/SASS | yes | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 40 | L1817 | PTX/SASS | yes | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 41 | L1828 | PTX/SASS | no | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 42 | L1865 | PTX/SASS | no | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 43 | L1878 | PTX/SASS | yes | **TRIM/SYNTHESIZE** | §Hopper WGMMA and Blackwell tcgen05 w — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 44 | L2025 | Python | yes | **KEEP-CUTE-PY** | §Pass PyTorch tensors to the kernel — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 45 | L2035 | C++ | yes | **KEEP-CUTE-PY** | §Pass PyTorch tensors to the kernel — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 46 | L2110 | plain | yes | **KEEP-CUTE-PY** | §Pass PyTorch tensors to the kernel — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 47 | L2133 | Python | yes | **KEEP-CUTE-PY** | §Pass PyTorch tensors to the kernel — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 48 | L2146 | Python | no | **KEEP-CUTE-PY** | §Pass PyTorch tensors to the kernel — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 49 | L2200 | Python | yes | **KEEP-CUTE-PY** | §Worked example A: a Blackwell GEMM f — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 50 | L2210 | C++ | yes | **KEEP-CUTE-PY** | §Worked example A: a Blackwell GEMM f — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 51 | L2333 | plain | yes | **KEEP-CUTE-PY** | §Worked example A: a Blackwell GEMM f — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 52 | L2344 | plain | no | **KEEP-CUTE-PY** | §Worked example A: a Blackwell GEMM f — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 53 | L2384 | CuTe-Python | yes | **KEEP-CUTE-PY** | §Worked example B: attention and onli — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 54 | L2396 | plain | yes | **KEEP-CUTE-PY** | §Worked example B: attention and onli — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 55 | L2417 | plain | yes | **KEEP-CUTE-PY** | §Worked example B: attention and onli — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 56 | L2432 | PTX/SASS | no | **KEEP-CUTE-PY** | §Worked example B: attention and onli — Core ch13 synthesis/deep-dive (MLIR, TVM-FFI, DLPack, full B300 GEMM/FA) |
| 57 | L2674 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — CLI/lab runner command |
| 58 | L2684 | CuTe-Python | yes | **TRIM/SYNTHESIZE** | §Labs \& Exercises — Avoid repeating ch07-ch08 basics; focus on advanced CuTe DSL patterns & MLIR/TVM-FFI |
| 59 | L2752 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems — CLI/lab runner command |
| 60 | L2764 | Shell/CLI | yes | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — CLI/lab runner command |

### ch14 (87 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L115 | cuTile | no | **KEEP-NON-KERNEL** | §The map: which layer decides what — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 2 | L180 | C++ | yes | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 3 | L206 | C++ | no | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 4 | L254 | Python | no | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 5 | L260 | CUDA-C++ | no | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 6 | L314 | plain | yes | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 7 | L321 | plain | no | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 8 | L351 | C++ | no | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 9 | L395 | C++ | no | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 10 | L414 | CUDA-C++ | yes | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 11 | L432 | PTX/SASS | yes | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 12 | L450 | plain | yes | **KEEP-NON-KERNEL** | §cuda.core: compile and launch from P — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 13 | L468 | plain | yes | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 14 | L524 | plain | yes | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 15 | L539 | cuTile | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 16 | L556 | CUDA-C++ | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 17 | L613 | cuTile | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 18 | L620 | cuTile | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 19 | L638 | cuTile | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 20 | L645 | cuTile | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 21 | L667 | cuTile | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 22 | L675 | Python | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 23 | L700 | Python | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 24 | L735 | plain | yes | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 25 | L749 | cuTile | yes | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 26 | L763 | Python | no | **KEEP-NON-KERNEL** | §NVIDIA cuTile: write tiles, let the  — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 27 | L896 | Helion | no | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 28 | L923 | Triton | no | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 29 | L944 | CUDA-C++ | no | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 30 | L980 | Triton | no | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 31 | L992 | Helion | no | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 32 | L1036 | Helion | yes | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 33 | L1053 | Python | yes | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 34 | L1065 | Helion | yes | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 35 | L1104 | TileLang | yes | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 36 | L1146 | CUDA-C++ | yes | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 37 | L1152 | CUDA-C++ | no | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 38 | L1164 | PTX/SASS | no | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 39 | L1183 | TileLang | yes | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 40 | L1225 | CUDA-C++ | no | **KEEP-NON-KERNEL** | §Helion and TileLang — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 41 | L1268 | Triton | yes | **KEEP-NON-KERNEL** | §Anchors: Triton, CuTe DSL and the ot — Touch: cross-reference CuTe Python in ch01-ch13 |
| 42 | L1369 | Triton | yes | **KEEP-NON-KERNEL** | §The flagship pair: the Chapter 10 ke — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 43 | L1386 | cuTile | no | **KEEP-NON-KERNEL** | §The flagship pair: the Chapter 10 ke — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 44 | L1645 | Triton | no | **KEEP-NON-KERNEL** | §The flagship pair: the Chapter 10 ke — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 45 | L1655 | cuTile | no | **KEEP-NON-KERNEL** | §The flagship pair: the Chapter 10 ke — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 46 | L1738 | Triton | yes | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 47 | L1745 | PTX/SASS | yes | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 48 | L1775 | plain | yes | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 49 | L1784 | PTX/SASS | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 50 | L1825 | plain | yes | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 51 | L1834 | PTX/SASS | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 52 | L1868 | plain | yes | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 53 | L1877 | PTX/SASS | yes | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 54 | L1910 | cuTile | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 55 | L1919 | cuTile | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 56 | L1960 | Triton | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 57 | L1969 | PTX/SASS | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 58 | L2019 | plain | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 59 | L2026 | PTX/SASS | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 60 | L2118 | plain | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 61 | L2125 | PTX/SASS | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 62 | L2188 | plain | yes | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 63 | L2201 | PTX/SASS | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 64 | L2272 | plain | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 65 | L2279 | plain | no | **KEEP-NON-KERNEL** | §The Ten Concepts in the Real Dumps — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 66 | L2507 | plain | yes | **KEEP-NON-KERNEL** | §Roofline and Nsight Compute: where e — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 67 | L2517 | plain | yes | **KEEP-NON-KERNEL** | §Roofline and Nsight Compute: where e — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 68 | L2526 | plain | yes | **KEEP-NON-KERNEL** | §Roofline and Nsight Compute: where e — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 69 | L2566 | Python | yes | **KEEP-NON-KERNEL** | §Roofline and Nsight Compute: where e — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 70 | L2578 | Python | yes | **KEEP-NON-KERNEL** | §Roofline and Nsight Compute: where e — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 71 | L2586 | Python | yes | **KEEP-NON-KERNEL** | §Roofline and Nsight Compute: where e — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 72 | L2686 | C++ | yes | **KEEP-NON-KERNEL** | §Which tool to choose — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 73 | L2755 | CUDA-C++ | no | **KEEP-NON-KERNEL** | §Translate CUDA C++ into each tool — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 74 | L2826 | Python | no | **KEEP-NON-KERNEL** | §Translate CUDA C++ into each tool — Ecosystem comparison: update CuTe DSL snippet to match ch01-ch13 conventions |
| 75 | L2857 | Triton | no | **KEEP-NON-KERNEL** | §Translate CUDA C++ into each tool — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 76 | L2874 | cuTile | no | **KEEP-NON-KERNEL** | §Translate CUDA C++ into each tool — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 77 | L2890 | Helion | no | **KEEP-NON-KERNEL** | §Translate CUDA C++ into each tool — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 78 | L2905 | TileLang | no | **KEEP-NON-KERNEL** | §Translate CUDA C++ into each tool — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 79 | L3431 | plain | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 80 | L3467 | cuTile | yes | **KEEP-NON-KERNEL** | §Labs \& Exercises — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 81 | L3508 | Python | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 82 | L3518 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 83 | L3571 | Triton | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 84 | L3599 | PTX/SASS | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 85 | L3822 | C++ | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 86 | L3842 | C++ | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |
| 87 | L3865 | plain | no | **KEEP-NON-KERNEL** | §Practice problems [PRAC] — ch14 stays tile-level Python ecosystem comparison (cuTile/Triton/Helion/TileLang/cuda.core) |

### ch15 (7 listings)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | L131 | Triton | yes | **PORT** | §MoE Routing Mathematics: Classic Top — Port MoE router, token-align, and fused SwiGLU+NVFP4 quant kernels to CuTe Python (keep existing Triton B300 logs, add CuTe Python B300 logs) |
| 2 | L270 | Triton | yes | **PORT** | §Token Permutation, Tile Alignment, a — Port MoE router, token-align, and fused SwiGLU+NVFP4 quant kernels to CuTe Python (keep existing Triton B300 logs, add CuTe Python B300 logs) |
| 3 | L380 | Python | yes | **KEEP-NON-KERNEL** | §Dual-Level NVFP4 Quantization and Sc — Python host / scale-packing / dual-stream wrapper (ensure CuTe DSL SM103 grouped GEMM call is shown) |
| 4 | L497 | Python | yes | **KEEP-NON-KERNEL** | §SM103 FP4 Ultra Mechanics: K = 96, T — Python host / scale-packing / dual-stream wrapper (ensure CuTe DSL SM103 grouped GEMM call is shown) |
| 5 | L567 | Python | yes | **KEEP-NON-KERNEL** | §Grouped GEMM Architectures: Ragged C — Python host / scale-packing / dual-stream wrapper (ensure CuTe DSL SM103 grouped GEMM call is shown) |
| 6 | L603 | Triton | yes | **PORT** | §Fused End-to-End MoE Pipeline: FC1 + — Port MoE router, token-align, and fused SwiGLU+NVFP4 quant kernels to CuTe Python (keep existing Triton B300 logs, add CuTe Python B300 logs) |
| 7 | L665 | Python | yes | **KEEP-NON-KERNEL** | §Fused End-to-End MoE Pipeline: FC1 + — Python host / scale-packing / dual-stream wrapper (ensure CuTe DSL SM103 grouped GEMM call is shown) |

### ch16 (4 existing listings + 1 new CuTe Python CLC listing)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | 83 | C++ | yes (`exp1_schedulers.log`) | **KEEP-CPP-PTX** (+ add CuTe Python `ClcDynamicPersistentTileScheduler` listing in §2.3) | §2.2 SM103 CLC inline PTX (`clusterlaunchcontrol.try_cancel` / `query_cancel` + `fence.proxy.async.shared::cta`). Keep C++/PTX for UB-rule & raw PTX teaching (1-sentence note why); introduce Construct 20 (`arch.clock64()`, `arch.smid()`, `ClcDynamicPersistentTileScheduler`) in CuTe Python in §2.3 and run on B300. |
| 2 | 292 | C++ | yes (`exp2_cross_cta_sync.log`) | **KEEP-CPP-PTX** | §4.3 SM103 GPU-scope release-acquire inline PTX (`red.release.gpu`, `ld.global.acquire.gpu`, `nanosleep.u32`). Keep C++/PTX for hardware memory-ordering teaching (1-sentence note why). |
| 3 | 526 | bash | — | **KEEP-NON-KERNEL** | §9 CPU unit-test & oracle commands. |
| 4 | 531 | bash | — | **KEEP-NON-KERNEL** | §9 B300 reproduction runner commands. |

### ch17 (1 existing listing)

| # | Line | Lang | Log? | Decision | Section & Notes |
|---|---|---|---|---|---|
| 1 | 62 | Python | yes (`exp1_three_stacks.log`) | **KEEP-NON-KERNEL** | §1.2 IR dump & override hooks (Triton, `CUTE_DSL_KEEP`, cuTile). Verify 4.9.0 conventions and cross-references to ch01–ch13. |
