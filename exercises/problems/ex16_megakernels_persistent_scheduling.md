# ex16 · Chapter 16 · Persistent scheduling, Stream-K and megakernels

Divide the output tile count by 148. Keep the remainder and count how many inner iterations it leaves for the last wave.

> [Chapter 16 · Wave scheduling](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-1)

[Chapter 16](../../chapters/ch16.md) · [Lab](../../labs/ch16/) · [Core solutions](../solutions/ex16_megakernels_persistent_scheduling.py) · [Practice solutions](../solutions/practice_ch16.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_practice_ch16.py`.

Use 148 SMs, 65,536 registers per SM, 227 KiB of shared memory per CTA and 126 MiB of L2. Assume effective rates of 6,400 GB/s for HBM and 1,800 TFLOP/s for BF16, both 80% of nominal. Capacities use `KiB`, `MiB`, and `GiB` (powers of 1024). Rates use `GB/s`, `TB/s`, `TFLOP/s`, and `GHz` (powers of 10).

---

## Problem 1 (easy): Wave quantization vs two-phase Stream-K and busy-SM skew on 148 B300 SMs

A BF16 GEMM produces $T$ output tiles of `128 x 256`, each requiring $K_{\text{iters}}$ inner $K$-iterations on B300 (`148` SMs). Whole-tile schedulers (Non-Persistent, Static Persistent, Atomic Queue, and pure CLC) assign whole output tiles to SMs, taking $W = \lceil T / 148 \rceil$ waves on an idle GPU. Two-phase Stream-K runs $\lfloor T / 148 \rfloor \times 148$ whole data-parallel tiles first and splits the remaining $(T \bmod 148) \times K_{\text{iters}}$ iterations evenly across all `148` SMs.

(a) Evaluate whole-tile wave efficiency (%) and two-phase Stream-K SM utilization (%) plus ideal speedup ceiling at $T = 160, K_{\text{iters}} = 128$ (`M = 2560, N = 2048, K = 8192`).
(b) Suppose `28` of the `148` SMs are occupied by a high-priority stream for the first $2.0 \times t_{\text{tile}}$ of a $T = 592 = 4 \times 148$ tile GEMM ($K_{\text{iters}} = 128$). Compute completion time (in multiples of $t_{\text{tile}}$) under Static Persistent (`grid = 148`), pure whole-tile CLC, and composed CLC + Stream-K.

- Hint: Under Static Persistent (`grid = 148`), each of the `28` delayed CTAs still owns `4` statically assigned tiles after waiting $2.0 \times t_{\text{tile}}$.
- Implementation: implement functions `schedule_wave_vs_streamk(num_tiles, k_iters_per_tile, num_sms=148)` and `busy_sm_skew_completion(num_tiles, k_iters_per_tile=128, num_sms=148, busy_sms=28, busy_tiles=2.0)`.
- Self-check format: dictionaries of `waves`, `whole_tile_sm_util_pct`, `stream_k_sm_util_pct`, `ideal_stream_k_speedup`, and `static_tiles`, `clc_tiles`, `clc_stream_k_tiles`.

## Problem 2 (easy): Decoding a 128-bit SM103 Cluster Launch Control (`b128`) response and PTX UB rules

On SM103, `clusterlaunchcontrol.try_cancel.async...multicast::cluster::all.b128` (`UGETNEXTWORKID.BROADCAST`) writes 16 bytes (`{R4, R5, R6, R7}`) into shared memory across every peer CTA of the cluster:
- `is_canceled = bool(R6 & 0x1)`
- When `is_canceled` is `True`, `first_ctaid = (R4, R5 & 0xffff, (R5 >> 16) & 0xffff)`, and peer CTA `(cx, cy, cz)` in cluster shape `(DimX, DimY, DimZ)` executes `(first_x + cx, first_y + cy, first_z + cz)`.
- Per PTX ISA 9.5, calling `get_first_ctaid` when `is_canceled == False` is **UB Rule 1**, and issuing a new `try_cancel` after observing `is_canceled == False` is **UB Rule 2** (whereas already in-flight pipelined requests remain legal).

(a) Decode `{0x0000001c, 0x0003000a, 0x00000001, 0x00000000}` for a `2 x 2 x 1` cluster.
(b) Validate a sequence of pipelined `(issue_step, observe_step, is_canceled, queried_ctaid)` events against UB Rules 1 and 2.

- Hint: Track the earliest step $t_{\text{decline}}$ at which any CTA thread observes `is_canceled == False`; any `try_cancel` issued at $t > t_{\text{decline}}$ violates UB Rule 2.
- Implementation: implement functions `decode_clc_response_b128(words_u32, cluster_dims=(1, 1, 1))` and `audit_clc_pipeline_trace(events)`.
- Self-check format: dictionaries with `is_canceled`, `first_ctaid`, `cluster_ctaids`, and `ub1_violations`, `ub2_violations`.

## Problem 3 (medium): Proving the 32-bit `0x80000000u` sense-reversing full-grid L2 barrier

FlashInfer's reset-free full-grid barrier (`kFinishSumTag = 0x80000000u`) uses a single `uint32_t` word in L2 initialized once to `0`:
- CTA `0` atomically adds $\Delta_0 = 2^{31} - (N_{\text{SM}} - 1)$ with `.release.gpu`.
- CTAs `1 .. N_SM - 1` each atomically add $\Delta_i = 1$ with `.release.gpu`.
- Every CTA spins with `ld.global.acquire.gpu.u32` until `((cur ^ old) & 0x80000000u) != 0`.

(a) Prove and trace that across any permutation of the $N_{\text{SM}} = 148$ CTAs and across arbitrary epochs $e = 0, 1, 2, \dots$, bit 31 never flips before the 148th arrival and the 148th arrival leaves the low 31 bits equal to `0` (`0x80000000` after odd epochs, `0x00000000` after even epochs).
(b) Verify both CTA-0-first and CTA-0-last arrival orders on $N_{\text{SM}} = 4$ and $N_{\text{SM}} = 148$.

- Hint: Sum all $N_{\text{SM}}$ increments modulo $2^{32}$: $(2^{31} - N_{\text{SM}} + 1) + (N_{\text{SM}} - 1) = 2^{31}$.
- Implementation: implement function `simulate_sense_barrier(num_sms=148, num_epochs=4, arrival_orders=None)`.
- Self-check format: a list of per-epoch dictionaries with `start`, `before_last`, `end`, and `premature_flip`.

## Problem 4 (medium): Single-layer GQA Transformer L2 residency and hot-arena budget on B300

A GQA Transformer decoder layer with hidden size $D$, query heads $H_q$, KV heads $H_{kv}$, head dimension $d_h$, and SwiGLU intermediate size $I$ has linear projections `W_qkv` (`[H_q d_h + 2 H_kv d_h, D]`), `W_o` (`[D, H_q d_h]`), and `W_gate, W_up, W_down` (`3 D I`), plus two RMSNorm vectors (`2 D` in BF16).

(a) Compute exact linear parameter counts, weight MiB, fraction of B300's `126 MiB` L2, and cold HBM floor ($\mu\text{s}$ at `6,400 GB/s`) for Llama-3.2-1B ($D=2048, H_q=32, H_{kv}=8, d_h=64, I=8192$, BF16) and Llama-3.1-8B ($D=4096, H_q=32, H_{kv}=8, d_h=128, I=14336$, BF16 vs NVFP4).
(b) Compute the live BF16 activation arena (`x_res [B, D]`, `qkv [B, Q+2KV]`, `attn_out [B, D]`, `mlp_inter [B, I]`) plus a `48.0 KiB` barrier table at $B = 1$ and $B = 16$, and determine how many times 8B BF16 weights (`416.00 MiB`) sweep over B300's `126 MiB` L2 per layer under naive LRU.

- Hint: `218,103,808 * 2 B = 436,207,616 B = 416.00 MiB = 3.302x` of `126 MiB`.
- Implementation: implement function `transformer_layer_l2_budget(D, H_q, H_kv, d_h, I, B=1, fmt="bf16", barrier_kib=48.0)`.
- Self-check format: a dictionary with `linear_params`, `weight_mib`, `fits_in_l2`, `cold_floor_us`, `live_act_kib`, `hot_arena_kib`, and `l2_sweeps`.

## Problem 5 (hard): Paged `227 KiB` shared-memory allocator and asymmetric `setmaxnreg` register ledger

A persistent B300 bytecode megakernel launches `1` CTA/SM (`grid = 148`) with `20` warps (`640` threads = `4` system warps + `16` consumer warps) and opts into B300's maximum `227 KiB` (`232,448 B`) dynamic shared memory.

(a) Verify that `13` pages of `16 KiB` (`212,992 B`) plus `19.0 KiB` (`19,456 B`) static state equals `232,448 B` (`0 B` slack), whereas `19.5 KiB` (`19,968 B`) overflows by `512 B`.
(b) Given `65,536` 32-bit registers/SM, 8-register warp allocation granularity, and `[24, 256]` per-thread bounds on SM103, verify `(R_sys, R_cons) = (64, 104)` (`61,440` regs/CTA vs `66,560` uniform) and enumerate all valid `(R_sys, R_cons)` pairs satisfying $R_{\text{sys}} \ge 48$ and $R_{\text{cons}} \ge 104$.

- Hint: Both $R_{\text{sys}}$ and $R_{\text{cons}}$ must be multiples of `8`, and $128 R_{\text{sys}} + 512 R_{\text{cons}} \le 65,536$.
- Implementation: implement functions `paged_smem_ledger(num_pages=13, page_bytes=16384, static_bytes=19456)` and `enumerate_setmaxnreg_pairs(sys_warps=4, cons_warps=16, min_sys=48, min_cons=104)`.
- Self-check format: a dictionary for SMEM and a sorted list of `(r_sys, r_cons, total_regs)` tuples.

## Problem 6 (hard): Megakernel vs CUDA Graph batch crossover and homogeneous vs worker/scheduler SM split

For (a), use the BF16 8B layer from Problem 4 and ignore KV traffic. Use nine graph nodes at 1.4 µs each and eight synchronization points at 0.15 µs each. Apply a bandwidth efficiency of 0.85 to the assumed rates above, with compute efficiencies of 0.95 for the graph and 0.85 for the megakernel. For (b), assume 40 µs of useful work across all 148 SMs.

(a) Model single-layer latency as $T_{\text{graph}}(B) = N_{\text{nodes}} t_{\text{node}} + \max\!\left(\frac{W + \text{KV}(B)}{\eta_{\text{bw}} \cdot \text{BW}}, \frac{2 B P}{\eta_{\text{tc,graph}} \cdot F_{\text{peak}}}\right)$ vs $T_{\text{mega}}(B) = N_{\text{sync}} t_{\text{sync}} + \max\!\left(\frac{W + \text{KV}(B)}{\eta_{\text{bw}} \cdot \text{BW}}, \frac{2 B P}{\eta_{\text{tc,mega}} \cdot F_{\text{peak}}}\right)$, and solve for the exact batch size $B^*$ where CUDA Graphs overtake the Megakernel when $\eta_{\text{tc,graph}} > \eta_{\text{tc,mega}}$.
(b) Compare a `148`-SM homogeneous ahead-of-time padded MoE megakernel (padding waste fraction $\alpha$) against a Mirage-style `132`-worker / `16`-scheduler SM split (`1.2 us` runtime dispatch overhead, zero tile padding), finding the exact padding waste threshold $\alpha^*$ where dedicating `16` SMs to runtime scheduling wins.

- Hint: Equate the compute-bound branches to find $B^*$ when large-$B$ execution leaves the HBM roof.
- Implementation: implement functions `megakernel_cudagraph_crossover(...)` and `interpreter_vs_scheduler_sm_tradeoff(...)`.
- Self-check format: dictionaries containing `crossover_batch_B` and `waste_threshold_pct`.

## Practice problems

Each link opens a Chapter 16 problem and its worked solution. The [practice module](../solutions/practice_ch16.py) numbers its functions in the same order.

1. [How much can splitting save?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-1)
2. [Which format leaves room for activations?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-2)
3. [Which tile goes to rank 2?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-3)
4. [When must the scheduler stop?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-4)
5. [What if CTA 0 arrives last?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-5)
6. [The counter changed. Is the payload ready?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-6)
7. [Assigning all thirteen pages](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-7)
8. [Which splits fit the SM?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-8)
9. [Can the producer start?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-9)
10. [When would a Tensor Core megakernel lose its lead?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-10)
11. [Pipelining the two projections](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-11)
12. [How much padding pays for a scheduler?](https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:practice-12)
