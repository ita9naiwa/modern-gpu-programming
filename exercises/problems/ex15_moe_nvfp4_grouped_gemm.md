# ex15 · Chapter 15 · Routing and grouped GEMM for mixture-of-experts models

Count the weights in one expert’s three matrices. Keep separate totals for the experts that must fit in memory and those a token actually visits.

> [Chapter 15 · Routed weights](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p01)

[Chapter 15](../../chapters/ch15.md) · [Core solutions](../solutions/ex15_moe_nvfp4_grouped_gemm.py) · [Practice solutions](../solutions/practice_ch15.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_practice_ch15.py`.

This is a CPU exercise covering the exact routing, alignment, quantization, scale-factor layout, circular SMEM descriptor, and roofline rules of Chapter 15 on NVIDIA B300 (`sm_103a`, `148 SMs`, `268.6 GiB` HBM3e, `8 TB/s` vendor / `6,720.7 GB/s` measured HBM bandwidth, `2,250 TFLOP/s` vendor BF16, `13,500 TFLOP/s` vendor dense NVFP4). Capacities use `KiB`, `MiB`, and `GiB` (powers of 1024). Rates use `GB/s`, `TB/s`, `TFLOP/s`, and `GHz` (powers of 10).

---

## Problem 1 (easy): MoE weight capacity on a single B300 GPU

An $L$-layer SwiGLU MoE stack has $E$ routed experts per layer, hidden size $H$, and per-expert intermediate width $I$. Each expert holds three matrices (`gate`, `up`, and `down`) totaling $3 H I$ parameters (`[2I, H]` for fused FC1 and `[H, I]` for FC2).

(a) Compute the parameter count per expert, per layer, and across all $L = 48$ layers for $E = 128, H = 4096, I = 1536$.
(b) Compute the total weight footprint in `GiB` in BF16 (`2.0 B/param`) and in NVFP4 (`0.5 B` `E2M1` data + `1 B` `UE4M3` micro-scale per 16 elements = `0.5625 B/param`), the compression ratio, and how many `GiB` remain free for KV cache on one B300 (`268.6 GiB` HBM3e).

- Hint: Divide total bytes by $1024^3$ to convert `B` to `GiB`.
- Implementation: implement function `moe_weight_footprint(E, H, I, L=1, fmt="nvfp4", include_global_fp32_scales=False)`.
- Self-check format: a dictionary with `params_per_expert`, `total_params`, `gib`, and `free_hbm_gib`.

## Problem 2 (easy): Active-expert coupon collector and B300 decode vs prefill roofline

Under uniform independent Top-$K$ routing over $E$ experts, a batch of $T$ tokens touches an expected number of unique experts
$$E_{\text{active}}(T, K, E) = E \left(1 - \left(1 - \frac{K}{E}\right)^T\right).$$
Each routed token-expert assignment executes $4 H I$ FLOPs in FC1 and $2 H I$ FLOPs in FC2 ($6 H I$ FLOPs total).

(a) Evaluate $E_{\text{active}}(16, 8, 128)$.
(b) At decode ($T = 16, K = 8, E = 128, H = 4096, I = 1536$) with `80` skewed active experts, compute the weight traffic (`MiB`), ideal latency floor ($\mu\text{s}$ at B300's measured `6,720.7 GB/s`), and weight-only arithmetic intensity (`FLOP/B`) in BF16 vs NVFP4.
(c) At prefill ($T = 8192, K = 8$, all `128` experts active, $\bar{m}_e = 512$), compute full-GEMM arithmetic intensity (`FLOP/B`) including compulsory `2 B` BF16 epilogue writes for BF16 and for NVFP4 (`FC1`, `FC2`, and combined).

- Hint: Include input reads, active-expert weight reads, and `2 B/element` BF16 output writes (`[T K, 2I]` for FC1 and `[T K, H]` for FC2).
- Implementation: implement functions `active_experts_expected(T, K, E)` and `moe_roofline_stats(T, K, E, H, I, active_experts=None, fmt="nvfp4", bw_gbs=6720.7)`.
- Self-check format: a float for `active_experts_expected` and a dictionary of `MiB`, `us`, and `FLOP/B` metrics.

## Problem 3 (medium): DeepSeek-V3 grouped sigmoid + dynamic bias router and FP32 underflow guard

Auxiliary-loss-free routing computes unbiased affinities $s_{e} = \sigma(\ell_{e}) = 1 / (1 + e^{-\ell_e})$ in IEEE-754 FP32, adds dynamic load-balance biases $\tilde{s}_e = s_e + b_e$ **only** for selection, scores each of the `n_group` expert groups by the sum of its top-2 $\tilde{s}_e$ values, keeps the top `topk_group` groups, selects the global `topk` experts by $\tilde{s}_e$, and renormalizes the **unbiased** affinities:
$$w_k = \gamma_{\text{routed}} \frac{s_{e_k}}{\sum_{j=1}^{K} s_{e_j} + \varepsilon}, \qquad \varepsilon = 10^{-20}.$$

(a) Trace $E = 8, \text{n\_group} = 2, \text{topk\_group} = 1, K = 2, \gamma_{\text{routed}} = 2.5$ on $\ell = [-1.5, 0.0, 1.0, -0.5, -105.0, -108.0, -2.0, -3.0]$ and $b = [0.05, -0.10, -0.20, 0.15, 0.90, 0.85, 0.00, 0.00]$.
(b) Verify that $\sigma(-105.0) = 0.0$ in FP32, causing `0.0 / 0.0 = NaN` when $\varepsilon = 0$, whereas $\varepsilon = 10^{-20}$ yields finite weights.

- Hint: Cast logits and biases to `np.float32` before evaluating `1.0 / (1.0 + np.exp(-logits))`.
- Implementation: implement function `dsv3_grouped_topk(logits, bias, n_group=2, topk_group=1, topk=2, routed_scaling_factor=2.5, eps=1e-20)`.
- Self-check format: a dictionary with `s`, `s_tilde`, `group_scores`, `topk_idx`, and `weights`.

## Problem 4 (medium): The three MoE token counts (`R`, `M_post_pad`, and `M_alloc`)

Grouped GEMM tile schedulers align each expert's routed token count $m_e$ up to a multiple of `tile_m` (with empty experts $m_e = 0$ contributing `0` tiles). Under CUDA Graph capture, buffers must be statically allocated before knowing $m_e$ at runtime.

(a) Given $T = 512, K = 2, E = 8$ and expert counts `[310, 0, 45, 128, 19, 512, 3, 7]`, compute logical assignments $R = T K$, exclusive prefix sums `offs` and `offs_padded`, device-side padded rows $M_{\text{post\_pad}}$, tile count, padding overhead (%), and the worst-case static CUDA-Graph bound $M_{\text{alloc}} = T K + E(\text{tile\_m} - 1)$ for `tile_m = 128`.
(b) Recompute $M_{\text{post\_pad}}$ and padding overhead (%) for Swap-AB decode (`tile_m = 16`, corresponding to `MMA_N = 16` with tokens on operand B).

- Hint: `align_up(0, tile_m) == 0`, whereas in the worst case every expert wastes at most `tile_m - 1` rows.
- Implementation: implement function `moe_padding_bounds(expert_counts, T, K, tile_m=128)`.
- Self-check format: a dictionary with `R`, `offs`, `padded_counts`, `offs_padded`, `m_post_pad`, `num_tiles`, `m_alloc`, and `padding_overhead_pct`.

## Problem 5 (hard): Dual-level NVFP4 block-16 quantization vs MXFP4

Dual-level NVFP4 encodes a tensor $X$ using a tensor-wide FP32 encode scale $s_{\text{enc}} = 2688.0 / \max|X|$ (where $2688 = 6 \times 448$) and one unsigned `UE4M3` micro-scale per 16-element block:
$$s_{\text{UE4M3}} = \operatorname{round\_UE4M3}\!\left(\frac{\max_i |x_i|}{6.0} \cdot s_{\text{enc}}\right), \qquad s_{\text{real}} = \frac{s_{\text{UE4M3}}}{s_{\text{enc}}}.$$
Each element is divided by the **already-rounded** scale $s_{\text{real}}$ and rounded to `E2M1` (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, round-to-nearest-even).

(a) Quantize and dequantize the 16-element outlier block `[0.18, -0.42, 0.75, -1.10, 0.33, 0.62, -0.88, 1.25, -0.15, 0.51, -0.94, 0.44, -0.29, 0.83, -0.67, 9.60]` with tensor $\max|X| = 48.0$.
(b) Compare its SQNR (dB) against MXFP4 (`UE8M0` power-of-two scale $2^{\lfloor \log_2 \text{amax} \rfloor - 2}$).

- Hint: Dividing by $s_{\text{real}}$ rather than the unrounded $\max_i |x_i| / 6$ cancels micro-scale quantization bias.
- Implementation: implement function `nvfp4_quantize_block16(block, tensor_amax, divide_by_rounded=True)` (and helper `mxfp4_quantize_block_ref(block)`).
- Self-check format: a dictionary with `s_enc`, `s_raw`, `s_ue4m3`, `s_real`, `codes`, `dequantized`, and `sqnr_db`.

## Problem 6 (hard): SM103 `K = 96` circular SMEM byte windows, scale-atom coalesce, and TMEM ledger

Blackwell Ultra B300 (`sm_103a`) `UTCOMMA.BLOCK16` (`tcgen05.mma...kind::mxf4nvf4.block_scale.block16`) consumes $K = 96$ FP4 elements (`48 B`) per instruction, while TMA 128-byte swizzling (`Layout_K_SW128_Atom`) loads `128 B` (`256` FP4 elements) per buffer. Because $\operatorname{lcm}(256, 96) = 768$, one `TileK = 768` mainloop iteration spans three `128 B` SMEM buffers (`buf0`, `buf1`, `buf2` = `384 B`) and issues 8 MMA instructions.

(a) Trace all 8 MMA instructions (`[0..384) B` in `48 B` steps), identifying which instructions straddle two `128 B` buffers and require circular descriptor wrapping (`lbo_mode = 1` with `next_src`).
(b) Verify that SM100's `((32,4),(16,4)):((16,4),(0,1))` and SM103's `((8,4,4),(16,4)):((16,128,4),(0,1))` map every `(m, k)` in `128 x 64` to the exact same `SWIZZLE_32_4_4` byte offset `[0..512)`.
(c) Build the TMEM column ledger (`512` columns/SM = `256 KiB/SM`) for `cta_group::2`, `MMA_M = 256, MMA_N = 256, K_sf = 192`.

- Hint: An instruction starting at byte $48 i$ crosses a `128 B` boundary whenever $\lfloor 48 i / 128 \rfloor \neq \lfloor (48 i + 47) / 128 \rfloor$.
- Implementation: implement function `sm103_circular_smem_trace(tile_k=768, inst_k=96, buf_bytes=128)` (alongside `sf_atom_offset_sm100`, `sf_atom_offset_sm103`, and `sm103_tmem_ledger`).
- Self-check format: a list of 8 trace dictionaries, exact 512-byte offset equality, and TMEM column totals.

---

## Practice problems

> The links below lead to nine drills and three longer practice problems. Try each calculation before opening its solution. The test command checks the reference calculations for all twelve.

```
# Run from the book root
python3 -m pytest -q exercises/test_practice_ch15.py
```

1. [Problem 1](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p01) · ★ · NVFP4 storage (`MiB`/`GiB`, including `UE4M3` micro-scales and FP32 per-expert global scales) and ideal B300 decode bandwidth floor ($\mu\text{s}$ at `6,720.7 GB/s`) for $E = 64, K = 8, H = 4096, I = 2048$ across BF16, MXFP8, MXFP4, and NVFP4.
2. [Problem 2](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p02) · ★ · Hand quantization in dual-level NVFP4 on `[0.25, -0.60, 1.10, -0.45, 0.89, -1.30, 0.15, 7.20]` with $\max|X| = 36.0$, comparing rounded-scale division (`23.97 dB`) vs exact-scale division (`23.83 dB`).
3. [Problem 3](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p03) · ★★ · DeepSeek-V3 grouped sigmoid router (`n_group = 4, topk_group = 2, topk = 4`) on 16 experts and fixing the `0 / 0 = NaN` underflow bug.
4. [Problem 4](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p04) · ★★ · Three token counts (`R = 1,024`, `M_post_pad`, `M_alloc = 3,056`) for $T = 256, K = 4, E = 16, \text{tile\_M} = 128$, plus exact achievable min (`1,024`), max (`2,944`), and when $M_{\text{post\_pad}} = M_{\text{alloc}}$.
5. [Problem 5](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p05) · ★★ · Exact byte offset of logical scale $(m = 77, k_{\text{sf}} = 9)$ in `SWIZZLE_32_4_4` and algebraic Chapter 2 `coalesce` equivalence between SM100 and SM103 scale atoms.
6. [Problem 6](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p06) · ★★ · Router weight placement bug hunt — proving why multiplying by $w_{t,k}$ before `FC1 + SwiGLU` scales activations by $\alpha^2 \sigma(\beta \alpha x_g)$ instead of $\alpha \sigma(\beta x_g)$.
7. [Problem 7](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p07) · ★★★ · TMEM `512`-column budget on B300 (`292` columns for 1 stage vs `548` columns for 2 stages, `36`-column overflow) and early `epi_tile_n = 32` subtile release.
8. [Problem 8](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p08) · ★★★ · SM103 `K = 96` circular SMEM descriptor trace across `TileK = 768` and output corruption diagnosis when `lbo_mode = 0` on `MMA2` and `MMA5`.
9. [Problem 9](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p09) · ★★★ · Swap-AB (`MMA_M = 128, MMA_N = 16`) vs regular (`MMA_M = 128, MMA_N = 128`) decode FLOP/SMEM efficiency across $m_e \in \{1, 2, 4, 8, 32, 128\}$ and exact crossover token count.
10. [Problem 10](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p10) · ★★★ · Auditing 32-bit signed `cutlass.Int32` stride overflow at row `65,536` ($T = 16,384, K = 8, I = 16,384$, fixed via `cutlass.Int64`) and unaligned per-expert `SFA` base pointers when $m_0 = 37$.
11. [Problem 11](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p11) · ★★★★ · Vectorized fused `SwiGLU + Dual-Level NVFP4 Quantization + SWIZZLE_32_4_4` scale packer with zeroed sentinel padding (`SQNR > 19.5 dB`).
12. [Problem 12](https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:p12) · ★★★★ · Dual-stream shared-expert overlap crossover (`SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`) and `<= 8`-bucket CUDA-Graph capture schedule on B300 (`148 SMs`, `268.6 GiB`).
