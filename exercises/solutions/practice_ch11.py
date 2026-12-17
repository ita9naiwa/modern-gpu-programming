"""Answer module for the chapter 11 practice problems (standard library and NumPy; no GPU run needed).

The problem text is in the online softmax exercise file, in the practice section.
The chapter 11 practice section has the same problems.

Hardware constants. The module uses the B300 (SM103) values of the chapter 11 practice table:
  - Measured HBM peak 6720.7 GB/s (6.7207 TB/s, vector add). Vendor value 8 TB/s.
  - Measured dense BF16 rate 1770.6 TFLOP/s. Vendor dense BF16 2250 TFLOP/s per GPU.
  - 148 SMs at the maximum clock 2.032 GHz (not a sustained clock).
  - exp on the MUFU unit: 16 exp operations per SM per clock, so 16 x 148 x 2.032 GHz = 4.812 TFLOP/s of exp.
  - MMA rate 7482 FLOP per SM per clock (2250 TFLOP/s / 148 / 2.032 GHz). The FlashAttention-4 paper reports 8192.
  - Shared-memory rate 8192 per clock is the paper's cycle model. No B300 shared-memory rate is measured.
"""
from __future__ import annotations

import math

import numpy as np

HBM_TBS = 6.7207                 # measured HBM peak, B300 (vendor value 8 TB/s)
PEAK_FP16_TFLOPS = 1770.6        # measured dense BF16 GEMM rate, B300
VENDOR_BF16_TFLOPS = 2250.0      # vendor dense BF16 per GPU, used for the peak-based times and the exp share
SMS = 148
CLOCK_GHZ = 2.032                # maximum SM clock, not a sustained clock
EXP_PER_CLK = 16                 # MUFU exp results per SM per clock (CUDA C++ Best Practices Guide, Table 5)
MMA_FLOP_PER_CLK = 7482          # 2250 TFLOP/s / 148 SMs / 2.032 GHz (paper value: 8192)
EXP_TFLOPS = EXP_PER_CLK * SMS * CLOCK_GHZ * 1e9 / 1e12   # 4.812 TFLOP/s of exp


# ---------------------------------------------------------------- P1 (HBM time versus compute time in standard attention)
def attention_hbm_report(n, d, bytes_per=2, hbm_tbs=HBM_TBS, peak_tflops=PEAK_FP16_TFLOPS):
    """For one attention head. The standard method writes and reads S and P through HBM, which is 4 passes over N^2 elements.
    It does 4 * N^2 * d FLOP.

    ai_fused: the ideal upper limit when Q, K, V and O are each moved only once (N / 2 FLOP per byte).
    ai_streaming: FLOP per byte in the lab model, which reads K and V again for each Q tile (128 rows).
    The lab uses the same formula as its hbm_bytes function.
    """
    s_bytes = n * n * bytes_per
    traffic = 4 * s_bytes
    flops = 4 * n * n * d
    qkvo = 4 * n * d * bytes_per
    streaming = 2 * n * d * bytes_per + 2 * math.ceil(n / 128) * n * d * bytes_per
    t_mem = traffic / (hbm_tbs * 1e12) * 1e6
    t_cmp = flops / (peak_tflops * 1e12) * 1e6
    return {
        "s_bytes": s_bytes, "traffic": traffic, "qkvo": qkvo, "flops": flops,
        "t_mem_us": t_mem, "t_cmp_us": t_cmp, "ratio": t_mem / t_cmp, "math_share": t_cmp / t_mem,
        "ai_standard": flops / (traffic + qkvo), "ai_fused": flops / qkvo,
        "ai_streaming": flops / streaming,
    }


# ---------------------------------------------------------------- P2 (accumulator precision: the running sum stops growing)
def to_bf16(x):
    """Convert float32 values to bfloat16 and return them as float32 again. Rounding is round-to-nearest-even."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    rounding = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + rounding) & np.uint32(0xFFFF0000)).view(np.float32)


def running_sum(n, dtype):
    """Add 1.0 to a running sum n times, in order. The sum is l = sum of 1.0 over a uniform score row, where every e^(s - m) = 1.

    dtype is 'fp32', 'fp16' or 'bf16'.
    """
    if dtype == "fp32":
        l = np.float32(0.0)
        for _ in range(n):
            l = np.float32(l + np.float32(1.0))
        return float(l)
    if dtype == "fp16":
        l = np.float16(0.0)
        for _ in range(n):
            l = np.float16(l + np.float16(1.0))
        return float(l)
    if dtype == "bf16":
        l = np.float32(0.0)
        for _ in range(n):
            l = to_bf16(l + np.float32(1.0))
        return float(l)
    raise ValueError(dtype)


def output_error_factor(n, dtype):
    """How many times too big the output is when the stored sum l stops early. The output is O / l with O exact, so the factor is n / l."""
    return n / running_sum(n, dtype)


def stall_point(dtype, limit=5000):
    """First value where the running sum stops growing: adding 1 leaves it unchanged. Returns None if that does not happen within limit steps."""
    cast = {"fp16": np.float16, "bf16": lambda v: to_bf16(np.float32(v))}[dtype]
    l = cast(0.0)
    for _ in range(limit):
        nxt = cast(np.float32(l) + np.float32(1.0))
        if float(nxt) == float(l):
            return float(l)
        l = nxt
    return None


# ---------------------------------------------------------------- P3 (number of tiles in a block mask)
def block_mask_tiles(n, tile, window_tiles=None, sink_tiles=0, causal=True):
    """Total number of key tiles j that all query tiles i visit.

    If window_tiles is None, the mask is causal (j <= i) or dense. Otherwise each query tile visits the sink tiles
    (j < sink_tiles) together with the window (i - w < j <= i), with j <= i.
    """
    t = math.ceil(n / tile)
    total = 0
    for i in range(t):
        if window_tiles is None:
            total += (i + 1) if causal else t
        else:
            js = set(range(min(sink_tiles, i + 1)))
            js |= set(range(max(0, i - window_tiles + 1), i + 1))
            total += len(js)
    return {"t": t, "tiles": total, "dense": t * t, "pct_dense": 100.0 * total / (t * t)}


def window_speedup(n, tile, window_tiles, sink_tiles=1):
    """Tile counts of a causal mask and of a window with a sink, and the ideal speed-up over causal (tile ratio, equal tile cost)."""
    causal = block_mask_tiles(n, tile)
    win = block_mask_tiles(n, tile, window_tiles=window_tiles, sink_tiles=sink_tiles)
    return {"causal_tiles": causal["tiles"], "window_tiles": win["tiles"], "dense_tiles": causal["dense"],
            "pct_causal": 100.0 * win["tiles"] / causal["tiles"], "pct_dense": win["pct_dense"],
            "speedup_vs_causal": causal["tiles"] / win["tiles"]}


# ---------------------------------------------------------------- P4 (merging split-KV partitions and the log base of LSE)
def partition_stats(s, v):
    """For one partition: the normalized output o and the natural-log LSE (log-sum-exp) of the scores.

    Steps: subtract the maximum score m for stability, take exp, normalize, and compute LSE = m + ln(sum of exp).
    """
    s = np.asarray(s, float)
    v = np.asarray(v, float)
    m = s.max()
    p = np.exp(s - m)
    return float(p @ v / p.sum()), float(m + math.log(p.sum()))


def merge_partitions(oA, sA, oB, sB, merge_base=math.e):
    """Merge two partitions A and B.

    o = (a * oA + b * oB) / (a + b), with a = base^(sA - m) and b = base^(sB - m), where m = max(sA, sB).
    An empty partition (s = -inf) is skipped.
    """
    if sA == -math.inf:
        return oB
    if sB == -math.inf:
        return oA
    m = max(sA, sB)
    a, b = merge_base ** (sA - m), merge_base ** (sB - m)
    return (a * oA + b * oB) / (a + b)


# ---------------------------------------------------------------- P5 (bottleneck calculator: exp share and cycles)
def exp_share(d, matmul_tflops=VENDOR_BF16_TFLOPS, exp_tflops=EXP_TFLOPS):
    """Time for exp divided by time for matmul, per score element.

    Each score element needs 4 * d FLOP of matmul and 1 exp.
    """
    return (1 / (exp_tflops * 1e12)) / (4 * d / (matmul_tflops * 1e12))


def fa4_forward_cycles(m, n, d, exp_fraction_emulated=0.0, mma_per_clk=MMA_FLOP_PER_CLK, exp_per_clk=EXP_PER_CLK):
    """Cycle counts for one tile on one SM.

    T_MMA = 4 * M * N * d / mma_per_clk. T_smem = 3 * M * N * d / 8192. T_exp = M * N / exp_per_clk for the part that the hardware MUFU unit computes.
    The fraction of exp that is emulated in software is removed from T_exp.
    The bottleneck is the unit with the largest count. The paper rates are mma_per_clk=8192 and exp_per_clk=32.
    """
    mma = 4 * m * n * d / mma_per_clk
    smem = 3 * m * n * d / 8192
    exp = (1 - exp_fraction_emulated) * m * n / exp_per_clk
    worst = max(("MMA", mma), ("SMEM", smem), ("EXP", exp), key=lambda kv: kv[1])
    return {"mma": mma, "smem": smem, "exp": exp, "bottleneck": worst[0]}


def min_emulation_fraction(d, mma_per_clk=MMA_FLOP_PER_CLK, exp_per_clk=EXP_PER_CLK):
    """Smallest emulated share f of exp for which the hardware exp cycles (1 - f) * M * N / exp_per_clk do not exceed the MMA cycles.

    For M = N = 128 this is f = 1 - T_MMA / T_exp with no emulation. The result is 0 when exp is already below MMA.
    """
    base = fa4_forward_cycles(128, 128, d, mma_per_clk=mma_per_clk, exp_per_clk=exp_per_clk)
    return max(0.0, 1.0 - base["mma"] / base["exp"])


# ---------------------------------------------------------------- P6 (rows of -inf: bottom-right causal mask)
def bottom_right_causal_mask(nq, nk):
    """True means the key can be seen. The last query sees every key: j <= i + (nk - nq)."""
    i = np.arange(nq)[:, None]
    j = np.arange(nk)[None, :]
    return j <= i + (nk - nq)


def masked_rows(nq, nk):
    """Query rows that see no key at all under the bottom-right causal mask."""
    return [int(i) for i in np.where(~bottom_right_causal_mask(nq, nk).any(axis=1))[0]]


def streaming_masked(S, V, tile, safe=True):
    """Stream the scores S (nq x nk, masked entries are -inf) and the values V (nk x dv) through in column tiles of width tile.

    safe=False is the buggy version. It leaves out the handling of m_safe and of empty rows.
    """
    nq, nk = S.shape
    m = np.full(nq, -np.inf)
    l = np.zeros(nq)
    O = np.zeros((nq, V.shape[1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        for j in range(0, nk, tile):
            sj, vj = S[:, j:j + tile], V[j:j + tile]
            m_new = np.maximum(m, sj.max(axis=1))
            base = np.where(m_new == -np.inf, 0.0, m_new) if safe else m_new
            alpha = np.exp(m - base)
            p = np.exp(sj - base[:, None])
            l = alpha * l + p.sum(axis=1)
            O = alpha[:, None] * O + p @ vj
            m = m_new
        if safe:
            return O / np.where(l == 0, 1.0, l)[:, None]
        return O / l[:, None]


# ---------------------------------------------------------------- P7 (attention budget in one training step)
def attention_training_budget(n, d, heads, batch, bytes_per=2, causal=True, mfu=0.5,
                              peak_tflops=VENDOR_BF16_TFLOPS, layers=1):
    """Storage and time for one layer, forward plus backward.

    FlashAttention backward uses 5 matmuls, which is 2.5 times the forward cost.
    The time uses mfu (model FLOP utilization): the achieved FLOP/s is peak_tflops times mfu.
    """
    hb = heads * batch
    qkvo = 4 * hb * n * d * bytes_per
    p_naive = hb * n * n * bytes_per
    lse = hb * n * 4
    fwd = 4 * n * n * d * hb * (0.5 if causal else 1.0)
    bwd = 2.5 * fwd
    t = (fwd + bwd) / (peak_tflops * 1e12 * mfu)
    return {"qkvo": qkvo, "p_naive": p_naive, "lse": lse, "naive_total": qkvo + p_naive,
            "flash_total": qkvo + lse, "fwd_flops": fwd, "bwd_flops": bwd,
            "ms_per_layer": t * 1e3, "s_per_step": t * layers,
            "qkvo_gib": qkvo / 2 ** 30, "p_naive_gib": p_naive / 2 ** 30, "naive_gib": (qkvo + p_naive) / 2 ** 30,
            "flash_gib": (qkvo + lse) / 2 ** 30, "naive_gib_model": (qkvo + p_naive) * layers / 2 ** 30,
            "flash_gib_model": (qkvo + lse) * layers / 2 ** 30, "mem_ratio": (qkvo + p_naive) / (qkvo + lse)}
