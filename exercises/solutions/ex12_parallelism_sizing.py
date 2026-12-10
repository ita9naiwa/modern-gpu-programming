# -*- coding: utf-8 -*-
"""ex12: parallelism memory and communication sizing, ring all-reduce time, and overlap gain (solution module, pure Python).
Problem file: `exercises/problems/ex12_parallelism_sizing.md`.

Source and assumptions of the constants: 16 B per parameter = 2 (bf16 weight) + 2 (bf16 grad) + 12 (fp32 master copy, m, and v).
Source: the ZeRO paper (Rajbhandari et al.). Memory capacities and footprints are in GiB (2^30 bytes).
The B300 HBM is 268.6 GiB per GPU (288.4 x 10^9 B). Traffic and rates use decimal GB (10^9 bytes).
NVLink: 900 GB/s per direction (nominal, from the B300 chapter) times an achieved efficiency of 0.8 gives 720 GB/s.
InfiniBand: 40 GB/s per GPU is an assumed value (nominal 50 GB/s times an efficiency of 0.8). It is not a B300 measurement.
"""
import itertools
import math

GB = 1e9                       # decimal GB: 10^9 bytes (traffic and rates only)
GIB = 2 ** 30                  # GiB: 2^30 bytes (1 GiB = 1.073741824 GB), used for memory capacities
NVLINK_EFF_BPS = 900e9 * 0.8   # 720 GB/s per GPU per direction (nominal 900 x assumed efficiency 0.8)
IB_EFF_BPS = 50e9 * 0.8        # 40 GB/s per GPU (assumed nominal 50 x assumed efficiency 0.8)

# ---------------------------------------------------------------------------------------
# Problem 1. 16 B per parameter and the ZeRO stages
# ---------------------------------------------------------------------------------------


def adam_bytes_per_gpu(params, dp, zero):
    """Bytes per GPU for (param, grad, optim). zero: 0 = DDP, 1 = optimizer sharding, 2 = + grads, 3 = + params.

    Solution: 7B model, dp = 8.
      DDP: 2·7e9 + 2·7e9 + 12·7e9 = 112 × 10^9 B = 104.3 GiB.
      ZeRO-3: 112 / 8 = 14 × 10^9 B = 13.0 GiB.
      ZeRO-1: param 14 + grad 14 + optim 84 / 8 = 10.5, so the total is 38.5 × 10^9 B = 35.9 GiB.
    """
    p = 2.0 * params / (dp if zero >= 3 else 1)
    g = 2.0 * params / (dp if zero >= 2 else 1)
    o = 12.0 * params / (dp if zero >= 1 else 1)
    return p, g, o


# ---------------------------------------------------------------------------------------
# Problem 2. Ring all-reduce
# ---------------------------------------------------------------------------------------


def ring_allreduce_bytes(size, n):
    """Bytes that one GPU sends = 2(n − 1)/n · size. Reduce-scatter sends (n − 1)/n, and all-gather sends (n − 1)/n."""
    return 0.0 if n <= 1 else 2.0 * (n - 1) / n * size


def ring_allreduce_time_s(size, n, bw_bps, alpha_s=0.0):
    """Time = 2(n − 1) · α + 2(n − 1)/n · size / bw. Here α is the per-step latency.

    Example: size = 2 GB (a 1B-parameter bf16 gradient), n = 8, bw = 720 GB/s.
    Then 2 · 7/8 · 2e9 / 720e9 = 4.86 ms (when α = 0).
    The same data over IB (40 GB/s) takes 87.5 ms.
    """
    if n <= 1:
        return 0.0
    return 2 * (n - 1) * alpha_s + ring_allreduce_bytes(size, n) / bw_bps


# ---------------------------------------------------------------------------------------
# Problem 3. TP communication volume: why TP stays inside one node
# ---------------------------------------------------------------------------------------


def tp_comm_bytes_per_layer(s, b, h, tp, bpe=2):
    """Forward + backward TP communication per layer, in bytes sent per GPU.
    It is 4 all-reduces (attention and MLP, forward and backward) × 2(tp − 1)/tp × (s · b · h · bpe).

    Solution: s = 4096, b = 1, h = 8192, tp = 8. The activation tensor is 67,108,864 B = 64 MiB.
    4 × 1.75 × 67.1 × 10^6 B = 469.8 × 10^6 B per layer.
    NVLink at 720 GB/s takes 0.652 ms. IB at 40 GB/s takes 11.7 ms.
    The cost adds up in every layer, so TP over IB is too costly.
    """
    act = s * b * h * bpe
    return 4 * ring_allreduce_bytes(act, tp)


# ---------------------------------------------------------------------------------------
# Problem 4. Pipeline bubble
# ---------------------------------------------------------------------------------------


def pp_bubble_fraction(p, m):
    """Bubble fraction of 1F1B (non-interleaved) = (p − 1)/(m + p − 1). Example: p = 8, m = 32 gives 7/39 = 17.9%."""
    return (p - 1) / (m + p - 1)


def pp_min_microbatches(p, target):
    """Minimum number of micro-batches so that the bubble fraction is at most the target.
    (p − 1)/(m + p − 1) ≤ t holds exactly when m ≥ (p − 1)(1 − t)/t.
    Example: p = 8, target = 5%, so m ≥ 7 · 0.95 / 0.05 = 133.
    """
    return math.ceil((p - 1) * (1 - target) / target - 1e-12)


# ---------------------------------------------------------------------------------------
# Problem 5. Overlap of communication and computation
# ---------------------------------------------------------------------------------------


def overlap_times(compute, comm):
    """Return (serial, overlapped). When bucket i finishes its compute, its communication starts.
    The communication stream is FIFO (first in, first out).

    finish_i = max(ready_i, finish_{i−1}) + comm_i, where ready_i is the cumulative compute.
    overlapped = max(end of compute, end of the last communication).
    Example: compute 10 × 4 and communication 12 × 4. Serial = 88.
    Overlapped = 10 + 4 · 12 = 58, so the gain is 30. When communication dominates, the time is the first compute plus the sum of all communication.
    Communication 6 × 4: overlapped = 40 + 6 = 46. Only the last bucket is exposed.
    """
    t, ready = 0.0, []
    for c in compute:
        t += c
        ready.append(t)
    free = 0.0
    for r, m in zip(ready, comm):
        free = max(r, free) + m
    return sum(compute) + sum(comm), max(t, free)


# ---------------------------------------------------------------------------------------
# Problem 6. EP all-to-all and CP ring-attention communication volume
# ---------------------------------------------------------------------------------------


def ep_alltoall_bytes(tokens, h, top_k, ep, bpe=2):
    """Bytes that one GPU sends in one all-to-all = tokens · top_k · h · bpe · (ep − 1)/ep.
    Example: tokens = 8192, h = 4096, top_k = 2, ep = 8. The result is 8192 · 2 · 4096 · 2 · 7/8 = 117,440,512 B ≈ 117 × 10^6 B.
    Each layer has dispatch and combine, in forward and backward, so there are 4 all-to-alls per layer.
    """
    return tokens * top_k * h * bpe * (ep - 1) / ep


def cp_ring_kv_bytes_fwd(s, b, kv_dim, cp, bpe=2):
    """Bytes of K and V that one GPU sends per layer in the forward pass of CP ring attention
    = (cp − 1) · (s/cp) · b · kv_dim · 2 (K and V) · bpe.
    Example: s = 32768, b = 1, kv_dim = 1024, cp = 4. The result is 3 · 8192 · 1024 · 2 · 2 = 100,663,296 B ≈ 101 × 10^6 B.
    """
    return (cp - 1) * (s / cp) * b * kv_dim * 2 * bpe


# ---------------------------------------------------------------------------------------
# Problem 7. Configuration search: 70B model on 64 B300 GPUs (268.6 GiB = 288.4 × 10^9 B each)
# ---------------------------------------------------------------------------------------


def config_memory_gib(params, tp, pp, dp, act_gib):
    """ZeRO-1 assumption: param and grad are split only by tp · pp (2 B + 2 B). The optimizer's 12 B is also split by dp.
    The fixed activation memory (act_gib, in GiB) is added. Both the input and the result are in GiB (2^30 B).
    """
    shard = params / (tp * pp)
    return (2 * shard + 2 * shard + 12 * shard / dp) / GIB + act_gib


def feasible_configs(params, world, mem_gib, act_gib, tp_choices=(1, 2, 4, 8), pp_choices=(1, 2, 4, 8)):
    """Return (tp, pp, dp) for each setting where tp · pp · dp = world, tp is inside one node (≤ 8), and memory is at most mem_gib (GiB).
    The list is sorted by memory, lowest first.

    Solution: 70e9 parameters, 64 B300 GPUs, 268.6 GiB (288.4 × 10^9 B) per GPU, activation 18.6 GiB (20 × 10^9 B).
      (8, 1, 8): 17.5 + 17.5 + 13.125 + 20 = 68.125 × 10^9 B = 63.4 GiB, which fits.
      (1, 1, 64): 140 + 140 + 13.125 + 20 = 313.125 × 10^9 B = 291.6 GiB, which does not fit.
      (4, 1, 16): 35 + 35 + 13.125 + 20 = 103.125 × 10^9 B = 96.0 GiB, which fits.
      (4, 2, 8): 17.5 + 17.5 + 13.125 + 20 = 68.125 × 10^9 B = 63.4 GiB, which fits.
    """
    out = []
    for tp, pp in itertools.product(tp_choices, pp_choices):
        if world % (tp * pp):
            continue
        dp = world // (tp * pp)
        mem = config_memory_gib(params, tp, pp, dp, act_gib)
        if mem <= mem_gib:
            out.append((mem, (tp, pp, dp)))
    return [c for _, c in sorted(out)]
