# -*- coding: utf-8 -*-
"""Calculation core for the chapter 12 practice problems (plain Python, standard library only, no GPU needed).

The practice problems are in the chapter 12 practice section and in the parallelism sizing exercise file.

The constants are the same values as in that exercise, for one B300 GPU:
NVLink 720 GB/s per GPU in one direction (nominal 900 x 0.8), InfiniBand 40 GB/s per GPU (an assumed value, nominal 50 x 0.8),
measured HBM 6.72 TB/s per GPU, and BF16 dense peak 2250 TFLOP/s per GPU.
The logs and measurement tables are teaching values. The numbers that the functions print are calculated, not measured.
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex12_parallelism_sizing import (  # noqa: E402
    GB, IB_EFF_BPS, NVLINK_EFF_BPS, adam_bytes_per_gpu, overlap_times, ring_allreduce_bytes,
    tp_comm_bytes_per_layer,
)

HBM_BPS = 6.72e12
B300_PEAK = 2250e12


# ------------------------------------------------------------------ Practice 1: reading nccl-tests logs
def bus_factor(op: str, n: int) -> float:
    """Correction factor of nccl-tests that turns algbw into busbw, for each collective and n GPUs."""
    if op == "allreduce":
        return 2.0 * (n - 1) / n
    if op in ("reducescatter", "allgather", "alltoall"):
        return (n - 1) / n
    if op in ("broadcast", "reduce"):
        return 1.0
    raise ValueError(op)


def algbw_busbw(size_bytes: float, t_s: float, n: int, op: str = "allreduce") -> tuple:
    """Return (algbw, busbw), both in B/s.

    algbw = S / t, where S is the data size in bytes and t is the time in seconds.
    busbw = algbw x correction factor.
    """
    alg = size_bytes / t_s
    return alg, alg * bus_factor(op, n)


def allreduce_floor_ms(size_bytes: float, n: int, bw_bps: float) -> float:
    """Lower bound in ms for an all-reduce with zero latency, when the slowest link of the ring runs at bw_bps."""
    return ring_allreduce_bytes(size_bytes, n) / bw_bps * 1e3


def naive_gather_ms(size_bytes: float, n: int, bw_bps: float) -> float:
    """For comparison: the receive time in ms when one GPU gets the full vectors of the other n - 1 GPUs and adds them up."""
    return (n - 1) * size_bytes / bw_bps * 1e3


# ------------------------------------------------------------------ Practice 2: choosing a ZeRO stage before running out of memory
def zero_table(params: float, dp: int, act_gb: float) -> dict:
    """Total memory per GPU for ZeRO stages 0 to 3, in decimal GB (10^9 bytes).

    Memory = (parameters + gradients + optimizer states) / 1e9 + activations, in decimal GB.
    """
    return {z: sum(adam_bytes_per_gpu(params, dp, z)) / GB + act_gb for z in range(4)}


def min_zero_stage(params: float, dp: int, act_gb: float, mem_gb: float):
    """Lowest ZeRO stage that fits in mem_gb. Returns None if no stage fits.

    A lower stage needs less communication, so the lowest stage that fits is the best choice.
    """
    t = zero_table(params, dp, act_gb)
    for z in range(4):
        if t[z] <= mem_gb:
            return z
    return None


def zero_comm_multiplier(stage: int) -> float:
    """Gradient communication of ZeRO relative to the all-reduce of plain data parallelism (DP).

    From the ZeRO paper: stages 1 and 2 are the same as DP, and stage 3 is 1.5 times DP.
    """
    return 1.5 if stage >= 3 else 1.0


# ------------------------------------------------------------------ Practice 3: DDP bucket size
def bucket_overlap(total_bytes: float, bucket_bytes: float, n: int, bw_bps: float, alpha_s: float, backward_s: float) -> dict:
    """Time that the all-reduce of gradient buckets (bucket_bytes each) overlaps with backward, in FIFO order.

    Communication time of one bucket = 2(n - 1) x alpha + 2(n - 1) / n x b / bw.
    The backward compute is split into equal parts, one for each bucket.
    """
    nb = math.ceil(total_bytes / bucket_bytes)
    b = total_bytes / nb
    comm_each = 2 * (n - 1) * alpha_s + ring_allreduce_bytes(b, n) / bw_bps
    serial, over = overlap_times([backward_s / nb] * nb, [comm_each] * nb)
    return {"buckets": nb, "comm_each_ms": comm_each * 1e3, "comm_total_ms": comm_each * nb * 1e3,
            "total_ms": over * 1e3, "exposed_ms": (over - backward_s) * 1e3, "serial_ms": serial * 1e3}


def boundary_bucket_bytes(total_bytes: float, n: int, bw_bps: float, alpha_s: float, backward_s: float) -> float:
    """Bucket size where the communication of one bucket equals its backward slice (the U-shape boundary).

    Slice = backward_s x b / total_bytes. Communication = 2(n - 1) x alpha + 2(n - 1)/n x b / bw.
    Solve for b. Below this size the fixed latency makes communication fall behind.
    """
    slope = backward_s / total_bytes - 2 * (n - 1) / n / bw_bps
    return 2 * (n - 1) * alpha_s / slope


# ------------------------------------------------------------------ Practice 4: inside-node and outside-node share of expert-parallel all-to-all
def ep_alltoall_split(tokens: int, h: int, top_k: int, ep: int, gpus_per_node: int = 8, bpe: int = 2,
                      remote_node_frac: float | None = None) -> dict:
    """In one all-to-all, split the bytes that one GPU sends into three parts: to itself, to another GPU on the same node
    (NVLink), and to a GPU on another node (InfiniBand).

    Assumes the experts are spread evenly over ep GPUs and the routing is uniform.
    Each copy goes to each GPU with probability 1 / ep.
    If remote_node_frac is given, it replaces the share of copies that go to other nodes (node-limited routing is assumed).
    """
    copies_bytes = tokens * top_k * h * bpe
    k = min(ep, gpus_per_node)                 # Number of GPUs on the same node, including itself.
    local = copies_bytes / ep
    nvlink = copies_bytes * (k - 1) / ep
    ib = copies_bytes * (ep - k) / ep          # 0 when ep <= gpus_per_node (it never becomes negative)
    if remote_node_frac is not None:
        ib = copies_bytes * remote_node_frac
        nvlink = (copies_bytes - ib) * (gpus_per_node - 1) / gpus_per_node
        local = copies_bytes - ib - nvlink
    return {"total": copies_bytes, "local": local, "nvlink": nvlink, "ib": ib}


def alltoall_link_times_ms(split: dict, nvlink_bps: float = NVLINK_EFF_BPS, ib_bps: float = IB_EFF_BPS) -> tuple:
    """Time in ms that the NVLink share and the IB share each take, on their own links."""
    return split["nvlink"] / nvlink_bps * 1e3, split["ib"] / ib_bps * 1e3


def alltoall_time_ms(split: dict, nvlink_bps: float = NVLINK_EFF_BPS, ib_bps: float = IB_EFF_BPS) -> float:
    """Time in ms. The two links are assumed to work at the same time, so the result is the slower one."""
    return max(alltoall_link_times_ms(split, nvlink_bps, ib_bps))


# ------------------------------------------------------------------ Practice 5: inference capacity planning
def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, bpe: int = 2) -> int:
    """Bytes of KV cache per token: keys and values (2) x bytes per element x KV heads x head dimension x layers."""
    return 2 * bpe * kv_heads * head_dim * layers


def paged_tokens(length: int, block: int = 16) -> int:
    """Token slots that block-wise allocation really reserves: ceil(length / block) x block."""
    return math.ceil(length / block) * block


def max_requests(free_bytes: float, tokens_per_request: int, per_token: int) -> int:
    """Number of whole requests that fit in free_bytes, when each request reserves tokens_per_request tokens."""
    return int(free_bytes // (tokens_per_request * per_token))


def decode_floor_ms_multi(weight_bytes: float, kv_total_bytes: float, n_gpus: int, bw_bps: float = HBM_BPS) -> float:
    """Lower bound per decode step in ms. The weights and the KV cache are read at the same time by n_gpus GPUs.

    Assumes the TP sharding splits them evenly.
    """
    return (weight_bytes + kv_total_bytes) / (n_gpus * bw_bps) * 1e3


def decode_compute_ms(requests: int, params: float, n_gpus: int, peak: float = B300_PEAK, eff: float = 1.0) -> float:
    """Compute time in ms of one decode step: 2 FLOP per parameter per token, one token per request.

    eff is the achieved share of the peak (1.0 is the lower bound, 0.4 is the assumption of the chapter).
    """
    return 2 * params * requests / (n_gpus * peak * eff) * 1e3


# ------------------------------------------------------------------ Practice 6: mismatched order of collective calls
def first_collective_mismatch(seqs: dict):
    """seqs maps each rank to its list of (op, bytes) in call order, within one communicator. NCCL matches calls by their order.

    Returns the first position i where the (op, bytes) pairs differ, with the call at that position for each rank.
    Returns None if all ranks match.
    If one rank ran out of calls earlier, the other ranks have no partner. The function marks that rank as 'MISSING'
    at position len(shorter list).
    """
    longest = max(len(v) for v in seqs.values())
    for i in range(longest):
        row = {r: (v[i] if i < len(v) else "MISSING") for r, v in seqs.items()}
        if len(set(row.values())) > 1:
            return i, row
    return None


def ddp_call_sequence(steps: int, buckets: int, bucket_bytes: int, skip_backward_at: tuple = ()) -> list:
    """DDP: each step's backward pass issues `buckets` all-reduce calls. The steps listed in skip_backward_at skip backward."""
    seq = []
    for s in range(steps):
        if s in skip_backward_at:
            continue
        seq.extend([("allreduce", bucket_bytes)] * buckets)
    return seq


# ------------------------------------------------------------------ Practice 7: step time model
def step_time_model(params: float, layers: int, hidden: int, seq: int, global_batch: int, tp: int, pp: int, world: int,
                    mfu: float = 0.4, peak: float = B300_PEAK, buckets: int = 20, act_gb: float = 20.0) -> dict:
    """Simple model of one training step for a model of about 70B parameters. The default peak is one B300 GPU.

    It joins the formulas of sections 4 and 5 of the chapter text.

    - Compute: t_comp = 6 x P x T / (W x peak x mfu), where T = global_batch x seq. Backward takes 2/3 of it.
    - Micro-batch size is 1. dp = world / (tp x pp), and m = global_batch / dp.
      The pipeline makes the compute (1 + (pp - 1) / m) times longer.
    - TP communication (NVLink, not overlapped): layers / pp x m x TP bytes per layer / 720 GB/s. It is 0 when tp = 1.
    - DP communication (InfiniBand, ZeRO-1): the same total as a ring all-reduce, 2(dp - 1) / dp x 2 x shard bytes,
      split into two halves. The gradient reduce-scatter half overlaps with backward in FIFO order, using `buckets` buckets.
      The all-gather half of the updated parameters runs after the optimizer step. It cannot overlap, so it is fully exposed.
    - The model ignores the activation traffic between PP stages, the latency alpha, and the optimizer time.
      All of them are assumed to be small.
    """
    dp = world // (tp * pp)
    assert tp * pp * dp == world
    m = global_batch // dp
    tokens = global_batch * seq
    t_comp = 6 * params * tokens / (world * peak * mfu)
    stretch = 1 + (pp - 1) / m
    t_pipe = t_comp * stretch
    bwd = t_pipe * 2 / 3
    shard = params / (tp * pp)
    tp_s = 0.0 if tp == 1 else (layers / pp) * m * tp_comm_bytes_per_layer(seq, 1, hidden, tp) / NVLINK_EFF_BPS
    dp_s = 0.0 if dp == 1 else ring_allreduce_bytes(2 * shard, dp) / IB_EFF_BPS
    rs_s = ag_s = dp_s / 2                      # reduce-scatter half and all-gather half
    _, over = overlap_times([bwd / buckets] * buckets, [rs_s / buckets] * buckets)
    step = (t_pipe - bwd) + over + ag_s + tp_s
    mem = (4 * shard + 12 * shard / dp) / GB + act_gb
    return {"dp": dp, "m": m, "t_comp": t_comp, "t_pipe": t_pipe, "tp_s": tp_s, "dp_s": dp_s,
            "rs_exposed_s": over - bwd, "ag_s": ag_s,
            "dp_exposed_s": over - bwd + ag_s, "step_s": step, "eff_mfu": mfu * t_comp / step, "mem_gb": mem}


# ------------------------------------------------------------------ Small examples from the extra sections of the chapter (for hand-check)
def _matmul(a: list, b: list) -> list:
    """Small matrix product of lists of lists. It checks the hand-worked examples without numpy."""
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def _relu(z: list) -> list:
    """ReLU applied to each element of a list of lists."""
    return [[max(v, 0) for v in row] for row in z]


def tp_mlp_split_demo() -> dict:
    """Section 4.2: split Y = relu(X A) B with TP = 2. A is split by columns and B by rows.

    Returns the full result, the partial result of each GPU, and their sum.
    """
    X = [[1, 2]]
    A = [[1, -1, 1, 2], [1, 1, 0, 1]]
    B = [[1, 0], [2, 1], [0, 1], [1, -1]]
    full = _matmul(_relu(_matmul(X, A)), B)
    y0 = _matmul(_relu(_matmul(X, [row[:2] for row in A])), B[:2])
    y1 = _matmul(_relu(_matmul(X, [row[2:] for row in A])), B[2:])
    total = [[u + v for u, v in zip(r0, r1)] for r0, r1 in zip(y0, y1)]
    return {"full": full, "gpu0": y0, "gpu1": y1, "sum": total}


def pp_forward_grid(p: int, m: int) -> list:
    """Section 4.3: pipeline grid for the forward pass only. grid[stage][t] is the micro-batch number (1 to m), or None when the stage is idle."""
    return [[(t - s + 1) if 0 <= t - s < m else None for t in range(m + p - 1)] for s in range(p)]


def ring_owner(piece: int, n: int) -> int:
    """Section 2.2: piece number `piece` starts on GPU `piece`. When reduce-scatter finishes, GPU (piece + n - 1) % n holds its sum."""
    return (piece + n - 1) % n


def static_vs_continuous_util(remaining: list, slots: int) -> float:
    """Section 6.3: slot use in static batching = tokens actually generated / (slots x steps of the longest request)."""
    return sum(remaining) / (slots * max(remaining))
