#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Chapter 12 lab: parallelism strategy estimator. It covers TP, PP, CP, FSDP (ZeRO-3) and EP, the communication cost, and overlap.
===================================================================================

Learning goals
---------
1. Large-model training has two bottlenecks: (a) *memory* that does not fit on one GPU, and (b) *communication* between GPUs.
   Each parallelization splits the memory, but it adds communication. This script calculates that trade-off with numbers.
2. Memory: how much per GPU the parameters, gradients, optimizer state and activations need, under TP, PP, CP, ZeRO and EP.
   (Mixed-precision Adam: per parameter, bf16 weight 2 B + bf16 grad 2 B + fp32 master/m/v 12 B = 16 B. This is K=12 in the ZeRO paper.)
3. Communication: bytes sent per GPU per step, and the time over a link (NVLink or InfiniBand) with a given bandwidth.
4. Simulate the ring all-reduce cost 2(N−1)/N · S *directly*, and check that it matches the closed form.
5. Overlap simulator: when backward compute and gradient communication overlap, see how much time is saved, and where
   the communication becomes *exposed*, on a timeline.
6. Read the NCCL, NVSHMEM and PyTorch distributed (DDP, FSDP) example sources, with their comments.

How to run
---------
    python3 labs/ch12_parallelism_estimator.py

It needs only NumPy and finishes in about 1 second on a CPU. The last line, `ALL CHECKS PASSED`, shows success.

What the output means
-----------
- Each column of the memory table is in GiB of one GPU (1 GiB = 2^30 B). The B300 device has 268.6 GiB (275040 MiB). Above that, the table shows `OOM`.
- The communication table uses the B300 NVLink 5 link (the default). The H100 NVLink 4 column is kept for comparison.
- The communication table shows GB per GPU per step (all n_micro micro-batches), and the NVLink and IB time (ms). The activation in the memory table is for one micro-batch in flight at a time (pp=1).
- In the overlap timeline, the numbers in the `compute` and `comm` rows are bucket numbers (0–7). The first line of each case, `exposed comm`, is the communication time that compute does not hide.

Sources of the constants (all are adjustable assumptions, and each one gives its basis)
----------------------------------------------------
- 16 B/param (2+2+12): the mixed-precision Adam calculation in Rajbhandari et al., "ZeRO" (SC'20).
- Activation formula s·b·h·(34 + 5·a·s/h) bytes/layer: Korthikanti et al., "Reducing Activation
  Recomputation in Large Transformer Models" (2022). FlashAttention removes the 5·a·s/h term.
- NVLink bandwidth: NVIDIA public specs. B300 NVLink 5 1.8 TB/s GPU-to-GPU (both directions summed), so 900 GB/s one way.
  H100 NVLink4 900 GB/s (both directions summed), so 450 GB/s one way (comparison only).
- InfiniBand: NDR 400 Gb/s = 50 GB/s one way per NIC (assumes one NIC per GPU, as in DGX/HGX systems).
- The achieved efficiency 0.8 and the link latency α (NVLink 5 µs, IB 10 µs) are *assumptions*. Replace them with the busbw from nccl-tests.
- The Llama-3-70B shape (80 layers, h=8192, ffn=28672, 64 heads, 8 KV heads, vocab 128256) is the public Meta configuration.

The GPU examples (NVSHMEM, DDP/FSDP) are included as documented strings. The runnable programs for the same code are ch12_ddp_fsdp_b300.py and ch12_nvshmem_ring_b300.cu (verified on NVIDIA B300, cc 10.3, sm_103, driver 580.178.04, torch 2.13.0+cu130. The run used one GPU shared by N ranks, so it shows that the code path is correct but not multi-GPU scaling. The environment and the output are in the B300 section of chapter 12.)
"""

import math
import sys
from dataclasses import dataclass, field

import numpy as np

GB = 1e9

# ---------------------------------------------------------------------------------------
# 0. Hardware constants (all are assumptions or public specs; see the docstring above)
# ---------------------------------------------------------------------------------------


@dataclass
class Link:
    name: str
    bw_gbps: float      # One-way GB/s (nominal)
    alpha_us: float     # Latency per hop (assumed)
    eff: float = 0.8    # Achieved efficiency (assumed)

    @property
    def eff_bw(self):
        return self.bw_gbps * GB * self.eff


NVLINK_B300 = Link("NVLink5 (B300)", 900.0, 5.0)   # default intra-node link (one way)
NVLINK_H100 = Link("NVLink4 (H100)", 450.0, 5.0)   # comparison column only
IB_NDR = Link("InfiniBand NDR 400G", 50.0, 10.0)

GIB = 2 ** 30                 # binary capacity unit (memory is shown in GiB)
B300_HBM_GIB = 275040 / 1024  # MEASURED: memory.total 275040 MiB = 268.6 GiB on the B300 device


# ---------------------------------------------------------------------------------------
# 1. Model and parallelization settings
# ---------------------------------------------------------------------------------------


@dataclass
class Model:
    layers: int = 80
    hidden: int = 8192
    ffn: int = 28672
    heads: int = 64
    kv_heads: int = 8
    vocab: int = 128256
    seq: int = 8192
    n_experts: int = 0      # 0 means dense
    top_k: int = 2          # MoE: active experts per token

    def attn_params(self):
        h = self.hidden
        kv = h * self.kv_heads // self.heads
        return h * h + h * h + 2 * h * kv  # Q, O, K, V

    def mlp_params(self):
        return 3 * self.hidden * self.ffn  # SwiGLU: gate, up, down

    def dense_params(self):
        """attention + (dense MLP) + embedding/lm_head (untied)."""
        per_layer = self.attn_params() + (0 if self.n_experts else self.mlp_params())
        return self.layers * per_layer + 2 * self.vocab * self.hidden

    def expert_params(self):
        """For MoE: all expert parameters (the sum over all experts)."""
        return self.layers * self.n_experts * self.mlp_params() if self.n_experts else 0

    def total_params(self):
        return self.dense_params() + self.expert_params()


@dataclass
class Par:
    tp: int = 1
    pp: int = 1
    cp: int = 1
    dp: int = 1          # FSDP/DDP group size
    ep: int = 1          # expert parallel (assumed to split the experts inside dp)
    zero: int = 0        # 0=DDP, 1=shard optimizer state, 2=+grad, 3=+param (FSDP)
    micro_batch: int = 1
    n_micro: int = 8     # micro-batches per step (fills the pipeline)
    flash: bool = True   # FlashAttention: removes the 5·a·s/h term
    gpus_per_node: int = 8

    @property
    def world(self):
        return self.tp * self.pp * self.cp * self.dp


# ---------------------------------------------------------------------------------------
# 2. Memory per GPU
# ---------------------------------------------------------------------------------------
BYTES_W, BYTES_G, BYTES_OPT = 2, 2, 12  # bf16 weight, bf16 grad, fp32 master+m+v


def memory_per_gpu(m: Model, p: Par):
    """Breakdown of the memory of one GPU, in bytes.

    Parameter split: dense is divided by (tp·pp). Experts are divided by (tp·pp·ep). ep splits the experts.
    ZeRO divides further across the *remaining replicas* (the dp group). Expert parameters are already split by ep,
    so the remaining replica group is dp/ep.
    """
    dense_local = m.dense_params() / (p.tp * p.pp)
    expert_local = m.expert_params() / (p.tp * p.pp * p.ep) if m.n_experts else 0.0
    dense_rep, expert_rep = p.dp, max(1, p.dp // p.ep)

    def shard(local, rep, stage):
        return local / rep if p.zero >= stage else local

    out = {}
    out["param"] = BYTES_W * (shard(dense_local, dense_rep, 3) + shard(expert_local, expert_rep, 3))
    out["grad"] = BYTES_G * (shard(dense_local, dense_rep, 2) + shard(expert_local, expert_rep, 2))
    out["optim"] = BYTES_OPT * (shard(dense_local, dense_rep, 1) + shard(expert_local, expert_rep, 1))

    # Activation: Korthikanti formula. With TP and sequence parallel, all of it is divided by tp. With CP, the sequence is divided by cp.
    s, b, h, a = m.seq, p.micro_batch, m.hidden, m.heads
    per_layer = s * b * h * (34 + (0 if p.flash else 5 * a * s / h))
    per_layer /= (p.tp * p.cp)
    layers_local = m.layers / p.pp
    in_flight = min(p.pp, p.n_micro)  # micro-batches that the first 1F1B stage holds at the same time
    out["activation"] = per_layer * layers_local * in_flight
    out["total"] = sum(out.values())
    return out


# ---------------------------------------------------------------------------------------
# 3. Collective communication cost model
# ---------------------------------------------------------------------------------------


def ring_allreduce_bytes(S, N):
    """Bytes that one GPU *sends* in a ring all-reduce: 2(N−1)/N · S."""
    return 0.0 if N <= 1 else 2.0 * (N - 1) / N * S


def ring_allreduce_time(S, N, link: Link):
    """Time = 2(N−1)·α + 2(N−1)/N · S / BW. (N−1 reduce-scatter steps + N−1 all-gather steps)"""
    if N <= 1:
        return 0.0
    return 2 * (N - 1) * link.alpha_us * 1e-6 + ring_allreduce_bytes(S, N) / link.eff_bw


def ring_half_bytes(S, N):
    """reduce-scatter or all-gather alone: (N−1)/N · S."""
    return 0.0 if N <= 1 else (N - 1) / N * S


def simulate_ring_allreduce(chunks_per_rank):
    """Run a real ring all-reduce step by step on N fake ranks.

    chunks_per_rank: list(N) of 1-D arrays (same length). Returns (result list, elements sent per rank).
    Algorithm: split the tensor into N pieces. Reduce-scatter: for N−1 steps, each rank sends one piece
    to its right neighbor, which adds it to its own piece. All-gather: pass the finished pieces around for N−1 steps.
    """
    N = len(chunks_per_rank)
    data = [np.array_split(x.astype(np.float64).copy(), N) for x in chunks_per_rank]
    sent = [0] * N
    for step in range(N - 1):  # reduce-scatter
        msgs = [(r, (r - step) % N, data[r][(r - step) % N].copy()) for r in range(N)]
        for r, c, payload in msgs:
            data[(r + 1) % N][c] = data[(r + 1) % N][c] + payload
            sent[r] += payload.size
    for step in range(N - 1):  # all-gather
        msgs = [(r, (r + 1 - step) % N, data[r][(r + 1 - step) % N].copy()) for r in range(N)]
        for r, c, payload in msgs:
            data[(r + 1) % N][c] = payload
            sent[r] += payload.size
    return [np.concatenate(d) for d in data], sent


def demo_ring():
    rng = np.random.default_rng(0)
    print("[ring all-reduce] simulation vs 2(N−1)/N·S")
    for N in (2, 3, 4, 8):
        S_elems = 8 * 6 * 5  # 240: divisible by N = 2, 3, 4 and 8
        xs = [rng.normal(size=S_elems) for _ in range(N)]
        res, sent = simulate_ring_allreduce(xs)
        want = np.sum(xs, axis=0)
        assert all(np.allclose(r, want) for r in res)
        formula = ring_allreduce_bytes(S_elems, N)
        assert all(abs(s - formula) < 1e-9 for s in sent)
        print(f"  N={N}: elements sent per rank {sent[0]} = 2(N−1)/N·S = {formula:.1f} ✓  (sum matches)")
    # Closed-form limits: N=2 gives S, and N→∞ gives 2S
    assert ring_allreduce_bytes(100, 2) == 100
    assert abs(ring_allreduce_bytes(100, 10 ** 6) - 200) < 1e-3
    # Time model: large messages are set by the BW term, small messages by the latency term
    big, small = 1 * GB, 4096
    t_big = ring_allreduce_time(big, 8, NVLINK_B300)
    assert abs(t_big - ring_allreduce_bytes(big, 8) / NVLINK_B300.eff_bw) / t_big < 0.03  # The latency term (70 µs) is about 2.8%
    t_small = ring_allreduce_time(small, 8, NVLINK_B300)
    assert t_small > 0.9 * 2 * 7 * NVLINK_B300.alpha_us * 1e-6
    print(f"  1 GB@N=8 NVLink5 (B300): {t_big * 1e3:.2f} ms (BW-bound),  4 KiB: {t_small * 1e6:.1f} µs (latency-bound)")


# ---------------------------------------------------------------------------------------
# 4. Communication volume per step (bytes sent per GPU)
# ---------------------------------------------------------------------------------------


def comm_per_step(m: Model, p: Par):
    """Bytes per GPU per step for each parallelization, and the group size of the link used.

    Returns a dict: name -> (bytes, group_size). Every formula follows the approximations and assumptions in the comments below.
    """
    s, b, h = m.seq, p.micro_batch, m.hidden
    act_bytes = (s / p.cp) * b * h * BYTES_W   # One tensor at the layer boundary (bf16)
    layers_local = m.layers / p.pp
    mb = p.n_micro
    out = {}
    # TP: each layer does 2 all-reduces in forward (attn, mlp) and 2 in backward. (With sequence parallel,
    # each AR is split into RS + AG, but the total stays the same.)
    out["TP"] = (4 * layers_local * mb * ring_allreduce_bytes(act_bytes, p.tp), p.tp)
    # PP: at each boundary, send the activation forward and the gradient backward (point-to-point). Twice per micro-batch.
    out["PP"] = (0.0 if p.pp == 1 else 2 * mb * act_bytes, p.pp)
    # CP (ring attention): pass the K,V pieces around for (cp−1) steps. Forward is one pass. Backward is two passes, including dK and dV, so 3 times in total (assumed).
    kv_bytes = (s / p.cp) * b * (h * m.kv_heads // m.heads) * 2 * BYTES_W
    out["CP"] = (0.0 if p.cp == 1 else 3 * layers_local * mb * (p.cp - 1) * kv_bytes, p.cp)
    # DP family: based on the local (dense) parameter bytes.
    local_w = BYTES_W * (m.dense_params() / (p.tp * p.pp))
    local_g = BYTES_G * (m.dense_params() / (p.tp * p.pp))
    if p.zero >= 3:
        # Two all-gathers per micro-batch (forward and backward), one reduce-scatter per step, so (2·mb+1) × (N−1)/N · W
        out["FSDP"] = ((2 * mb + 1) * ring_half_bytes(local_w, p.dp), p.dp)
    else:
        # ZeRO-1/2 included: reduce-scatter(G) + all-gather(W) = 2(N−1)/N·S, the same total as all-reduce (ZeRO paper)
        out["GRAD"] = (ring_allreduce_bytes(local_g, p.dp), p.dp)
    # EP: each layer does a dispatch all-to-all and a combine all-to-all, in forward and in backward, so 4 in total. Each token is sent to top_k experts.
    if m.n_experts and p.ep > 1:
        tok_bytes = (s / p.cp) * b * h * BYTES_W * m.top_k
        out["EP"] = (4 * layers_local * mb * tok_bytes * (p.ep - 1) / p.ep, p.ep)
    return out


def group_stride(kind, p: Par):
    """Rank placement assumption: ranks are placed in order, starting inside the node: TP, then CP, then (EP/DP), then PP (the Megatron default order).
    So the two neighbor ranks of each communication group are one stride apart: TP 1, CP tp, DP/FSDP/EP tp·cp, PP tp·cp·dp.
    """
    return {"TP": 1, "CP": p.tp, "DP": p.tp * p.cp, "GRAD": p.tp * p.cp, "FSDP": p.tp * p.cp,
            "EP": p.tp * p.cp, "PP": p.tp * p.cp * p.dp}[kind]


def pick_link(kind, group, p: Par, intra, inter):
    """Width that the group takes = stride × group. It must fit inside the node (gpus_per_node) to use NVLink. Otherwise it uses InfiniBand.
    With tp=8, TP fills the node, so every CP, DP and PP group is outside the node and uses IB (the placement lesson of ch12)."""
    return intra if group_stride(kind, p) * group <= p.gpus_per_node else inter


def comm_time_ms(nbytes, group, link):
    """Bandwidth term + one (group−1)·α. Limit: it does not multiply α by the number of collective calls in a step (hundreds to thousands per layer and micro-batch),
    so it underestimates the latency term. With TP, which sends many small messages, the real time is longer."""
    if group <= 1 or nbytes == 0:
        return 0.0
    return (nbytes / link.eff_bw + (group - 1) * link.alpha_us * 1e-6) * 1e3


# ---------------------------------------------------------------------------------------
# 5. Overlap simulator
# ---------------------------------------------------------------------------------------


def serial_timeline(compute, comm):
    """All compute, then all communication. (No overlap.) Returns (total time, list of intervals)."""
    t, segs = 0.0, []
    for i, c in enumerate(compute):
        segs.append(("C", i, t, t + c))
        t += c
    for i, mcost in enumerate(comm):
        segs.append(("M", i, t, t + mcost))
        t += mcost
    return t, segs


def overlapped_timeline(compute, comm):
    """Like backward: as soon as the compute of bucket i ends, its communication starts.

    The compute stream and the communication stream are independent, but inside the communication stream the order is FIFO (one NCCL stream).
    finish_i = max(ready_i, finish_{i-1}) + comm_i,   ready_i = Σ_{j≤i} compute_j
    Total time = max(end of compute, end of the last communication).
    """
    t, segs, ready = 0.0, [], []
    for i, c in enumerate(compute):
        segs.append(("C", i, t, t + c))
        t += c
        ready.append(t)
    comm_free = 0.0
    for i, mcost in enumerate(comm):
        start = max(ready[i], comm_free)
        comm_free = start + mcost
        segs.append(("M", i, start, comm_free))
    return max(t, comm_free), segs


def render_timeline(segs, total, width=60):
    rows = {"C": [" "] * width, "M": [" "] * width}
    for kind, i, a, b in segs:
        lo, hi = int(a / total * width), max(int(a / total * width) + 1, int(math.ceil(b / total * width)))
        for x in range(lo, min(hi, width)):
            rows[kind][x] = str(i % 10)
    return f"  compute |{''.join(rows['C'])}|\n  comm    |{''.join(rows['M'])}|"


def demo_overlap():
    print("\n[overlap] backward compute vs gradient all-reduce (8 buckets, time unit ms)")
    compute = [10.0] * 8
    for label, comm in (("comm < compute (well hidden)", [6.0] * 8), ("comm > compute (exposed)", [14.0] * 8)):
        ts, _ = serial_timeline(compute, comm)
        to, segs = overlapped_timeline(compute, comm)
        exposed = to - sum(compute)
        print(f" {label}: serial={ts:.1f} ms  overlapped={to:.1f} ms  exposed comm={exposed:.1f} ms")
        print(render_timeline(segs, to))
        # Invariant: lower bound = max(sum of compute, sum of comm), upper bound = serial
        assert max(sum(compute), sum(comm)) - 1e-9 <= to <= ts + 1e-9
    # Closed form: if comm ≤ compute, only the comm of the last bucket is exposed.
    to, _ = overlapped_timeline([10.0] * 8, [6.0] * 8)
    assert abs(to - (80.0 + 6.0)) < 1e-9
    # If comm is much larger, comm dominates: first bucket ready time + Σcomm
    to, _ = overlapped_timeline([10.0] * 8, [14.0] * 8)
    assert abs(to - (10.0 + 8 * 14.0)) < 1e-9
    # With one bucket, nothing overlaps, so it equals serial. (This is why DDP needs bucketing.)
    t1, _ = overlapped_timeline([80.0], [20.0])
    s1, _ = serial_timeline([80.0], [20.0])
    assert abs(t1 - s1) < 1e-9
    print("  With 1 bucket there is no overlap (same as serial).")
    print("  If comm per bucket ≤ compute per bucket, the exposed comm shrinks to the last bucket alone (6 ms). If comm is longer, "
          "first bucket ready + Σcomm − Σcompute (42 ms) is exposed.")


# ---------------------------------------------------------------------------------------
# 6. Demo: compare the settings for the Llama-3-70B shape
# ---------------------------------------------------------------------------------------


def demo_memory_and_comm():
    m = Model()
    P = m.total_params()
    print(f"\n[model] Llama-3-70B shape parameters = {P / 1e9:.2f} B (public value ≈ 70.6 B)")
    assert abs(P / 1e9 - 70.55) / 70.55 < 0.01

    # Closed-form check: with DDP (zero=0), tp·pp=8 and dp=1, param+grad+optim = 16 B × P / 8
    p = Par(tp=8, pp=1, cp=1, dp=1, zero=0)
    mem = memory_per_gpu(m, p)
    assert abs((mem["param"] + mem["grad"] + mem["optim"]) - 16 * P / 8) / (16 * P / 8) < 1e-9

    configs = [
        ("DDP  tp1 dp64        ", Par(tp=1, pp=1, dp=64, zero=0)),
        ("ZeRO-1 tp8 dp8       ", Par(tp=8, pp=1, dp=8, zero=1)),
        ("ZeRO-2 tp8 dp8       ", Par(tp=8, pp=1, dp=8, zero=2)),
        ("FSDP(Z3) tp8 dp8     ", Par(tp=8, pp=1, dp=8, zero=3)),
        ("FSDP(Z3) tp1 dp64    ", Par(tp=1, pp=1, dp=64, zero=3)),
        ("tp8 pp4 dp2 (Z1)     ", Par(tp=8, pp=4, dp=2, zero=1, n_micro=16)),
        ("tp8 pp2 cp4 dp1 (Z1) ", Par(tp=8, pp=2, cp=4, dp=1, zero=1)),
    ]
    print(f"\n[memory per GPU, unit GiB]\n{'config':22s} {'world':>5s} {'param':>7s} {'grad':>7s} {'optim':>7s} {'act':>7s} {'total':>9s}")
    totals = {}
    for name, p in configs:
        mm = memory_per_gpu(m, p)
        totals[name.strip()] = mm["total"]
        flag = f"  OOM(>{B300_HBM_GIB:.1f} GiB)" if mm["total"] > B300_HBM_GIB * GIB else ""
        print(f"{name} {p.world:5d} {mm['param'] / GIB:7.1f} {mm['grad'] / GIB:7.1f} {mm['optim'] / GIB:7.1f} "
              f"{mm['activation'] / GIB:7.1f} {mm['total'] / GIB:9.1f}{flag}")
    # Monotonic: with the same tp·dp, memory goes down as the ZeRO stage goes up
    z = [memory_per_gpu(m, Par(tp=8, dp=8, zero=k))["total"] for k in range(4)]
    assert z[0] > z[1] > z[2] > z[3]
    # ZeRO-3: param+grad+optim = 16P/(tp·pp·dp)
    mm = memory_per_gpu(m, Par(tp=8, dp=8, zero=3))
    assert abs(mm["param"] + mm["grad"] + mm["optim"] - 16 * P / 64) < 1.0
    # flash removes the 5as/h term of the activation (s=8192, a=64, h=8192 → 5·a·s/h = 320 ≫ 34)
    no_flash = memory_per_gpu(m, Par(tp=8, dp=8, zero=3, flash=False))["activation"]
    with_flash = memory_per_gpu(m, Par(tp=8, dp=8, zero=3, flash=True))["activation"]
    assert abs(no_flash / with_flash - (34 + 320) / 34) < 1e-9
    # CP divides the activation along the sequence
    a1 = memory_per_gpu(m, Par(tp=8, cp=1))["activation"]
    a4 = memory_per_gpu(m, Par(tp=8, cp=4))["activation"]
    assert abs(a1 / a4 - 4) < 1e-9

    # --- communication ---
    print(f"\n{'config':22s} {'kind':5s} {'GB/step (sum over n_micro)':>9s} {'group':>5s} {'B300 NVLink ms':>15s} {'H100 NVLink ms':>15s} {'IB ms':>9s} {'chosen':>8s}")
    for name, p in configs[1:4] + configs[5:]:
        for kind, (nb, grp) in comm_per_step(m, p).items():
            if nb == 0:
                continue
            nv, nv_h100, ib = comm_time_ms(nb, grp, NVLINK_B300), comm_time_ms(nb, grp, NVLINK_H100), comm_time_ms(nb, grp, IB_NDR)
            ch = "NVLink" if pick_link(kind, grp, p, NVLINK_B300, IB_NDR) is NVLINK_B300 else "IB"
            print(f"{name} {kind:5s} {nb / GB:9.1f} {grp:5d} {nv:15.1f} {nv_h100:15.1f} {ib:9.1f} {ch:>8s}")
            assert ib > nv  # IB is slower than NVLink (50 vs 900 GB/s)
    # Placement check: with tp=8, TP fills the node, so DP/FSDP use IB and TP uses NVLink.
    p88 = Par(tp=8, dp=8, zero=3)
    assert pick_link("FSDP", 8, p88, NVLINK_B300, IB_NDR) is IB_NDR
    assert pick_link("TP", 8, p88, NVLINK_B300, IB_NDR) is NVLINK_B300
    assert pick_link("GRAD", 8, Par(tp=1, dp=8), NVLINK_B300, IB_NDR) is NVLINK_B300  # With tp=1, dp=8 is inside the node
    assert pick_link("PP", 4, Par(tp=8, pp=4, dp=2), NVLINK_B300, IB_NDR) is IB_NDR
    fsdp_b, fsdp_g = comm_per_step(m, p88)["FSDP"]
    print(f"\nFSDP tp8 dp8 crosses the node boundary: {comm_time_ms(fsdp_b, fsdp_g, IB_NDR):.1f} ms over IB. "
          f"Do not read the NVLink value ({comm_time_ms(fsdp_b, fsdp_g, NVLINK_B300):.1f} ms) for it.")

    # Closed form (one micro-batch): FSDP comm = 3(N−1)/N · W, DDP all-reduce = 2(N−1)/N · G, so FSDP/DDP = 1.5 (when N is large)
    pf = Par(tp=1, dp=64, zero=3, n_micro=1)
    pd = Par(tp=1, dp=64, zero=0)
    f = comm_per_step(m, pf)["FSDP"][0]
    d = comm_per_step(m, pd)["GRAD"][0]
    assert abs(f / d - 1.5) < 1e-9  # ZeRO paper: ZeRO-3 comm = 1.5 times DDP
    print(f"\nFSDP(ZeRO-3)/DDP comm ratio = {f / d:.2f} (the 1.5× of the ZeRO paper)")


def demo_moe():
    m = Model(layers=32, hidden=4096, ffn=14336, heads=32, kv_heads=8, vocab=32000, n_experts=8, top_k=2)
    print(f"\n[MoE] 8 experts, top-2 shape: total {m.total_params() / 1e9:.1f} B, active (approx.) "
          f"{(m.dense_params() + m.expert_params() * m.top_k / m.n_experts) / 1e9:.1f} B")
    base = memory_per_gpu(m, Par(tp=1, dp=8, ep=1, zero=0))
    ep8 = memory_per_gpu(m, Par(tp=1, dp=8, ep=8, zero=0))
    print(f"  expert parameter GiB: ep=1 → {2 * m.expert_params() / GIB:.1f}, ep=8 → {2 * m.expert_params() / 8 / GIB:.1f} "
          f"(dense {2 * m.dense_params() / GIB:.1f} GiB stays the same)")
    assert ep8["param"] < base["param"] * 0.3
    nb, grp = comm_per_step(m, Par(tp=1, dp=8, ep=8, n_micro=4))["EP"]
    expect = 4 * 32 * 4 * (8192 * 1 * 4096 * 2 * 2) * 7 / 8
    assert abs(nb - expect) / expect < 1e-9
    print(f"  EP all-to-all: {nb / GB:.1f} GB/step/GPU ({grp} GPU group)")


# ---------------------------------------------------------------------------------------
# 7. Example sources (documented strings. The runnable programs: ch12_*_b300.py; verified on NVIDIA B300, cc 10.3, driver 580.178.04, PyTorch 2.13 / nvidia-cutlass-dsl 4.9.0)
# ---------------------------------------------------------------------------------------

SYMMETRIC_MEMORY_CUTE_EXAMPLE = r'''
# Symmetric-memory CuTe Python ring_put: threads write directly into peer NVLink memory inside @cute.kernel.
# Verified on B300 (full runnable program: labs/ch12_symm_mem_and_graph_cute_b300.py; for scale-out IBGDA RDMA,
# see nvshmem.core / ch12_nvshmem_ring_b300.cu since CuTe DSL 4.9.0 does not link libnvshmem_device bitcode).
import cutlass, cutlass.cute as cute, torch, torch.distributed as dist
import torch.distributed._symmetric_memory as symm
from cuda.bindings import driver as cuda_drv
from cutlass.cute.runtime import from_dlpack

@cute.kernel
def symm_ring_put_kernel(gLocalTx: cute.Tensor, gPeerRx: cute.Tensor, n: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    if i < n:
        gPeerRx[i] = gLocalTx[i]                     # Direct peer NVLink store into neighbor's symmetric buffer

@cute.jit
def launch_ring_put(mTx: cute.Tensor, mRx: cute.Tensor, n: cutlass.Int32, s: cuda_drv.CUstream):
    symm_ring_put_kernel(mTx, mRx, n).launch(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), stream=s)

symm_buf = symm.empty((2, n), dtype=torch.float32, device="cuda")
hdl = symm.rendezvous(symm_buf, dist.group.WORLD)
peer_rx = hdl.get_buffer((rank + 1) % world, (2, n), torch.float32)[1]
hdl.barrier(channel=0)
compiled_put(from_dlpack(symm_buf[0]), from_dlpack(peer_rx), cutlass.Int32(n), cu_stream)
hdl.put_signal(dst_rank=(rank + 1) % world, channel=0)
hdl.wait_signal(src_rank=(rank - 1 + world) % world, channel=0)
'''
NVSHMEM_EXAMPLE = SYMMETRIC_MEMORY_CUTE_EXAMPLE

PYTORCH_DISTRIBUTED_EXAMPLE = r'''
# PyTorch DDP / FSDP example (torchrun --nproc_per_node=8 train.py)
# Verified on B300 (the full runnable program is ch12_ddp_fsdp_b300.py).
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import fully_shard   # FSDP2: shards the parameters along dim 0 (same idea as ZeRO-3)

dist.init_process_group("nccl")                  # NCCL is the backend between ranks (picks NVLink or IB automatically)
local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local)
model = build_model().cuda()

USE_FSDP = True
if USE_FSDP:
    # Shard by layer: all-gather that layer just before forward, reshard just after (memory down; comm x1.5 is for one micro-batch, see the estimator above).
    for block in model.layers:
        fully_shard(block)
    fully_shard(model)
else:
    # DDP: during backward, gather the gradients into buckets (default 25 MiB) and overlap all-reduce with compute. Same structure as overlapped_timeline.
    model = DDP(model, device_ids=[local], bucket_cap_mb=25)

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
for batch in loader:
    loss = model(batch).mean()
    loss.backward()           # reduce-scatter / all-reduce overlap with backward here
    opt.step(); opt.zero_grad(set_to_none=True)
'''


def demo_sources():
    for name, src in (("Symmetric-Memory CuTe Python", SYMMETRIC_MEMORY_CUTE_EXAMPLE), ("PyTorch DDP/FSDP", PYTORCH_DISTRIBUTED_EXAMPLE)):
        assert len(src.splitlines()) > 15
        print(f"[example source] {name}: {len(src.splitlines())} lines "
              f"(documented string. The runnable programs: ch12_symm_mem_and_graph_cute_b300.py, ch12_ddp_fsdp_b300.py; verified on B300)")


def main():
    print(f"python: {sys.executable}")
    demo_ring()
    demo_overlap()
    demo_memory_and_comm()
    demo_moe()
    demo_sources()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
