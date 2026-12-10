"""Analytical verification core for the Chapter 8 (`ch07` semantic ID) practice problems (plain Python).

Every number that the Chapter 8 (`chapters/ch08.tex`) practice solutions print comes from a function in this file.
The mbarrier rules follow the PTX ISA. A phase ends when pending == 0 and tx == 0. The barrier then re-arms itself.
try_wait.parity(P) is true when the current phase bit differs from P.
Hardware values (B300: 148 SMs, register file of 65536 registers of 32 bits, which is 256 KiB per SM,
and 227 KiB of shared memory per CTA with opt-in) come from Chapter 8 and Chapter 1; GPU execution counterparts live in `labs/ch07_tma_pipeline_cute_b300.py`.
"""
from __future__ import annotations

import math

# 1 KiB = 1024 bytes (binary prefix, used for capacities).
KB = 1024
SMEM_BLOCK_MAX = 227 * KB          # 232,448 bytes (227 KiB)
REGFILE = 65536
B300_SMS = 148                     # SM count of the B300 (chapter 1, measured)
MIB = 1024 * 1024                  # 1 MiB in bytes (binary prefix, for sizes)

# Measured CuTe Python copy rates of the STAGES sweep of Chapter 8, section 13 (labs/ch07_tma_pipeline_cute_b300.log, read+write, median), in GB/s (SI, 10^9 B/s).
COPY_RATES_GBS = {1: 2056.5, 2: 3088.6, 4: 4181.8, 8: 5020.1}


# ------------------------------------------------------------------ Practice 1: cp.async wait_group arithmetic
def guaranteed_complete(committed: int, wait_n: int) -> int:
    """Number of groups guaranteed complete right after wait_group N: committed - N. The result is 0 if that is negative."""
    return max(0, committed - wait_n)


def multistage_tile_ready(k: int, stages: int, wait_n: int, wait_before_commit: bool) -> bool:
    """Is tile k guaranteed complete right after the wait, at iteration k of an S-stage cp.async loop?

    The prologue loads tiles 0 to S - 2 and commits them as groups 1 to S - 1.
    Iteration k issues and commits tile k + S - 1. The commit happens even when the tile is empty.
    wait_before_commit = True means the order is wait, then issue and commit.
    wait_before_commit = False means the order is issue and commit, then wait.
    Tile t is in group t + 1.
    """
    committed = (stages - 1) + k + (0 if wait_before_commit else 1)
    return guaranteed_complete(committed, wait_n) >= k + 1


def safe_wait_n(stages: int, wait_before_commit: bool) -> int:
    """Largest N that guarantees tile k at every k. This is the value with the most overlap that is still safe."""
    best = -1
    for n in range(0, stages + 1):
        if all(multistage_tile_ready(k, stages, n, wait_before_commit) for k in range(0, 64)):
            best = n
    return best


# ------------------------------------------------------------------ Practice 2: tensor map size and checks
def tensor_map_strides(dims_inner_first, elem_bytes):
    """globalStrides: the byte stride of dimensions 1 to rank - 1. Dimension 0 is implied and has no stride entry.

    Each stride is the previous stride times the previous dimension size.
    """
    out, acc = [], dims_inner_first[0] * elem_bytes
    for d in dims_inner_first[1:]:
        out.append(acc)
        acc *= d
    return out


def tensor_map_violations(dims_inner_first, elem_bytes, box, swizzle_bytes=128):
    """Check the rules from the Chapter 8 TMA constraint table (§4.1) and return the list of violations."""
    v = []
    for i, s in enumerate(tensor_map_strides(dims_inner_first, elem_bytes), start=1):
        if s % 16:
            v.append(f"globalStrides[{i - 1}]={s} is not a multiple of 16")
    for i, b in enumerate(box):
        if b < 1 or b > 256:
            v.append(f"boxDim[{i}]={b} must be in 1..256")
    inner = box[0] * elem_bytes
    if inner % 16:
        v.append(f"boxDim[0]*elem={inner} is not a multiple of 16")
    if swizzle_bytes and inner > swizzle_bytes:
        v.append(f"inner box {inner} B exceeds swizzle span {swizzle_bytes} B")
    return v


def box_bytes(box, elem_bytes) -> int:
    """Bytes in one box: the product of the box dimensions times the element size."""
    n = elem_bytes
    for b in box:
        n *= b
    return n


def pad_inner_to_16B(inner_elems: int, elem_bytes: int) -> int:
    """Round the leading dimension up to the smallest element count that is a multiple of 16 bytes."""
    unit = max(1, 16 // math.gcd(16, elem_bytes))
    return -(-inner_elems // unit) * unit


# ------------------------------------------------------------------ Practice 3: mbarrier tracker
class MBarrier:
    """Model of an mbarrier that follows the PTX rules. It tracks expected, pending, tx and phase."""

    def __init__(self, count: int):
        self.expected = self.pending = count
        self.tx = 0
        self.phase = 0

    def _maybe_complete(self):
        """End the phase when both the pending arrivals and the tx-count reach 0. Then re-arm the barrier."""
        if self.pending == 0 and self.tx == 0:
            self.phase += 1
            self.pending = self.expected

    def arrive(self):
        """One thread arrives at the barrier."""
        self.pending -= 1
        self._maybe_complete()

    def arrive_expect_tx(self, nbytes: int):
        """One arrival that also adds nbytes of expected transaction bytes to the tx-count."""
        self.tx += nbytes
        self.pending -= 1
        self._maybe_complete()

    def complete_tx(self, nbytes: int):
        """A transfer of nbytes completes. The tx-count goes down by nbytes."""
        self.tx -= nbytes
        self._maybe_complete()

    def try_wait_parity(self, parity: int) -> bool:
        """True when the current phase bit differs from parity, which means the wait for that phase is over."""
        return (self.phase & 1) != parity

    def state(self):
        """Current (pending, tx, phase bit) tuple."""
        return (self.pending, self.tx, self.phase & 1)


def mbarrier_trace(init_count, events):
    """Run the events on an mbarrier and record the state after each event.

    events is a list of ("expect_tx", n), ("arrive",), or ("complete_tx", n).
    The result has one row for the start and one row per event: (state, try_wait(0)).
    """
    b = MBarrier(init_count)
    rows = [(b.state(), b.try_wait_parity(0))]
    for e in events:
        getattr(b, {"expect_tx": "arrive_expect_tx"}.get(e[0], e[0]))(*e[1:])
        rows.append((b.state(), b.try_wait_parity(0)))
    return rows


def full_barrier_two_iterations(expect_bytes: int, a_bytes=8192, b_bytes=8192):
    """Use the same full barrier for two iterations. Tiles A and B each complete with complete_tx.

    The consumer checks parity p each time data arrives. Once the check passes, it reads only the bytes that
    arrived up to that point. Bytes that arrive after the pass still update the barrier, but late.
    The result is (per iteration: (bytes the consumer read, passed or not), final barrier state).
    A correct run gives (a + b, True) twice.
    """
    bar = MBarrier(1)
    seen = []
    for it in range(2):
        parity = it & 1
        bar.arrive_expect_tx(expect_bytes)
        got, passed = 0, bar.try_wait_parity(parity)
        for nb in (a_bytes, b_bytes):
            if not passed:
                got += nb
            bar.complete_tx(nb)
            if not passed and bar.try_wait_parity(parity):
                passed = True
        seen.append((got, passed))
    return seen, bar.state()


# ------------------------------------------------------------------ Practice 4: producer and consumer protocol simulation
class _Ring:
    """A ring of S stages. Each stage has one full barrier and one empty barrier.

    The producer and the consumer each keep their own (index, phase) pair.
    """

    def __init__(self, stages):
        self.S = stages
        self.full = [MBarrier(1) for _ in range(stages)]
        self.empty = [MBarrier(1) for _ in range(stages)]
        self.filled = [False] * stages

    def run(self, ntiles, pph, cph, consumer_first=False, max_steps=10_000):
        """Run one output tile (ntiles K tiles). Start from PipelineState {0, pph} and {0, cph}.

        Returns ("ok", n), ("deadlock", produced, consumed), or ("race", consumed).
        """
        S = self.S
        pi = ci = produced = consumed = 0

        def producer():
            nonlocal pi, pph, produced
            if produced < ntiles and self.empty[pi].try_wait_parity(pph):      # producer_acquire
                self.full[pi].arrive_expect_tx(1)
                self.full[pi].complete_tx(1)                                   # the TMA load completes the transfer
                self.filled[pi] = True
                produced += 1
                pi += 1
                if pi == S:
                    pi, pph = 0, pph ^ 1
                return True
            return False

        def consumer():
            nonlocal ci, cph, consumed
            if consumed < ntiles and self.full[ci].try_wait_parity(cph):       # consumer_wait
                if not self.filled[ci]:
                    return "race"
                self.filled[ci] = False
                self.empty[ci].arrive()                                        # consumer_release
                consumed += 1
                ci += 1
                if ci == S:
                    ci, cph = 0, cph ^ 1
                return True
            return False

        order = (consumer, producer) if consumer_first else (producer, consumer)
        for _ in range(max_steps):
            if consumed == ntiles:
                return ("ok", consumed)
            moved = False
            for fn in order:
                r = fn()
                if r == "race":
                    return ("race", consumed)
                moved = moved or bool(r)
            if not moved:
                return ("deadlock", produced, consumed)
        raise RuntimeError("no termination")


def simulate_protocol(stages, ntiles, prod_start_phase=1, cons_start_phase=0, consumer_first=False):
    """Run the producer and consumer on a fresh ring and return the outcome."""
    return _Ring(stages).run(ntiles, prod_start_phase, cons_start_phase, consumer_first)


def parity_table(stages, n):
    """For each iteration k, return (stage, consumer full parity, producer empty parity)."""
    return [(k % stages, (k // stages) & 1, ((k // stages) & 1) ^ 1) for k in range(n)]


def persistent_state_reset_outcome(stages, k_tiles, out_tiles):
    """What happens when PipelineState is reset to {0, 1} and {0, 0} for each output tile. This is a bug.

    The result is compared with the correct path, where the state carries over from one output tile to the next.
    """
    ring, done, reset = _Ring(stages), 0, ("ok", k_tiles * out_tiles)
    for _ in range(out_tiles):
        r = ring.run(k_tiles, 1, 0)
        if r[0] != "ok":
            reset = (r[0], done + r[-1]) if r[0] == "race" else (r[0], done + r[1], done + r[2])
            break
        done += k_tiles
    return dict(continuous=simulate_protocol(stages, k_tiles * out_tiles), reset=reset)


# ------------------------------------------------------------------ Practice 5: stage count and shared-memory budget
def stage_smem_bytes(bm, bn, bk, elem_bytes=2):
    """Bytes of one pipeline stage: the A tile (bm x bk) plus the B tile (bn x bk), each element elem_bytes wide."""
    return (bm * bk + bn * bk) * elem_bytes


def max_stages_by_smem(stage_bytes, epilogue_bytes=0, budget=SMEM_BLOCK_MAX):
    """Number of whole stages that fit in the budget after the epilogue buffers take their share (rounded down)."""
    return (budget - epilogue_bytes) // stage_bytes


def s_min(t_load, t_mma, t_xfer=0):
    """Smallest number of stages that keeps the tensor core busy.

    The stages must cover the load time plus the MMA time, measured in units of the slower of MMA and transfer.
    """
    return math.ceil((t_load + t_mma) / max(t_mma, t_xfer))


def pipeline_time(n, s, t_load, t_mma, t_xfer=0):
    """Total time of n tiles with s stages, from the recurrence in Chapter 8, section 6.1. The producer issue is free.

    The total time is the end of the last MMA.
    """
    start, arrive, mma_done = [0] * n, [0] * n, [0] * n
    for k in range(n):
        prev_start = start[k - 1] if k else 0
        free = mma_done[k - s] if k >= s else 0
        start[k] = max(prev_start, free)
        arrive[k] = max(start[k] + t_load, (arrive[k - 1] + t_xfer) if k else 0)
        mma_start = max(arrive[k], mma_done[k - 1] if k else 0)
        mma_done[k] = mma_start + t_mma
    return mma_done[-1]


def tensor_core_utilization(n, s, t_load, t_mma, t_xfer=0):
    """Share of the total time that the tensor core is busy: n * t_mma divided by the total time."""
    return n * t_mma / pipeline_time(n, s, t_load, t_mma, t_xfer)


# ------------------------------------------------------------------ Practice 6: setmaxnreg register budget
def reg_total(producer_threads, producer_regs, consumer_threads, consumer_regs):
    """Total registers used by the producer and the consumer threads together."""
    return producer_threads * producer_regs + consumer_threads * consumer_regs


def max_consumer_regs(producer_regs, consumer_wgs, producer_wgs=1):
    """Largest setmaxnreg value for the consumers (a multiple of 8, at most 256).

    Steps: the producer gets producer_regs per thread (128 threads per warpgroup).
    The rest of the register file is shared by the consumer warpgroups (128 threads each).
    Round down to a multiple of 8.
    """
    left = REGFILE - producer_wgs * 128 * producer_regs
    per = left // (consumer_wgs * 128)
    return min(256, per - per % 8)


def accum_regs_per_thread(bm, bn, consumer_wgs, acc_bytes=4):
    """32-bit registers per thread for the FP32 accumulator, when the consumer warpgroups split the tile evenly.

    Steps: total bytes of the tile accumulator, divided by 4 (bytes per register), divided by the consumer threads.
    """
    return bm * bn * acc_bytes // 4 // (consumer_wgs * 128)


def uniform_regs_per_thread(total_threads):
    """Registers per thread when every thread gets the same count. The count is rounded down to a multiple of 8."""
    per = REGFILE // total_threads
    return per - per % 8


# ------------------------------------------------------------------ Practice 7: persistent grid and cluster
def tiles_and_waves(m, n, bm, bn, num_sms):
    """Number of tiles, number of waves, and the fraction of all SM slots that are used across the waves.

    Waves = tiles divided by SMs, rounded up. The fraction is tiles / (waves x SMs).
    """
    tiles = math.ceil(m / bm) * math.ceil(n / bn)
    waves = math.ceil(tiles / num_sms)
    return tiles, waves, tiles / (waves * num_sms)


def cluster_empty_count(cluster_x, cluster_y, consumer_wgs):
    """Initial arrival count of the empty barrier under 2D cluster multicast (Chapter 8, section 9).

    With one CTA per cluster, num_consumers is the number of consumer threads (128 per warpgroup), and every consumer thread arrives.
    With more than one CTA per cluster, the count is (cluster_x + cluster_y - 1) times the consumer warpgroups.
    Each warpgroup arrives once.
    """
    if cluster_x * cluster_y == 1:
        return consumer_wgs * 128
    return (cluster_x + cluster_y - 1) * consumer_wgs


def persistent_grid(num_sms, cluster_size):
    """Largest grid that is a multiple of the cluster size and does not exceed the SM count."""
    return num_sms - num_sms % cluster_size


# ------------------------------------------------------------------ Practice 8: copy speed on B300
def copy_bytes(side: int = 8192, elem_bytes: int = 2) -> int:
    """Bytes moved by one copy of a side x side matrix: one read and one write of the whole matrix.

    Steps: the matrix holds side x side elements of elem_bytes each. The copy reads it once and writes it once.
    """
    return 2 * side * side * elem_bytes


def copy_time_us(nbytes: float, rate_gbs: float) -> float:
    """Time in microseconds to move nbytes at rate_gbs GB/s (SI decimal, 1 GB = 10^9 B).

    Steps: bytes divided by (GB/s x 1e9 B/s) gives seconds. Multiply by 1e6 to get microseconds.
    """
    return nbytes / (rate_gbs * 1e9) * 1e6


def per_sm_gbs(rate_gbs: float, sms: int = B300_SMS) -> float:
    """Average rate per SM in GB/s, when all SMs run the copy at the same time."""
    return rate_gbs / sms
