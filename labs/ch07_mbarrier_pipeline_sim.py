#!/usr/bin/env python3
"""
===============================================================================
[Chapter 8 Lab (ch07 semantic ID)] mbarrier phase flip and S-stage circular SMEM buffer simulator
===============================================================================

This file is the CPU companion code of Chapter 8 (Hopper and Blackwell async pipelines: TMA, mbarrier,
warp specialization). It uses only the Python standard library. It needs no NumPy.
It finishes in a few seconds on a host with no GPU.

Learning objectives
--------------------------------
1. Check by hand that an `mbarrier` is an object with four states, not a plain counter.
     - arrival count  (the number of arrivals that init sets)
     - pending count  (arrivals still missing in this phase; each arrive lowers it by 1)
     - tx-count       (bytes that TMA has not written yet; expect_tx raises it, complete_tx lowers it)
     - phase bit      (flips between 0 and 1 when pending == 0 AND tx-count == 0; pending is re-armed)
2. Understand the exact meaning of `try_wait.parity(P)`: "has the phase with parity P already finished?"
   This is `barrier.current_phase != P`. Then you can explain why the producer waits on the empty
   barrier with parity 1 in the first lap. On a fresh barrier, wait(1) passes at once.
3. In a K-stage circular buffer, stage = i % K and parity = (i // K) & 1. The parity flips on each wrap.
   The simulation log checks this. The script also reproduces what happens with a wrong parity:
   a deadlock, or a read of a stage that is not full yet.
4. Sweep the stage count K from 1 to 8. Use Little's law (needed in-flight work = latency / bottleneck time)
   to predict how many stages hide the latency. Then compare the prediction with the simulation.
5. In the appendix, read the CuTe C++ and PTX code of a TMA plus mbarrier producer and consumer, with comments.

How to run
----------
    python3 ch07_mbarrier_pipeline_sim.py

- The script runs all demos and assertions. The last line is `ALL CHECKS PASSED`, and the exit code is 0.
- The `ANNOTATED_CUTE_PTX_SNIPPET` below is a documentation string.
  verified on NVIDIA B300 (cc 10.3), driver 580.178.04, CUDA 13.4 nvcc, torch 2.13.0+cu130, nvidia-cutlass-dsl 4.8.0/4.9.0 (the B300 run record is in the chapter); runnable CuTe Python kernel suite: labs/ch07_tma_pipeline_cute_b300.py.
- This lab does not need torch, triton or cutlass. If they are installed, the script only reports them.
  If they are not, the script prints "GPU path skipped" (see `probe_gpu_stack` below).

What the output means
---------------------
[1] mbarrier unit test: a table of the phase flip rules. Each line shows (action -> pending, tx, phase).
[2] Normal simulator run: the event log (which parity completes the full and empty barriers of stage 0),
    and an ASCII Gantt chart. A `TMA sX` row shows when stage X loads (issue to last byte arrival).
    An `MMA cY` row shows when consumer warp Y computes. A character is a tile id (0-9, a-z). A `.` means idle.
    If the TMA and MMA intervals overlap vertically, loading and computing overlap.
[3] Wrong parity demo: if the producer waits with the wrong parity, the run deadlocks. If a consumer waits
    with the wrong parity, an independent checker catches a read before the stage is full. A wrong tx byte
    count is caught in the same way.
[4] Stage sweep: total time units, throughput and consumer utilization for each K. With a small K, the latency
    is exposed. Throughput saturates near the K that Little's law predicts.

Simulator model (the assumptions are stated here)
-------------------------------------------------
- The time unit is an abstract time unit. It is not a cycle and not a nanosecond.
  The bandwidth, latency and MMA times are teaching values, not B300 measurements.
  The goal is to check the protocol and the shape of the scaling, not the absolute time.
- There is one TMA engine. Its byte bandwidth is limited, so transfers run one after another.
  Its latency is pipelined, so the latencies overlap.
- Each stage has two TMA copies, one for the A tile and one for the B tile. Both call complete_tx on
  the same full barrier. This is the same shape as the real CUTLASS mainloop.
- N consumer warps (or warpgroups) work together on the same tile. For example, two consumer warpgroups
  split M in half. So the arrival count of the empty barrier is N.
- Correctness is checked with independent ground truth (the bytes and tile id that really reached the
  stage), not with the barrier state. If the barrier is implemented wrong, the checker is not fooled.
"""

from __future__ import annotations

import heapq
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# -----------------------------------------------------------------------------
# 0. Check the GPU stack (guarded imports)
# -----------------------------------------------------------------------------
def probe_gpu_stack() -> None:
    """Tell the user if torch, triton or cutlass is importable. If not, report that the GPU path is skipped.

    No check in this lab depends on these imports. The simulator is pure CPU code.
    """
    found = []
    for mod in ("torch", "triton", "cutlass"):
        try:
            __import__(mod)
            found.append(mod)
        except Exception:  # skip broken installs (for example OSError), not only ImportError
            pass
    if found:
        print(f"[env] optional GPU-stack modules importable: {found} "
              "(this lab does not use them; the snippet exists only as a string)")
    else:
        print("[env] torch/triton/cutlass not importable -> GPU path skipped "
              "(verified on B300; see labs/ch07_tma_pipeline_cute_b300.py)")


# -----------------------------------------------------------------------------
# 1. Faithful model of the mbarrier
# -----------------------------------------------------------------------------
class MBarrier:
    """Model of the PTX `mbarrier` (a 64-bit SMEM object). It keeps the phase, arrival and tx meaning.

    Real hardware packs {phase, pending arrivals, expected arrivals, tx-count} into 64 bits.
    Here the fields are unpacked, but the transition rules match the PTX ISA:

      init(count)            : pending = count, expected = count, tx = 0, phase = 0
      arrive()               : pending -= 1
      arrive.expect_tx(B)    : tx += B first, then pending -= 1 (both happen in one atomic step)
      complete_tx(B)         : tx -= B (the hardware does this when TMA writes bytes to SMEM)
      phase completion       : pending == 0 AND tx == 0
        -> phase ^= 1, pending = expected (re-arm). tx is already settled at 0.
      try_wait.parity(P)     : True if phase_bit != P (= "the phase with parity P has finished")

    Note: tx can become negative. If TMA data arrives before expect_tx, complete_tx runs first and tx < 0.
    pending is still > 0, so the phase stays open. When expect_tx later brings tx back to 0, the
    completion condition is met. The order does not matter.
    """

    def __init__(self, name: str, arrive_count: int) -> None:
        assert arrive_count >= 1
        self.name = name
        self.expected = arrive_count
        self.pending = arrive_count
        self.tx = 0
        self.phase = 0
        # (cycle, parity of the phase that just completed). The k-th completion must have parity k & 1.
        self.completions: List[Tuple[int, int]] = []

    # -- Internal: completion check ---------------------------------------
    def _maybe_flip(self, now: int) -> bool:
        if self.pending == 0 and self.tx == 0:
            self.completions.append((now, self.phase))
            self.phase ^= 1            # toggle the phase bit
            self.pending = self.expected  # re-arm: get ready for the arrivals of the next phase
            return True
        return False

    # -- Operations that match the PTX instructions ----------------------------
    def arrive(self, now: int = 0) -> bool:
        assert self.pending > 0, f"{self.name}: arrive on already-complete phase (pending==0)"
        self.pending -= 1
        return self._maybe_flip(now)

    def arrive_expect_tx(self, nbytes: int, now: int = 0) -> bool:
        self.tx += nbytes          # expect_tx comes first (inside the same atomic operation)
        return self.arrive(now)    # then arrive

    def complete_tx(self, nbytes: int, now: int = 0) -> bool:
        self.tx -= nbytes          # the TMA `.mbarrier::complete_tx::bytes` qualifier
        return self._maybe_flip(now)

    def try_wait_parity(self, parity: int) -> bool:
        """True if the phase with parity P has completed. (It has completed when the current phase bit differs from P.)"""
        return self.phase != parity

    def state(self) -> str:
        return f"pending={self.pending}/{self.expected} tx={self.tx:+d} phase={self.phase}"


# -----------------------------------------------------------------------------
# 2. Exceptions: protocol violation and deadlock
# -----------------------------------------------------------------------------
class ProtocolViolation(AssertionError):
    """Violation found by the independent ground-truth checker (for example, a read before full, or an overwrite before release)."""


class Deadlock(RuntimeError):
    """Every agent waits on a barrier, and no future event (TMA arrival or MMA end) is left."""


# -----------------------------------------------------------------------------
# 3. Simulation parameters and results
# -----------------------------------------------------------------------------
@dataclass
class SimParams:
    stages: int = 4               # K: number of stages in the circular buffer
    consumers: int = 2            # N: number of consumer (MMA) warps. Also the arrival count of the empty barrier
    tiles: int = 16               # T: total number of K tiles to process
    tile_bytes: int = 32768       # A + B bytes of one stage (two 128x64 fp16 tiles = 2 * 16 KiB)
    bw_bytes_per_cycle: int = 128  # serial bandwidth of the TMA engine, in bytes per cycle (teaching value)
    latency: int = 600            # round-trip latency from DRAM to SMEM, in cycles (pipelined; teaching value)
    mma_cycles: int = 300         # cycles that one consumer takes to compute one tile (teaching value)
    mma_skew: int = 7             # extra cycles per consumer index (fixed jitter). A slow warp delays the empty barrier
    issue_cycles: int = 2         # cycles that the producer thread spends to issue two TMA copies
    # --- Injected bugs (for the demos) ---
    producer_parity_bug: bool = False   # wait on empty with (wrap&1) instead of (wrap&1)^1
    consumer_parity_bug: bool = False   # wait on full with (wrap&1)^1 instead of (wrap&1)
    tx_bytes_delta: int = 0             # how far expect_tx differs from the real byte count (+ too large, - too small)


@dataclass
class SimResult:
    params: SimParams
    total_cycles: int
    produced: int
    consumed: List[int]
    gantt_tma: Dict[int, List[Tuple[int, int, int]]]   # stage -> [(t0, t1, tile)]
    gantt_mma: Dict[int, List[Tuple[int, int, int]]]   # consumer -> [(t0, t1, tile)]
    events: List[Tuple[int, str]]
    full: List[MBarrier]
    empty: List[MBarrier]
    consumer_busy: List[int] = field(default_factory=list)
    producer_stall: int = 0


# -----------------------------------------------------------------------------
# 4. Discrete event (cycle stepping) simulator
# -----------------------------------------------------------------------------
class PipelineSim:
    """One producer and N consumers, with a K-stage circular buffer. It uses full[] and empty[] mbarriers.

    Protocol (the same role split as CUTLASS PipelineTmaAsync):

      producer (TMA warp, one thread issues):
        for i in tiles:
            s, wrap = i % K, i // K
            wait(empty[s], parity = (wrap & 1) ^ 1)    # first lap (wrap=0) uses parity 1, so it passes at once
            full[s].arrive_expect_tx(tile_bytes)       # arrival count = 1
            TMA(A) , TMA(B) -> each one signals completion with full[s].complete_tx(bytes_part)

      consumer c (MMA warp):
        for i in tiles:
            s, wrap = i % K, i // K
            wait(full[s], parity = wrap & 1)           # first lap uses parity 0, so it waits for the TMA copies
            MMA(stage s)
            empty[s].arrive()                          # arrival count = N: all consumers must release before reuse

    Why the producer uses ^1: right after init, the empty barrier has phase 0 and has never completed.
    To say "all stages start empty" without an arrive on the barrier, the producer treats a virtual
    earlier phase (parity 1) as already finished. So it passes at once.
    On a fresh barrier, try_wait(parity=1) returns True, because phase (0) != 1.
    """

    def __init__(self, p: SimParams) -> None:
        self.p = p
        K, N = p.stages, p.consumers
        self.full = [MBarrier(f"full[{s}]", 1) for s in range(K)]
        self.empty = [MBarrier(f"empty[{s}]", N) for s in range(K)]
        # ---- Ground truth (tracks the real SMEM content, independent of the barrier) ----
        self.stage_tile: List[Optional[int]] = [None] * K   # tile id that is (or will be) in each stage
        self.landed: List[int] = [0] * K                    # bytes that have really arrived
        self.released: List[int] = [0] * K                  # number of consumers that finished this tile and released it
        # ---- Event queue: (arrival time, seq, stage, bytes, tile) ----
        self.tma_q: List[Tuple[int, int, int, int, int]] = []
        self.seq = 0
        self.engine_free = 0
        # ---- Result records ----
        self.gantt_tma: Dict[int, List[Tuple[int, int, int]]] = {s: [] for s in range(K)}
        self.gantt_mma: Dict[int, List[Tuple[int, int, int]]] = {c: [] for c in range(N)}
        self.events: List[Tuple[int, str]] = []
        # ---- Agent state ----
        self.prod_i = 0
        self.prod_busy_until = 0
        self.prod_stall = 0
        self.cons_i = [0] * N
        self.cons_busy_until = [0] * N          # if this is later than now, the MMA is still computing
        self.cons_reading = [False] * N
        self.cons_busy_cycles = [0] * N
        self.consumed = [0] * N

    # -- Log ------------------------------------------------------------------
    def log(self, now: int, msg: str) -> None:
        self.events.append((now, msg))

    # -- TMA arrival handling -----------------------------------------------------
    def _deliver(self, now: int) -> bool:
        progressed = False
        while self.tma_q and self.tma_q[0][0] <= now:
            t, _, s, nbytes, tile = heapq.heappop(self.tma_q)
            self.landed[s] += nbytes                       # ground truth: the bytes are really written to SMEM
            flipped = self.full[s].complete_tx(nbytes, now)  # the hardware updates the mbarrier
            self.log(now, f"TMA bytes land  stage={s} tile={tile} +{nbytes}B "
                          f"-> {self.full[s].name} {self.full[s].state()}"
                          + ("  ** PHASE FLIP **" if flipped else ""))
            progressed = True
        return progressed

    # -- One producer step ----------------------------------------------------------
    def _producer_step(self, now: int) -> Tuple[bool, bool]:
        """returns (progressed, busy)"""
        p = self.p
        if self.prod_i >= p.tiles:
            return False, False
        if now < self.prod_busy_until:
            return False, True
        i = self.prod_i
        s, wrap = i % p.stages, i // p.stages
        parity = (wrap & 1) if p.producer_parity_bug else ((wrap & 1) ^ 1)
        if not self.empty[s].try_wait_parity(parity):
            self.prod_stall += 1
            return False, False
        # ---- empty passed: may the stage be overwritten? (independent checker) ----
        if self.stage_tile[s] is not None and self.released[s] != p.consumers:
            raise ProtocolViolation(
                f"t={now}: producer overwrites stage {s} (tile {self.stage_tile[s]}) "
                f"but only {self.released[s]}/{p.consumers} consumers released it")
        self.stage_tile[s] = i
        self.landed[s] = 0
        self.released[s] = 0
        # ---- arrive.expect_tx (plus two TMA copies) ----
        expect = p.tile_bytes + p.tx_bytes_delta
        flipped = self.full[s].arrive_expect_tx(expect, now)
        self.log(now, f"producer issue  tile={i} -> stage={s} wrap={wrap} waited empty parity={parity}; "
                      f"expect_tx({expect}) -> {self.full[s].name} {self.full[s].state()}"
                      + ("  ** PHASE FLIP **" if flipped else ""))
        start = max(now, self.engine_free)
        t_first = start
        half = p.tile_bytes // 2
        for part in (0, 1):                  # A tile, B tile
            xfer = math.ceil(half / p.bw_bytes_per_cycle)
            arrive_t = start + xfer + p.latency
            self.seq += 1
            heapq.heappush(self.tma_q, (arrive_t, self.seq, s, half, i))
            start += xfer                    # the engine is serial, but the latencies overlap
        self.engine_free = start
        self.gantt_tma[s].append((t_first, arrive_t, i))
        self.prod_busy_until = now + p.issue_cycles
        self.prod_i += 1
        return True, True

    # -- One consumer step ----------------------------------------------------------
    def _consumer_step(self, c: int, now: int) -> Tuple[bool, bool]:
        p = self.p
        if self.cons_reading[c]:
            if now < self.cons_busy_until[c]:
                return False, True
            # MMA ends -> checker -> release
            i = self.cons_i[c]
            s = i % p.stages
            if self.stage_tile[s] != i:
                raise ProtocolViolation(
                    f"t={now}: stage {s} was overwritten while consumer {c} still read tile {i}")
            self.released[s] += 1
            flipped = self.empty[s].arrive(now)
            self.log(now, f"consumer {c} done  tile={i} stage={s} -> release; "
                          f"{self.empty[s].name} {self.empty[s].state()}"
                          + ("  ** PHASE FLIP **" if flipped else ""))
            self.cons_reading[c] = False
            self.consumed[c] += 1
            self.cons_i[c] += 1
            return True, False
        if self.cons_i[c] >= p.tiles:
            return False, False
        i = self.cons_i[c]
        s, wrap = i % p.stages, i // p.stages
        parity = ((wrap & 1) ^ 1) if p.consumer_parity_bug else (wrap & 1)
        if not self.full[s].try_wait_parity(parity):
            return False, False
        # ---- full passed: have all bytes of tile i really arrived? (independent checker) ----
        if self.stage_tile[s] != i or self.landed[s] != p.tile_bytes:
            raise ProtocolViolation(
                f"t={now}: consumer {c} reads stage {s} for tile {i} but stage holds tile "
                f"{self.stage_tile[s]} with {self.landed[s]}/{p.tile_bytes} bytes landed "
                f"(waited full parity={parity}, barrier {self.full[s].state()})")
        dur = p.mma_cycles + c * p.mma_skew
        self.cons_busy_until[c] = now + dur
        self.cons_busy_cycles[c] += dur
        self.cons_reading[c] = True
        self.gantt_mma[c].append((now, now + dur, i))
        self.log(now, f"consumer {c} start tile={i} stage={s} wrap={wrap} waited full parity={parity}")
        return True, True

    # -- Main loop ---------------------------------------------------------------
    def run(self, max_cycles: int = 2_000_000) -> SimResult:
        p = self.p
        now = 0
        while True:
            progressed = self._deliver(now)
            busy = False
            pr, bu = self._producer_step(now)
            progressed |= pr
            busy |= bu
            for c in range(p.consumers):
                pr, bu = self._consumer_step(c, now)
                progressed |= pr
                busy |= bu
            done = (self.prod_i >= p.tiles and all(x >= p.tiles for x in self.cons_i)
                    and not self.tma_q and not any(self.cons_reading))
            if done:
                break
            # ---- Deadlock check: no state change in this cycle and no future event ----
            if not progressed and not busy and not self.tma_q:
                raise Deadlock(self._describe_deadlock(now))
            now += 1
            if now > max_cycles:
                raise Deadlock(f"exceeded max_cycles={max_cycles}")
        return SimResult(
            params=p, total_cycles=now, produced=self.prod_i, consumed=list(self.consumed),
            gantt_tma=self.gantt_tma, gantt_mma=self.gantt_mma, events=self.events,
            full=self.full, empty=self.empty, consumer_busy=list(self.cons_busy_cycles),
            producer_stall=self.prod_stall)

    def _describe_deadlock(self, now: int) -> str:
        p = self.p
        lines = [f"DEADLOCK at time unit {now}: no agent can progress and no TMA/MMA event is in flight."]
        if self.prod_i < p.tiles:
            i = self.prod_i
            s, wrap = i % p.stages, i // p.stages
            parity = (wrap & 1) if p.producer_parity_bug else ((wrap & 1) ^ 1)
            lines.append(f"  producer waits empty[{s}] parity={parity} for tile {i}; "
                         f"barrier {self.empty[s].state()} -> try_wait is "
                         f"{self.empty[s].try_wait_parity(parity)}")
        for c in range(p.consumers):
            if self.cons_i[c] < p.tiles:
                i = self.cons_i[c]
                s, wrap = i % p.stages, i // p.stages
                parity = ((wrap & 1) ^ 1) if p.consumer_parity_bug else (wrap & 1)
                lines.append(f"  consumer {c} waits full[{s}] parity={parity} for tile {i}; "
                             f"barrier {self.full[s].state()}")
        return "\n".join(lines)


# -----------------------------------------------------------------------------
# 5. Verification helper (invariants of a normal run)
# -----------------------------------------------------------------------------
def check_invariants(r: SimResult) -> None:
    """Four invariants and the final barrier state, checked after a normal run finishes.

    (a) No stage is read before it is full. The simulator checks at every read and raises an exception.
    (b) No stage is overwritten before it is released. The simulator checks at every issue.
    (c) The phase parity alternates on each wrap. Checked below from the completion log.
    (d) consumed == produced. Checked below.
    """
    p = r.params
    # (d) Every tile was produced, and each consumer consumed exactly T tiles.
    assert r.produced == p.tiles, (r.produced, p.tiles)
    for c, n in enumerate(r.consumed):
        assert n == r.produced, f"consumer {c} consumed {n} != produced {r.produced}"
    assert sum(r.consumed) == p.consumers * p.tiles

    for s in range(p.stages):
        # stage s handles tiles s, s+K, s+2K, ... so its completion count = the number of those tiles
        n_expected = len(range(s, p.tiles, p.stages))
        for bar in (r.full[s], r.empty[s]):
            # the empty barrier completes n_expected times, including the release of the last wrap.
            assert len(bar.completions) == n_expected, (bar.name, len(bar.completions), n_expected)
            # (c) The parity of the k-th completed phase is k & 1, so 0, 1, 0, 1, ...
            for k, (_, parity) in enumerate(bar.completions):
                assert parity == (k & 1), f"{bar.name}: completion #{k} had parity {parity}"
            # The completion count (odd or even) == the current phase bit
            assert bar.phase == (n_expected & 1), (bar.name, bar.phase)
            # At the end, pending is re-armed to expected and tx is 0
            assert bar.pending == bar.expected and bar.tx == 0, (bar.name, bar.state())
        # full always completes before empty (tile k: full completion < empty completion)
        for k in range(n_expected):
            assert r.full[s].completions[k][0] <= r.empty[s].completions[k][0]


# -----------------------------------------------------------------------------
# 6. ASCII Gantt
# -----------------------------------------------------------------------------
_TILE_CH = "0123456789abcdefghijklmnopqrstuvwxyz"


def render_gantt(r: SimResult, width: int = 96) -> str:
    """Draw the TMA rows (one per stage) and the MMA rows (one per consumer) on the same time axis."""
    p = r.params
    cpc = max(1, math.ceil(r.total_cycles / width))     # cycles per char
    ncol = math.ceil(r.total_cycles / cpc)

    def row(intervals: List[Tuple[int, int, int]]) -> str:
        line = ["."] * ncol
        for t0, t1, tile in intervals:
            for col in range(t0 // cpc, min(ncol, max(t0 // cpc + 1, math.ceil(t1 / cpc)))):
                line[col] = _TILE_CH[tile % len(_TILE_CH)]
        return "".join(line)

    out = [f"[ASCII Gantt]  K={p.stages} stages, N={p.consumers} consumers, T={p.tiles} tiles, "
           f"1 char = {cpc} time units, total {r.total_cycles} time units"]
    for s in range(p.stages):
        out.append(f"  TMA s{s} |{row(r.gantt_tma[s])}|")
    for c in range(p.consumers):
        out.append(f"  MMA c{c} |{row(r.gantt_mma[c])}|")
    axis = "".join("|" if (k * cpc) % (cpc * 10) == 0 else " " for k in range(ncol))
    out.append(f"         {axis}  (| every {cpc * 10} time units)")
    return "\n".join(out)


# -----------------------------------------------------------------------------
# 7. Demo 1: mbarrier unit test
# -----------------------------------------------------------------------------
def demo_mbarrier_unit() -> None:
    print("\n" + "=" * 78)
    print("[1] mbarrier model unit test: arrival / expect_tx / phase flip / try_wait parity")
    print("=" * 78)

    # --- (1) Plain arrive: count=3 ---
    b = MBarrier("b3", 3)
    print(f"init(3)            -> {b.state()}")
    assert not b.arrive() and b.pending == 2
    assert not b.arrive() and b.pending == 1
    print(f"arrive x2          -> {b.state()}")
    assert b.arrive(), "the phase must flip on the third arrive"
    print(f"arrive (3rd)       -> {b.state()}   <- flip, pending re-armed to 3")
    assert b.phase == 1 and b.pending == 3 and b.completions == [(0, 0)]

    # --- (2) Truth table of try_wait.parity ---
    b = MBarrier("fresh", 1)
    print("\ntry_wait.parity truth table (fresh barrier: phase=0, never completed)")
    print(f"  wait(parity=0) -> {b.try_wait_parity(0)}   (phase 0 is not finished yet, so the wait blocks)")
    print(f"  wait(parity=1) -> {b.try_wait_parity(1)}    (the virtual earlier phase 1 counts as finished, so it passes at once)")
    assert b.try_wait_parity(0) is False and b.try_wait_parity(1) is True
    b.arrive()  # the first phase completes -> phase bit = 1
    print("  [after arrive, phase 0 completed]")
    print(f"  wait(parity=0) -> {b.try_wait_parity(0)}    (phase 0 completion confirmed)")
    print(f"  wait(parity=1) -> {b.try_wait_parity(1)}   (phase 1 is still in progress, so the wait blocks)")
    assert b.try_wait_parity(0) is True and b.try_wait_parity(1) is False

    # --- (3) expect_tx: an arrive alone does not close the phase ---
    b = MBarrier("full", 1)
    flipped = b.arrive_expect_tx(4096)
    print(f"\narrive.expect_tx(4096) -> {b.state()}  flip={flipped}  (pending=0 but tx>0, so it does not close)")
    assert not flipped and b.pending == 0 and b.tx == 4096 and b.phase == 0
    assert not b.complete_tx(1024) and b.tx == 3072
    assert not b.complete_tx(2048) and b.tx == 1024
    assert b.complete_tx(1024), "the phase flips when tx reaches 0"
    print(f"complete_tx(1K+2K+1K)   -> {b.state()}  (flip on the last byte, pending re-armed)")
    assert b.phase == 1 and b.tx == 0 and b.pending == 1

    # --- (4) Data arrives before expect_tx: tx is negative ---
    b = MBarrier("early", 1)
    assert not b.complete_tx(4096) and b.tx == -4096
    print(f"\ncomplete_tx(4096) *before* expect_tx -> {b.state()}  (negative tx is allowed, no flip)")
    assert b.arrive_expect_tx(4096), "expect_tx brings tx back to 0, so the phase flips in the same operation"
    print(f"arrive.expect_tx(4096)               -> {b.state()}  (settled in any order)")
    assert b.phase == 1

    # --- (5) An extra arrive is a protocol bug ---
    b = MBarrier("x", 1)
    b.arrive_expect_tx(8)           # pending=0, tx=8: the phase is still open, but it cannot take another arrive
    try:
        b.arrive()
        raise SystemExit("extra arrive should have been rejected")
    except AssertionError as e:
        print(f"\nextra arrive on a pending==0 phase -> rejected ({e})")
    print("[1] OK")


# -----------------------------------------------------------------------------
# 8. Demo 2: normal run + log + Gantt
# -----------------------------------------------------------------------------
def demo_normal_run() -> SimResult:
    print("\n" + "=" * 78)
    print("[2] Normal run of the K-stage circular buffer (1 producer TMA warp + N consumer MMA warps)")
    print("=" * 78)
    p = SimParams(stages=3, consumers=2, tiles=9)
    r = PipelineSim(p).run()
    check_invariants(r)

    print(f"stage = i % K, parity = (i // K) & 1 :  K={p.stages}")
    print("  tile i : " + " ".join(f"{i:2d}" for i in range(p.tiles)))
    print("  stage  : " + " ".join(f"{i % p.stages:2d}" for i in range(p.tiles)))
    print("  wrap   : " + " ".join(f"{i // p.stages:2d}" for i in range(p.tiles)))
    print("  full-wait parity (consumer)  : " + " ".join(f"{(i // p.stages) & 1:2d}" for i in range(p.tiles)))
    print("  empty-wait parity (producer) : " + " ".join(f"{((i // p.stages) & 1) ^ 1:2d}" for i in range(p.tiles)))

    print("\nEvents on stage 0 (only the full[0] and empty[0] phase flips, excerpt):")
    for t, msg in r.events:
        if ("stage=0" in msg or "stage 0" in msg) and ("FLIP" in msg or "issue" in msg):
            print(f"  t={t:5d}  {msg}")
    print("\nfull[0].completions  (time unit, parity) :", r.full[0].completions)
    print("empty[0].completions (time unit, parity) :", r.empty[0].completions)

    print("\n" + render_gantt(r))
    print(f"\nproduced={r.produced}  consumed per consumer={r.consumed}  "
          f"(total consumed {sum(r.consumed)} = N*T = {p.consumers * p.tiles})")
    print("Invariants checked: no read before full / no overwrite before release / alternating parity / consumed==produced  -> OK")

    # With K=1 there must be no overlap: the TMA and MMA intervals do not overlap in time.
    r1 = PipelineSim(SimParams(stages=1, consumers=2, tiles=6)).run()
    check_invariants(r1)
    tma = [(a, b) for a, b, _ in r1.gantt_tma[0]]
    mma = [(a, b) for c in r1.gantt_mma for a, b, _ in r1.gantt_mma[c]]
    overlap = any(a0 < b1 and a1 < b0 for a0, b0 in tma for a1, b1 in mma)
    assert not overlap, "K=1: load and compute use the same stage, so they cannot overlap"
    # With K=3 there must be overlap.
    tma3 = [(a, b) for s in r.gantt_tma for a, b, _ in r.gantt_tma[s]]
    mma3 = [(a, b) for c in r.gantt_mma for a, b, _ in r.gantt_mma[c]]
    assert any(a0 < b1 and a1 < b0 for a0, b0 in tma3 for a1, b1 in mma3), "K=3: there must be overlap"
    print("K=1 has no load/compute overlap, K=3 has overlap -> OK")
    print("[2] OK")
    return r


# -----------------------------------------------------------------------------
# 9. Demo 3: wrong parity / wrong tx byte count
# -----------------------------------------------------------------------------
def demo_wrong_parity() -> None:
    print("\n" + "=" * 78)
    print("[3] Wrong parity / wrong tx byte count -> which symptoms appear")
    print("=" * 78)

    # (a) Producer waits on empty with parity (wrap&1). The first wait(0) blocks forever.
    try:
        PipelineSim(SimParams(stages=3, tiles=9, producer_parity_bug=True)).run()
        raise SystemExit("expected deadlock (producer parity bug)")
    except Deadlock as e:
        print("(a) Producer waits on empty[s] with parity=(wrap&1) (the correct value is ^1):")
        print("    " + str(e).replace("\n", "\n    "))
        print("    -> Nobody arrives on empty[0], yet the producer waits for phase 0 to finish. "
              "The consumer cannot move because full never arrives. The circular wait is a deadlock.")

    # (b) Consumer waits on full with parity (wrap&1)^1. On a fresh barrier, wait(1) passes at once.
    try:
        PipelineSim(SimParams(stages=3, tiles=9, consumer_parity_bug=True)).run()
        raise SystemExit("expected protocol violation (consumer parity bug)")
    except ProtocolViolation as e:
        print("\n(b) Consumer waits on full[s] with parity=(wrap&1)^1 (the correct value is wrap&1):")
        print(f"    ProtocolViolation: {e}")
        print("    -> On a fresh barrier, wait(parity=1) is True at once. The MMA reads garbage before the data arrives.")
        print("       (On a real GPU there is no exception. The result is silently wrong, or wrong only sometimes, depending on timing.)")

    # (c) expect_tx is too small -> tx reaches 0 as soon as the first TMA (A tile) arrives, so the phase flips early.
    try:
        PipelineSim(SimParams(stages=3, tiles=9, tx_bytes_delta=-16384)).run()
        raise SystemExit("expected protocol violation (tx too small)")
    except ProtocolViolation as e:
        print("\n(c) expect_tx(tile_bytes - 16384): tx==0 when only the A tile arrives -> early phase completion:")
        print(f"    ProtocolViolation: {e}")

    # (d) expect_tx is too large -> tx never reaches 0 -> deadlock.
    try:
        PipelineSim(SimParams(stages=3, tiles=9, tx_bytes_delta=+128)).run()
        raise SystemExit("expected deadlock (tx too large)")
    except Deadlock as e:
        print("\n(d) expect_tx(tile_bytes + 128): waits for 128 B that never arrive:")
        print("    " + str(e).replace("\n", "\n    "))
    print("[3] OK  (every bug shows up as a deadlock or a checker violation)")


# -----------------------------------------------------------------------------
# 10. Demo 4: stage count sweep
# -----------------------------------------------------------------------------
def predicted_knee(p: SimParams) -> int:
    """Predicted number of stages from Little's law.

    - Bottleneck time b = max(TMA engine time per tile, MMA time per tile). In steady state,
      one tile finishes every b cycles.
    - Total time that one stage is occupied ~ (TMA engine transfer + latency) + MMA (the slowest consumer).
    - Needed stage count = ceil(occupancy time / b).
    """
    xfer = 2 * math.ceil((p.tile_bytes // 2) / p.bw_bytes_per_cycle)
    mma = p.mma_cycles + (p.consumers - 1) * p.mma_skew
    bottleneck = max(xfer, mma)
    occupancy = xfer + p.latency + mma
    return math.ceil(occupancy / bottleneck)


def demo_stage_sweep() -> None:
    print("\n" + "=" * 78)
    print("[4] Sweep of the stage count K: how many stages are needed to hide the latency")
    print("=" * 78)
    base = SimParams(tiles=64, consumers=2)
    xfer = 2 * math.ceil((base.tile_bytes // 2) / base.bw_bytes_per_cycle)
    print(f"Parameters (teaching values): tile={base.tile_bytes}B, TMA {base.bw_bytes_per_cycle} B per time unit -> {xfer} time units/tile, "
          f"latency={base.latency}, MMA={base.mma_cycles}+{base.mma_skew}*c time units/tile, T={base.tiles}")
    results = {}
    print(f"{'K':>2} {'time units':>10} {'tiles/1000 units':>16} {'MMA util':>9} {'prod stall':>11}  smem(KiB)")
    for K in range(1, 9):
        r = PipelineSim(SimParams(**{**base.__dict__, "stages": K})).run()
        check_invariants(r)
        results[K] = r
        util = sum(r.consumer_busy) / (base.consumers * r.total_cycles)
        thr = 1000.0 * base.tiles / r.total_cycles
        print(f"{K:>2} {r.total_cycles:>10} {thr:>16.2f} {util:>8.1%} {r.producer_stall:>11}  "
              f"{K * base.tile_bytes // 1024:>6}")
    cyc = {K: results[K].total_cycles for K in results}
    best = min(cyc.values())
    knee = min(K for K in cyc if cyc[K] <= best * 1.02)
    pred = predicted_knee(base)
    print(f"\nSimulated knee (smallest K within 2% of the best) = {knee},  Little prediction = {pred}")
    ideal = base.tiles * max(base.mma_cycles + (base.consumers - 1) * base.mma_skew, xfer)
    print(f"Ideal lower bound (without the prologue) ~ {ideal} time units,  best = {best} time units")

    # ---- Expected ordering (monotonic checks) ----
    assert all(cyc[K + 1] <= cyc[K] for K in range(1, 8)), "more stages must not make it slower (non-increasing)"
    assert cyc[1] > cyc[2] > cyc[3], "with a small K, each added stage must help (less exposed latency)"
    assert cyc[1] > 1.5 * best, "K=1 exposes all the latency, so it must be much slower than the best"
    assert abs(knee - pred) <= 1, f"Little prediction ({pred}) and simulated knee ({knee}) must agree within +-1"
    assert cyc[8] >= best * 0.999 and cyc[8] <= best * 1.01, "after the knee the throughput saturates (more stages give no gain)"
    # After saturation, more stages only waste SMEM. So choose the smallest K that is enough.
    print("Monotonic / saturation / Little prediction agree -> OK.   Lesson: SMEM (= K*tile) trades against occupancy, so stop at the knee.")

    # Gantt: compare K=1 with the knee by eye
    small = PipelineSim(SimParams(stages=1, consumers=2, tiles=6)).run()
    print("\n" + render_gantt(small, width=80))
    good = PipelineSim(SimParams(stages=knee, consumers=2, tiles=12)).run()
    print("\n" + render_gantt(good, width=80))
    print("[4] OK")


# -----------------------------------------------------------------------------
# 11. Appendix: annotated CuTe Python / PTX TMA + mbarrier snippet (a string; runnable B300 checks are in labs/ch07_tma_pipeline_cute_b300.py)
# -----------------------------------------------------------------------------
ANNOTATED_CUTE_PTX_SNIPPET = r'''
# =============================================================================
# Verified on NVIDIA B300 (cc 10.3, sm_103a) with nvidia-cutlass-dsl 4.9.0
# (runnable kernel suite: labs/ch07_tma_pipeline_cute_b300.py).
# Maps every step of this simulator to CuTe Python and the emitted SM90/SM103 PTX.
# =============================================================================

# ---------- (A) Low-level CuTe Python mbarrier + PTX lowering ----------------
tidx, _, _ = arch.thread_idx()
if tidx == 0:
    for s in cutlass.range_constexpr(STAGES):
        # PTX: mbarrier.init.shared::cta.b64 [full_bar + 8*s], 1;
        arch.mbarrier_init(full_bar + s, 1)
        # PTX: mbarrier.init.shared::cta.b64 [empty_bar + 8*s], NUM_CONSUMER_WARPS;
        arch.mbarrier_init(empty_bar + s, NUM_CONSUMER_WARPS)
    # Publishes generic-proxy init to async/cluster proxies: fence.mbarrier_init.release.cluster;
    arch.mbarrier_init_fence()
arch.sync_threads()   # CTA barrier (bar.sync) before any thread arrives or waits

# ---------- (B) Producer warp: one elected lane issues TMA -------------------
for i in cutlass.range(num_k_tiles):
    s = i % STAGES
    empty_parity = ((i // STAGES) & 1) ^ 1     # lap 0 uses parity 1 -> fresh empty[s] passes immediately
    # 1) Spin on mbarrier.try_wait.parity.shared::cta.b64 until consumers release stage s
    arch.mbarrier_wait(empty_bar + s, empty_parity)
    # 2) Elected lane registers 1 arrival + 32,768 B: mbarrier.arrive.expect_tx.shared::cta.b64
    with arch.elect_one():
        arch.mbarrier_arrive_and_expect_tx(full_bar + s, 32768)
    # 3) Bulk tile loads: cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes
    cute.copy(tma_atom_a, tAgA[(None, i)], tAsA[(None, s)], tma_bar_ptr=full_bar + s)
    cute.copy(tma_atom_b, tBgB[(None, i)], tBsB[(None, s)], tma_bar_ptr=full_bar + s)

# ---------- (C) Consumer warps: wait -> MMA -> release -----------------------
for i in cutlass.range(num_k_tiles):
    s = i % STAGES
    full_parity = (i // STAGES) & 1            # lap 0 uses parity 0 -> waits until tx-count reaches 0
    arch.mbarrier_wait(full_bar + s, full_parity)
    cute.gemm(tiled_mma, acc, tCrA[(None, None, None, s)], tCrB[(None, None, None, s)], acc)
    # Release stage s (for Blackwell UMMA, PipelineTmaUmma / tcgen05.commit signals empty_bar[s])
    if arch.lane_idx() == 0:
        arch.mbarrier_arrive(empty_bar + s)    # PTX: mbarrier.arrive.shared::cta.b64

# ---------- (D) Idiomatic CuTe Python: cutlass.pipeline.PipelineTmaAsync -----
tma_pipe = pipeline.PipelineTmaAsync.create(
    num_stages=STAGES,
    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, NUM_CONSUMER_WARPS),
    tx_count=32768,
)
if arch.warp_idx() == 0:
    prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)  # phase = 1
    for k in cutlass.range(num_k_tiles):
        tma_pipe.producer_acquire(prod_state)  # waits empty[idx] + arrive_and_expect_tx(full[idx])
        bar = tma_pipe.producer_get_barrier(prod_state)
        cute.copy(tma_atom_a, tAgA[(None, k)], tAsA[(None, prod_state.index)], tma_bar_ptr=bar)
        cute.copy(tma_atom_b, tBgB[(None, k)], tBsB[(None, prod_state.index)], tma_bar_ptr=bar)
        prod_state.advance()                   # index = (index + 1) % STAGES; phase ^= 1 on wrap
    tma_pipe.producer_tail(prod_state)         # drains final empty arrivals before CTA exit
else:
    cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)  # phase = 0
    for k in cutlass.range(num_k_tiles):
        tma_pipe.consumer_wait(cons_state)     # waits full[idx] at cons_state.phase
        cute.gemm(tiled_mma, acc, tCrA[(None, None, None, cons_state.index)],
                  tCrB[(None, None, None, cons_state.index)], acc)
        tma_pipe.consumer_release(cons_state)  # arrives on empty[idx]
        cons_state.advance()
'''


def demo_snippet() -> None:
    print("\n" + "=" * 78)
    print("[5] Annotated CuTe Python + PTX TMA + mbarrier snippet (documentation string)")
    print("=" * 78)
    s = ANNOTATED_CUTE_PTX_SNIPPET
    # Check that the string holds the key instructions that the simulator models (catches typos).
    for key in ("mbarrier.init.shared::cta.b64", "mbarrier.arrive.expect_tx.shared::cta.b64",
                "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes",
                "mbarrier.try_wait.parity.shared::cta.b64", "PipelineTmaAsync",
                "producer_acquire", "consumer_wait", "consumer_release", "producer_tail"):
        assert key in s, key
    n = s.count("\n")
    print(f"snippet: {n} lines.  verified on B300 (labs/ch07_tma_pipeline_cute_b300.py).")
    print("First 12 lines (preview):")
    for line in s.strip().splitlines()[:12]:
        print("   " + line)
    print("[5] OK")


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main() -> int:
    print(f"python: {sys.executable}  {sys.version.split()[0]}")
    probe_gpu_stack()
    demo_mbarrier_unit()
    demo_normal_run()
    demo_wrong_parity()
    demo_stage_sweep()
    demo_snippet()
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
