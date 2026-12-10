# -*- coding: utf-8 -*-
"""ex07: mbarrier pipeline (solution module, pure Python, no external dependencies).

The problem text is in `exercises/problems/ex07_mbarrier_pipeline.md`. Each function returns the answer to one problem.
It models the Hopper TMA + mbarrier producer/consumer circular buffer on a CPU.
No GPU is needed. The module only simulates the rules (phase, parity, pending count).
"""
import math

# ---------------------------------------------------------------------------------------
# Problem 1. Stage number and phase bit
# ---------------------------------------------------------------------------------------


def stage_and_phase(k, stages):
    """Return (stage index, phase bit) that the k-th iteration (counting from 0) uses.

    Solution: the circular buffer reuses its `stages` slots in turn. The k-th iteration uses slot k % stages.
    Each slot is used once every `stages` iterations. Each time, the mbarrier phase flips once.
    'Which lap is this' = k // stages, so the phase bit = (k // stages) % 2.
    Example: k = 11 and stages = 4. The slot is 11 % 4 = 3. Counting from 0, this is lap number k // 4 = 2, so the phase is 0.
    """
    return k % stages, (k // stages) % 2


# ---------------------------------------------------------------------------------------
# Problem 2. Stage count (SMEM budget)
# ---------------------------------------------------------------------------------------


def max_stages(a_tile_bytes, b_tile_bytes, smem_limit=232448, reserve=32768):
    """Maximum number of stages that fit in SMEM.

    Solution: one stage = one A tile + one B tile. Example: A 128 × 64 bf16 = 16384 B, and B 256 × 64 bf16 = 32768 B.
    One stage is therefore 49152 B. expect_tx also needs 49152 B per stage.
    B300 allows at most 227 KiB = 232448 B of dynamic SMEM per CTA with opt-in. The kernel keeps a reserve for the epilogue (staging of the C tile).
    (232448 − 32768) / 49152 = 4.06, so the answer is 4 stages.
    """
    return (smem_limit - reserve) // (a_tile_bytes + b_tile_bytes)


# ---------------------------------------------------------------------------------------
# Problem 3. Full barrier: pending count + transaction count
# ---------------------------------------------------------------------------------------


def simulate_full_barrier(init_count, events):
    """Simulate one mbarrier. `events` is a list of these tuples:
        ("arrive_expect_tx", nbytes): the producer does one arrive and registers the expected bytes.
        ("complete_tx", nbytes): the TMA engine reports that nbytes have arrived.
        ("arrive",): one normal arrive.
    Returns the phase bit after each event.

    Solution: the phase flips only when the pending count is 0 and the tx count is 0.
    arrive_expect_tx lowers pending by 1 and adds nbytes to tx. complete_tx subtracts nbytes from tx.
    Example: init = 1. expect_tx(16384) makes pending 0, but tx = 16384, so the phase stays 0.
    complete(8192) makes tx = 8192, so the phase stays 0. complete(8192) makes tx = 0, so the phase flips to 1.
    The result is [0, 0, 1].
    """
    pending, tx, phase, out = init_count, 0, 0, []
    for ev in events:
        if ev[0] == "arrive_expect_tx":
            pending -= 1
            tx += ev[1]
        elif ev[0] == "complete_tx":
            tx -= ev[1]
        elif ev[0] == "arrive":
            pending -= 1
        else:
            raise ValueError(ev)
        if pending == 0 and tx == 0:
            phase ^= 1
            pending = init_count
        out.append(phase)
    return out


# ---------------------------------------------------------------------------------------
# Problem 4. Meaning of try_wait.parity
# ---------------------------------------------------------------------------------------


def wait_succeeds(current_phase, wait_parity):
    """Does mbarrier.try_wait.parity(P) succeed right now?

    Solution: P is the phase bit of the phase being waited for. If that phase has already finished,
    the barrier's current phase bit has moved to the value that is not P. So the wait succeeds when current_phase != wait_parity.
    On a new barrier (current = 0), a consumer that waits on parity 0 blocks until the first phase completes.
    A producer that waits on parity 1 on an empty barrier passes at once, because every slot starts out empty.
    """
    return current_phase != wait_parity


# ---------------------------------------------------------------------------------------
# Problem 5. Pipeline simulator: find the deadlock or race
# ---------------------------------------------------------------------------------------


class _Bar:
    def __init__(self, count):
        self.init, self.pending, self.phase, self.done = count, count, 0, 0

    def arrive(self):
        self.pending -= 1
        if self.pending == 0:
            self.phase ^= 1
            self.pending = self.init
            self.done += 1


def simulate_pipeline(num_iters, stages, empty_count=1, consumer_arrivals=1,
                      producer_parity_fix=True, consumer_parity_fix=True):
    """Producer/consumer circular buffer. Returns dict(status, producer_k, consumer_k).

    status is one of "ok", "deadlock", or "race".
    Correct rule: the producer waits on empty[s] with parity ((round & 1) ^ 1). The consumer waits on full[s] with parity (round & 1).
    Setting *_parity_fix = False makes that part wrong, which creates the buggy version.
    race: the consumer's wait succeeds, but the data for that round has not arrived yet, so it reads old data.
    Solution summary:
      - If the producer uses round & 1 as its parity, it blocks forever from its first wait. That is a deadlock (producer_k = 0).
      - If empty_count = 2 but the consumer arrives only once, empty never flips back, and the run deadlocks in round 1.
      - If the consumer uses the opposite parity, its first wait passes at once. It reads data that has not arrived yet. That is a race.
    """
    full = [_Bar(1) for _ in range(stages)]
    empty = [_Bar(empty_count) for _ in range(stages)]
    kp = kc = 0
    while kc < num_iters:
        progressed = False
        # Try the consumer first. Right after the kernel starts, the consumer warps reach their wait before the data arrives.
        s, r = kc % stages, kc // stages
        par = (r & 1) if consumer_parity_fix else ((r & 1) ^ 1)
        if wait_succeeds(full[s].phase, par):
            if full[s].done < r + 1:
                return {"status": "race", "producer_k": kp, "consumer_k": kc}
            for _ in range(consumer_arrivals):
                empty[s].arrive()
            kc += 1
            progressed = True
        if kp < num_iters:
            s, r = kp % stages, kp // stages
            par = ((r & 1) ^ 1) if producer_parity_fix else (r & 1)
            if wait_succeeds(empty[s].phase, par):
                full[s].arrive()  # expect_tx and TMA completion are modeled together in one step
                kp += 1
                progressed = True
        if not progressed:
            return {"status": "deadlock", "producer_k": kp, "consumer_k": kc}
    return {"status": "ok", "producer_k": kp, "consumer_k": kc}


# ---------------------------------------------------------------------------------------
# Problem 6. Timeline and minimum stage count
# ---------------------------------------------------------------------------------------


def pipeline_total_time(num_tiles, stages, t_load, t_mma):
    """Total completion time. Model: a load is issued as soon as its slot is free, and it arrives t_load later.
    The MMAs run one after another.

    start_k = max(start_{k-1}, mma_done_{k-stages}). The start waits until the slot is released.
    load_done_k = start_k + t_load
    mma_start_k = max(load_done_k, mma_done_{k-1}), and mma_done_k = mma_start_k + t_mma
    Example: t_load = 8, t_mma = 2, stages = 2, and 6 tiles give a last MMA finish time of 32. With stages = 8, it is 20.
    """
    start, mma_done, prev_start = [], [], 0.0
    for k in range(num_tiles):
        free_at = mma_done[k - stages] if k >= stages else 0.0
        st = max(prev_start, free_at)
        start.append(st)
        prev_start = st
        ld = st + t_load
        ms = max(ld, mma_done[k - 1] if k else 0.0)
        mma_done.append(ms + t_mma)
    return mma_done[-1]


def min_stages_to_hide_latency(t_load, t_mma):
    """Minimum number of stages that fully hides the load latency = ceil(t_load / t_mma) + 1.

    This equals the formula in section 6.2, ceil((t_load + t_mma) / max(t_mma, t_xfer)), only when t_xfer = 0 or t_xfer <= t_mma,
    because ceil(a / b) + 1 = ceil((a + b) / b). If t_xfer > t_mma, use the formula in section 6.2.

    Solution: while one MMA uses one slot for t_mma, the next tiles must arrive within t_load.
    That needs ceil(t_load / t_mma) slots for the tiles still on their way, plus 1 slot for the MMA that is running now.
    """
    return math.ceil(t_load / t_mma) + 1
