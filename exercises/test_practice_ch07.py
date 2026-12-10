"""Tests for the Chapter 8 (`ch07` semantic ID) practice problems. Run: `python -m pytest -q exercises/test_practice_ch07.py` from the book root.

The expected values are the numbers written in the chapter's practice solutions, entered as literals.
All of them are arithmetic and state-machine simulations on the CPU.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch07 as p  # noqa: E402


# ---------------------------------------------------------------- Problem 1
def test_practice_ch07_p1_wait_group_arithmetic():
    assert [p.guaranteed_complete(3 + k, 2) for k in range(3)] == [1, 2, 3]       # S = 4, wait, then issue and commit
    assert p.guaranteed_complete(1, 3) == 0
    assert (p.safe_wait_n(4, True), p.safe_wait_n(4, False)) == (2, 3)
    assert (p.safe_wait_n(2, True), p.safe_wait_n(2, False)) == (0, 1)             # The double buffer in chapter section 2 commits, then waits with N = 1.


def test_practice_ch07_p1_too_large_n_is_unsafe():
    assert [p.multistage_tile_ready(k, 4, 3, True) for k in range(4)] == [False] * 4
    assert [p.multistage_tile_ready(k, 4, 2, True) for k in range(4)] == [True] * 4
    assert p.multistage_tile_ready(0, 4, 3, False) is True                         # With the order changed, N = 3 is correct.


# ---------------------------------------------------------------- Problem 2
def test_practice_ch07_p2_k4100_violates_stride():
    assert p.tensor_map_strides([4100, 4096, 8], 2) == [8200, 33_587_200]
    assert p.tensor_map_violations([4100, 4096, 8], 2, [64, 128, 1]) == ["globalStrides[0]=8200 is not a multiple of 16"]
    assert p.pad_inner_to_16B(4100, 2) == 4104
    assert p.tensor_map_strides([4104, 4096, 8], 2) == [8208, 33_619_968]
    assert p.tensor_map_violations([4104, 4096, 8], 2, [64, 128, 1]) == []


def test_practice_ch07_p2_box_and_expect_tx():
    assert p.tensor_map_violations([4096, 4096], 2, [128, 128]) == ["inner box 256 B exceeds swizzle span 128 B"]
    assert p.tensor_map_violations([4096, 4096], 2, [64, 300]) == ["boxDim[1]=300 must be in 1..256"]
    assert p.box_bytes([64, 128], 2) == 16_384 and p.box_bytes([64, 256], 2) == 32_768
    assert p.box_bytes([64, 128], 2) + p.box_bytes([64, 256], 2) == 49_152


# ---------------------------------------------------------------- Problem 3
def test_practice_ch07_p3_normal_trace():
    rows = p.mbarrier_trace(1, [("expect_tx", 16384), ("complete_tx", 8192), ("complete_tx", 8192)])
    assert rows == [((1, 0, 0), False), ((0, 16384, 0), False), ((0, 8192, 0), False), ((1, 0, 1), True)]


def test_practice_ch07_p3_complete_before_expect():
    rows = p.mbarrier_trace(1, [("complete_tx", 8192), ("expect_tx", 16384), ("complete_tx", 8192)])
    assert rows[1] == ((1, -8192, 0), False)          # tx can become negative.
    assert rows[-1] == ((1, 0, 1), True)


def test_practice_ch07_p3_expect_too_small_pollutes_next_phase():
    assert p.full_barrier_two_iterations(16384) == ([(16384, True), (16384, True)], (1, 0, 0))
    assert p.full_barrier_two_iterations(8192) == ([(8192, True), (0, True)], (1, -16384, 0))


# ---------------------------------------------------------------- Problem 4
def test_practice_ch07_p4_parity_table():
    assert p.parity_table(3, 7) == [(0, 0, 1), (1, 0, 1), (2, 0, 1), (0, 1, 0), (1, 1, 0), (2, 1, 0), (0, 0, 1)]


def test_practice_ch07_p4_wrong_start_phases():
    assert p.simulate_protocol(4, 10) == ("ok", 10)
    assert p.simulate_protocol(4, 10, prod_start_phase=0) == ("deadlock", 0, 0)
    assert p.simulate_protocol(4, 10, cons_start_phase=1, consumer_first=True) == ("race", 0)
    assert p.simulate_protocol(4, 10, cons_start_phase=1) == ("deadlock", 4, 0)    # If the producer runs first, it looks like a hang.


def test_practice_ch07_p4_persistent_state_reset():
    assert p.persistent_state_reset_outcome(2, 3, 2) == dict(continuous=("ok", 6), reset=("race", 4))
    assert p.persistent_state_reset_outcome(2, 4, 2)["reset"] == ("ok", 8)           # If k_tiles is a multiple of 2S, the bug stays hidden.
    assert p.persistent_state_reset_outcome(2, 2, 2)["reset"] == ("race", 2)         # If k_tiles is an odd multiple of S, it is a race.
    assert p.persistent_state_reset_outcome(4, 4, 2)["reset"] == ("race", 4)
    assert p.persistent_state_reset_outcome(4, 5, 3)["reset"] == ("race", 6)
    assert p.persistent_state_reset_outcome(2, 3, 1)["reset"] == ("ok", 3)           # With one tile, the bug does not show.


# ---------------------------------------------------------------- Problem 5
def test_practice_ch07_p5_recurrence_matches_chapter_table():
    assert [p.pipeline_time(6, s, 8, 2) for s in range(1, 7)] == [60, 32, 24, 22, 20, 20]
    assert p.s_min(8, 2) == 5


def test_practice_ch07_p5_smem_budget_and_stage_choice():
    assert p.SMEM_BLOCK_MAX == 232_448
    assert p.stage_smem_bytes(128, 256, 64) == 49_152 and p.stage_smem_bytes(128, 256, 32) == 24_576
    assert (p.max_stages_by_smem(49_152, 32_768), p.max_stages_by_smem(24_576, 32_768)) == (4, 8)
    assert p.s_min(1800, 500) == 5 and p.s_min(1700, 250) == 8
    assert [p.pipeline_time(64, s, 1800, 500) for s in (4, 5)] == [38_300, 33_800]
    assert p.pipeline_time(128, 8, 1700, 250) == 33_700
    assert p.tensor_core_utilization(64, 4, 1800, 500) == pytest.approx(0.8355, abs=1e-4)
    assert p.tensor_core_utilization(64, 5, 1800, 500) == pytest.approx(0.9468, abs=1e-4)


# ---------------------------------------------------------------- Problem 6
def test_practice_ch07_p6_register_budget():
    assert (p.max_consumer_regs(40, 2), p.max_consumer_regs(24, 2), p.max_consumer_regs(32, 3)) == (232, 240, 160)
    assert p.reg_total(128, 40, 256, 232) == 64_512 and p.reg_total(128, 40, 256, 256) == 70_656
    assert p.uniform_regs_per_thread(384) == 168


def test_practice_ch07_p6_accumulator_pressure():
    assert p.accum_regs_per_thread(128, 256, 2) == 128 and p.accum_regs_per_thread(128, 256, 1) == 256
    assert p.accum_regs_per_thread(128, 256, 2) < 168 < 128 + 60                    # 128 + overhead (about 60) is more than 168.


# ---------------------------------------------------------------- Problem 7
def test_practice_ch07_p7_wave_quantization():
    assert p.tiles_and_waves(4096, 4096, 128, 256, 148) == (512, 4, pytest.approx(512 / 592))  # 86.5 % on B300
    assert p.tiles_and_waves(1920, 4096, 128, 256, 148) == (240, 2, pytest.approx(240 / 296))  # 81.1 % on B300


def test_practice_ch07_p7_cluster_counts_and_grid():
    assert [p.cluster_empty_count(*a) for a in ((1, 1, 2), (2, 1, 2), (2, 2, 2), (2, 1, 1))] == [256, 4, 6, 2]
    assert (p.persistent_grid(148, 2), p.persistent_grid(148, 4), p.persistent_grid(148, 8)) == (148, 148, 144)


def test_practice_ch07_p3_expect_too_large_hangs():
    rows = p.mbarrier_trace(1, [("expect_tx", 32768), ("complete_tx", 8192), ("complete_tx", 8192)])
    assert [r[0] for r in rows] == [(1, 0, 0), (0, 32768, 0), (0, 24576, 0), (0, 16384, 0)]
    assert not any(r[1] for r in rows)                 # parity(0) stays false to the end, so it hangs.


# ---------------------------------------------------------------- Consistency check: the key numbers of all 8 practices
def test_practice_ch07_key_numbers_of_all_8_practices():
    # Literals are the numbers printed in the chapter's practice solutions.
    # P1: committed groups 3 + k, guaranteed with N = 2 and N = 3, and the largest safe N.
    assert [p.guaranteed_complete(3 + k, 2) for k in range(4)] == [1, 2, 3, 4]
    assert [p.guaranteed_complete(3 + k, 3) for k in range(4)] == [0, 1, 2, 3]
    assert (p.safe_wait_n(4, True), p.safe_wait_n(4, False), p.safe_wait_n(2, True), p.safe_wait_n(2, False)) == (2, 3, 0, 1)
    # P2: globalStrides of K = 4100 (8,200 B and 33,587,200 B), the fix with K = 4104, and the box checks.
    assert p.tensor_map_strides([4100, 4096, 8], 2) == [8200, 33_587_200]
    assert 8200 / 16 == 512.5 and 33_587_200 / 16 == 2_099_200
    assert p.pad_inner_to_16B(4100, 2) == 4104
    assert p.tensor_map_strides([4104, 4096, 8], 2) == [8208, 33_619_968]
    assert p.tensor_map_violations([4104, 4096, 8], 2, [64, 128, 1]) == []
    assert p.tensor_map_violations([4096, 4096], 2, [128, 128]) == ["inner box 256 B exceeds swizzle span 128 B"]
    assert p.tensor_map_violations([4096, 4096], 2, [64, 300]) == ["boxDim[1]=300 must be in 1..256"]
    assert (p.box_bytes([64, 128], 2), p.box_bytes([64, 256], 2), p.box_bytes([64, 128], 2) + p.box_bytes([64, 256], 2)) == (16_384, 32_768, 49_152)
    # P3: version 1 ledger, version 2 late B, version 3 hang, and the A, expect, B order.
    rows = p.mbarrier_trace(1, [("expect_tx", 16384), ("complete_tx", 8192), ("complete_tx", 8192)])
    assert rows == [((1, 0, 0), False), ((0, 16384, 0), False), ((0, 8192, 0), False), ((1, 0, 1), True)]
    assert p.full_barrier_two_iterations(8192) == ([(8192, True), (0, True)], (1, -16384, 0))
    rows = p.mbarrier_trace(1, [("complete_tx", 8192), ("expect_tx", 16384), ("complete_tx", 8192)])
    assert [r[0] for r in rows] == [(1, 0, 0), (1, -8192, 0), (0, 8192, 0), (1, 0, 1)]
    rows = p.mbarrier_trace(1, [("expect_tx", 32768), ("complete_tx", 8192), ("complete_tx", 8192)])
    assert rows[-1][0] == (0, 16384, 0) and not rows[-1][1]
    # P4: parity table for S = 3, the three bug reports, and the persistent reset cases.
    assert [p.parity_table(3, 7)[k][1:] for k in range(7)] == [(0, 1), (0, 1), (0, 1), (1, 0), (1, 0), (1, 0), (0, 1)]
    assert p.simulate_protocol(4, 10) == ("ok", 10)
    assert p.simulate_protocol(4, 10, prod_start_phase=0) == ("deadlock", 0, 0)
    assert p.simulate_protocol(4, 10, cons_start_phase=1, consumer_first=True) == ("race", 0)
    assert p.simulate_protocol(4, 10, cons_start_phase=1) == ("deadlock", 4, 0)
    assert [p.persistent_state_reset_outcome(2, k, 2)["reset"] for k in (3, 4, 2)] == [("race", 4), ("ok", 8), ("race", 2)]
    assert p.persistent_state_reset_outcome(4, 4, 2)["reset"] == ("race", 4)
    # P5: stage bytes, stage counts in the budget, S_min, the total times for S = 1 to 6, and utilization.
    assert (p.stage_smem_bytes(128, 256, 64), p.stage_smem_bytes(128, 256, 32)) == (49_152, 24_576)
    assert p.SMEM_BLOCK_MAX - 32_768 == 199_680
    assert round(199_680 / 49_152, 2) == 4.06 and p.max_stages_by_smem(49_152, 32_768) == 4
    assert 5 * 49_152 == 245_760 and 5 * 49_152 > p.SMEM_BLOCK_MAX
    assert p.s_min(1800, 500) == 5
    assert [p.pipeline_time(64, s, 1800, 500) for s in range(1, 7)] == [147_200, 74_100, 50_600, 38_300, 33_800, 33_800]
    assert round(p.tensor_core_utilization(64, 4, 1800, 500) * 100, 1) == 83.6
    assert round(p.tensor_core_utilization(64, 5, 1800, 500) * 100, 1) == 94.7
    assert round(38_300 / 33_800, 3) == 1.133
    # bK = 32: 24,576 B per stage, 8 stages, S_min = 8, 33,700 units, and 37,300 units for S = 7.
    assert 199_680 / 24_576 == 8.125 and p.max_stages_by_smem(24_576, 32_768) == 8     # the chapter prints 8.13 (half up)
    assert p.s_min(1700, 250) == 8 and p.pipeline_time(128, 8, 1700, 250) == 33_700
    assert p.pipeline_time(128, 7, 1700, 250) == 37_300
    # P6: register budget and the spill numbers.
    assert round(65_536 / 384, 2) == 170.67 and p.uniform_regs_per_thread(384) == 168
    assert p.accum_regs_per_thread(128, 256, 2) == 128
    assert (p.max_consumer_regs(40, 2), p.max_consumer_regs(24, 2), p.max_consumer_regs(32, 3)) == (232, 240, 160)
    assert p.reg_total(128, 40, 256, 232) == 64_512 and p.reg_total(128, 24, 256, 240) == 64_512
    assert p.reg_total(128, 40, 256, 256) == 70_656
    assert p.reg_total(128, 32, 384, 160) == 65_536
    assert 128 * (168 + 160 + 152) + 4_096 == 65_536                  # the redistribution 168, 160, and 152
    assert 40 + 2 * 232 == 504 and 504 * 128 == 64_512
    # P7: wave efficiency for two output shapes, the cluster empty count, and the grid.
    assert p.tiles_and_waves(4096, 4096, 128, 256, 148)[:2] == (512, 4)
    assert round(100 * p.tiles_and_waves(4096, 4096, 128, 256, 148)[2], 1) == 86.5
    assert p.tiles_and_waves(1920, 4096, 128, 256, 148)[:2] == (240, 2)
    assert round(100 * p.tiles_and_waves(1920, 4096, 128, 256, 148)[2], 1) == 81.1
    assert [p.cluster_empty_count(*a) for a in ((2, 1, 2), (2, 2, 2))] == [4, 6]
    assert [p.persistent_grid(p.B300_SMS, c) for c in (2, 4, 8)] == [148, 148, 144]
    # P8: copy bytes, time, per-SM rate, and the STAGES sweep ratios.
    assert p.copy_bytes(8192, 2) == 268_435_456
    assert 128 * p.MIB == 134_217_728
    assert round(p.copy_time_us(p.copy_bytes(), 5020.1), 1) == 53.5
    assert round(p.per_sm_gbs(5020.1), 1) == 33.9
    assert p.copy_time_us(p.copy_bytes(), 2056.5) == pytest.approx(130.53, abs=0.02)   # 0.1305 ms in the 1-stage log
    assert round(p.COPY_RATES_GBS[8] / p.COPY_RATES_GBS[1], 2) == 2.44
    assert round(p.COPY_RATES_GBS[4] / p.COPY_RATES_GBS[1], 2) == 2.03
