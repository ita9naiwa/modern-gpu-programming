"""Tests for the chapter 1 practice problems. Run: `python -m pytest -q exercises/test_practice_ch01.py` from the book root or from the exercises folder.

The expected values are the numbers written in the chapter's practice solutions, entered as literals.
The hardware numbers are the values assumed for the problems.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch01 as p  # noqa: E402

N = 1 << 26


# ---------------------------------------------------------------- Problem 1
def test_practice_ch01_p1_vec_add_bandwidth():
    b = p.vec_add_bytes(N)
    assert b == 805_306_368
    assert p.memory_floor_us(b, 8.0) == pytest.approx(100.66, abs=0.01)
    assert p.achieved_bw_tbs(b, 130.0) == pytest.approx(6.1947, abs=1e-4)
    assert p.bw_percent(b, 130.0, 8.0) == pytest.approx(77.43, abs=0.01)
    assert p.bw_percent(b, 130.0, 6.2217) == pytest.approx(99.56, abs=0.01)


def test_practice_ch01_p1_flops_percent_is_misleading():
    assert p.flops_percent(N, 130.0, 75) == pytest.approx(0.688, abs=0.001)
    assert p.flops_percent(N, 130.0, 2250) == pytest.approx(0.0229, abs=0.0001)


# ---------------------------------------------------------------- Problem 2
def test_practice_ch01_p2_168_regs_gives_one_block():
    o = p.occupancy_detailed(256, 168, 0)
    assert p.regs_per_warp(168) == 5376
    assert o["by"] == {"threads": 8, "regs": 1, "smem": 228, "blocks": 32}
    assert (o["blocks"], o["warps"], o["occupancy"], o["limiter"]) == (1, 8, 0.125, "regs")


def test_practice_ch01_p2_staircase_and_caps():
    rows = p.occupancy_staircase(256, [32, 40, 48, 64, 80, 96, 128, 168])
    assert rows == [(32, 8, 64, 100.0), (40, 6, 48, 75.0), (48, 5, 40, 62.5), (64, 4, 32, 50.0),
                    (80, 3, 24, 37.5), (96, 2, 16, 25.0), (128, 2, 16, 25.0), (168, 1, 8, 12.5)]
    assert [p.max_regs_for_blocks(256, k) for k in (1, 2, 3, 4, 6, 8)] == [255, 128, 80, 64, 40, 32]


def test_practice_ch01_p2_thread_limit_counts_whole_warps():
    o = p.occupancy_detailed(65, 1, 0)             # 65 threads = 3 warps = 96 thread slots
    assert o["by"]["threads"] == 21
    assert (o["blocks"], o["warps"]) == (21, 63)
    for bad in ((0, 32, 0), (1025, 32, 0), (256, 0, 0), (256, 256, 0)):
        with pytest.raises(ValueError):
            p.occupancy_detailed(*bad)


def test_practice_ch01_p2_rounding_examples():
    assert p.regs_per_warp(100) == 3328          # 100 x 32 = 3200, rounded up to a multiple of 256
    assert p.smem_alloc_bytes(10_000) == 11_136  # 10000 + 1024 = 11024, rounded up to a multiple of 128
    assert p.smem_alloc_bytes(0) == 1024


# ---------------------------------------------------------------- Problem 3
def test_practice_ch01_p3_inflight_and_threads():
    s = p.inflight_bytes_per_sm(p.B300, 600)
    assert s == pytest.approx(15960.84, abs=0.01)  # 2,362,205 B / 148 SMs
    assert p.threads_needed(s, 4) == 3991
    assert p.threads_needed(s, 16) == 998


def test_practice_ch01_p3_loads_per_thread_at_512_threads():
    s = p.inflight_bytes_per_sm(p.B300, 600)
    assert p.loads_per_thread_needed(s, 512, 4) == 8
    assert p.loads_per_thread_needed(s, 512, 16) == 2
    assert p.bandwidth_utilization(512, 4, 1, s) == pytest.approx(0.1283, abs=1e-4)
    assert p.bandwidth_utilization(512, 4, 7, s) == pytest.approx(0.8982, abs=1e-4)
    assert p.bandwidth_utilization(512, 4, 8, s) == 1.0            # 102.7 % before the cap
    assert p.bandwidth_utilization(512, 16, 1, s) == pytest.approx(0.5133, abs=1e-4)
    assert p.bandwidth_utilization(512, 16, 2, s) == 1.0


# ---------------------------------------------------------------- Problem 4
def test_practice_ch01_p4_buggy_report_says_compute_bound():
    r = p.rmsnorm_roofline(4096, 8192, fix_units=False, fix_bytes=False)
    assert r["ridge"] == pytest.approx(0.28125, abs=1e-5)
    assert r["ai"] == 2.0
    assert r["verdict"] == "compute-bound"
    assert r["time_us"] == pytest.approx(5.9652e10, rel=1e-4)


def test_practice_ch01_p4_fix_one_bug_is_not_enough():
    u = p.rmsnorm_roofline(4096, 8192, fix_units=True, fix_bytes=False)
    assert u["ridge"] == pytest.approx(281.25, abs=1e-6)
    assert u["verdict"] == "memory-bound"          # the verdict is correct by chance
    assert u["time_us"] == pytest.approx(8.3886, abs=1e-4)   # but the time floor is half the correct value
    f = p.rmsnorm_roofline(4096, 8192, fix_units=True, fix_bytes=True)
    assert f["ridge"] == pytest.approx(281.25, abs=1e-6)
    assert (f["flops"], f["nbytes"], f["ai"]) == (134_217_728, 134_217_728, 1.0)
    assert f["time_us"] == pytest.approx(16.777, abs=0.001)


def test_practice_ch01_p4_fp32_roof_is_also_memory_bound():
    f = p.rmsnorm_roofline(4096, 8192, fix_units=True, fix_bytes=True, peak_tflops=p.B300["fp32_tflops"])
    assert f["ridge"] == pytest.approx(9.375, abs=1e-6)
    assert f["verdict"] == "memory-bound"
    assert f["time_us"] == pytest.approx(16.777, abs=0.001)   # the byte term sets the time, the same as the BF16 roof
    assert 134_217_728 / (75e12) * 1e6 == pytest.approx(1.79, abs=0.01)


# ---------------------------------------------------------------- Problem 5
def test_practice_ch01_p5_fusion_traffic():
    assert [p.rmsnorm_passes(v) for v in ("unfused", "two_pass", "fused")] == [7, 3, 2]
    t = {v: p.rmsnorm_time_us(4096, 8192, v) for v in ("unfused", "two_pass", "fused")}
    assert t["unfused"] == pytest.approx(58.72, abs=0.01)
    assert t["two_pass"] == pytest.approx(25.17, abs=0.01)
    assert t["fused"] == pytest.approx(16.78, abs=0.01)
    assert t["unfused"] / t["fused"] == pytest.approx(3.5, abs=0.01)
    assert 7 * 4096 * 8192 * 2 == 469_762_048


# ---------------------------------------------------------------- Problem 6
def test_practice_ch01_p6_decode_ai_and_floor():
    assert p.matmul_ai(1, 8192, 8192, 2, 2, 2) == pytest.approx(0.99976, abs=1e-5)
    assert p.matmul_time_floor_us(1, 8192, 8192, 2, 2, 2) == pytest.approx(16.78, abs=0.01)
    assert p.matmul_ai(128, 8192, 8192, 2, 2, 2) == pytest.approx(124.12, abs=0.01)
    assert p.matmul_time_floor_us(302, 8192, 8192, 2, 2, 2) == pytest.approx(18.02, abs=0.01)


def test_practice_ch01_p6_min_batch_for_compute_bound():
    assert p.min_batch_compute_bound(8192, 8192, 2, 2, 2) == 302
    assert p.min_batch_compute_bound(8192, 8192, 2, 1, 2) == 151      # FP8 weights
    assert p.min_batch_compute_bound(8192, 8192, 2, 0.5, 2) == 76     # 4-bit weights
    assert p.matmul_ai(301, 8192, 8192, 2, 2, 2) < p.B300["bf16_tflops"] / p.B300["bw_tbs"]
    assert p.matmul_time_floor_us(1, 8192, 8192, 2, 1, 2) == pytest.approx(8.39, abs=0.01)
    assert p.matmul_time_floor_us(1, 8192, 8192, 2, 0.5, 2) == pytest.approx(4.20, abs=0.01)


# ---------------------------------------------------------------- Problem 7
def test_practice_ch01_p7_port_a100_b300():
    r = p.port_report(256, 64, 56 * 1024, 600, 4)
    a, h = r["A100"], r["B300"]
    assert (a["blocks"], a["occupancy"], a["limiter"], a["resident_threads"]) == (2, 0.25, "smem", 512)
    assert (h["blocks"], h["occupancy"], h["resident_threads"]) == (4, 0.5, 1024)
    assert h["by"]["regs"] == 4 and h["by"]["smem"] == 4      # two resources limit at the same time
    assert a["need_bytes"] == pytest.approx(8033.88, abs=0.01)
    assert (a["loads_per_thread"], h["loads_per_thread"]) == (4, 4)


def test_practice_ch01_p7_shrink_smem_recovers_block():
    assert p.max_smem_for_blocks(3, p.A100_SM) == 54_912
    assert p.max_smem_for_blocks(4, p.B300_SM) == 57_344
    r = p.port_report(256, 64, 54_912, 600, 4)["A100"]
    assert (r["blocks"], r["occupancy"], r["loads_per_thread"]) == (3, 0.375, 3)
    assert p.port_report(256, 64, 56 * 1024, 600, 16)["A100"]["loads_per_thread"] == 1
