"""Tests for the Chapter 5 (`ch11` semantic ID) practice problems. Run from the book root: `python -m pytest -q exercises/test_practice_ch11.py`

The expected values are the hand-worked values written in the practice solutions, entered as *literals*
(the values are not copied from the output of the answer module).
"""
import os
import sys

import math

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch11 as p  # noqa: E402


# ============================================================== Problem 1: A/B benchmark
def test_practice_ch11_p1_async_ratio():
    assert p.async_timing_ratio(0.1, 8.0) == pytest.approx(80.0)
    assert p.async_timing_ratio(0.07, 0.98) == pytest.approx(14.0)


def test_practice_ch11_p1_stats():
    a = p.bench_stats(p.A1)
    assert (a["median"], a["p90"], a["min"], a["max"]) == (1.00, 1.04, 0.99, 1.05)
    assert a["spread"] == pytest.approx(0.04)
    b = p.bench_stats(p.B)
    assert (b["median"], b["p90"]) == (0.98, 1.02)
    assert p.bench_stats(p.A2)["median"] == 1.02


def test_practice_ch11_p1_verdict():
    v = p.ab_verdict(p.A1, p.B, p.A2)
    assert v["effect"] == pytest.approx(0.02)
    assert v["drift"] == pytest.approx(0.02)
    assert v["noise"] == pytest.approx(0.04)
    assert v["verdict"] == "indistinguishable"
    # If B is really 10% faster, the test detects it.
    fast = [t * 0.90 for t in p.B]
    assert p.ab_verdict(p.A1, fast, p.A2)["verdict"] == "improved"


# ============================================================== Problem 2: launch-bound
def test_practice_ch11_p2_step_times():
    assert p.step_time_us(300, 3.2, 5.0) == pytest.approx(1498.2)
    assert p.step_time_us(300, 3.2, 1.5, 10.0) == pytest.approx(970.0)
    assert p.step_time_us(30, 4.5, 5.0) == pytest.approx(149.5)
    assert p.step_time_us(30, 4.5, 1.5, 10.0) == pytest.approx(145.0)


def test_practice_ch11_p2_idle_fraction():
    assert p.gpu_idle_fraction(300, 3.2, 1498.2) == pytest.approx(0.3592, abs=1e-4)
    assert p.gpu_idle_fraction(300, 3.2, 970.0) == pytest.approx(0.0103, abs=1e-4)
    assert p.gpu_idle_fraction(30, 4.5, 149.5) == pytest.approx(0.0970, abs=1e-4)
    assert p.gpu_idle_fraction(30, 4.5, 145.0) == pytest.approx(0.0690, abs=1e-4)
    assert 1498.2 / 970.0 == pytest.approx(1.545, abs=1e-3)
    assert 1498.2 / 149.5 == pytest.approx(10.02, abs=1e-2)


def test_practice_ch11_p2_triage():
    st = {"wait": 70, "long_scoreboard": 30}
    assert p.triage_report(12, 18, 3.2, 4.0, st) == ("launch-bound", "fuse_kernels_or_cuda_graph")
    assert p.triage_report(12, 18, 32.0, 4.0, st)[0] == "latency-bound"     # Same % but a longer duration is not launch-bound.


# ============================================================== Problem 3: coalescing diagnosis
def test_practice_ch11_p3_sectors_and_traffic():
    assert [p.aos_stride_sectors(k) for k in (1, 2, 3, 4)] == [4, 8, 12, 16]
    assert p.warp_traffic_bytes(12, 4) == 512
    assert p.warp_traffic_bytes(4, 4) == 256
    assert 380 * 256 / 512 == pytest.approx(190.0)


def test_practice_ch11_p3_triage():
    st = {"long_scoreboard": 61, "lg_throttle": 18, "wait": 12, "not_selected": 9}
    assert p.triage_report(14, 83, 380, 12, st) == ("memory-bound", "fix_coalescing")
    assert p.triage_report(14, 83, 190, 4.0, st) == ("memory-bound", "reduce_bytes_fuse_or_compress")


# ============================================================== Problem 4: occupancy
def test_practice_ch11_p4_occupancy_table():
    assert p.occupancy_table([(256, 128, 49152), (256, 64, 49152), (128, 64, 24576), (256, 32, 16384)]) == [
        (2, "registers", 0.25), (4, "registers+smem", 0.5), (8, "registers", 0.5), (8, "registers+threads", 1.0)]


def test_practice_ch11_p4_threads_needed_and_waves():
    # B300: 6,720.7 GB/s measured, 600 cycles, 2.032 GHz, 148 SMs
    assert p.threads_needed_per_sm(6.7207, 600, 2.032, 148, 16) == 839
    assert p.threads_needed_per_sm(6.7207, 600, 2.032, 148, 4) == 3353
    assert p.threads_needed_per_sm(8.0, 600, 2.032, 148, 16) == 998     # vendor 8 TB/s peak
    assert p.wave_quantization(1200, 2, 148) == (5, pytest.approx(0.8108, abs=1e-4))
    assert p.wave_quantization(1200, 4, 148) == (3, pytest.approx(0.6757, abs=1e-4))
    assert p.wave_quantization(2400, 8, 148) == (3, pytest.approx(0.6757, abs=1e-4))
    assert p.wave_quantization(1200, 8, 148) == (2, pytest.approx(0.5068, abs=1e-4))


# ============================================================== Problem 5: tolerance
def test_practice_ch11_p5_error_bounds_and_rtol():
    worst, typ, pair = p.error_bounds(4096, "bf16")
    assert worst == pytest.approx(15.99609, abs=1e-4)
    assert typ == pytest.approx(0.25)
    assert pair == pytest.approx(0.046875)
    assert p.error_bounds(4096, "fp32")[1] == pytest.approx(3.8147e-6, rel=1e-4)
    assert p.pick_rtol("bf16", "fp32", 4096) == pytest.approx(0.0078201, abs=1e-6)
    assert p.pick_rtol("bf16", "bf16", 4096) == pytest.approx(0.5078125)


def test_practice_ch11_p5_ulp_and_l2():
    assert p.ulp_distance_f32(1.0, 1.0 + 2.0 ** -23) == 1
    assert p.ulp_distance_f32(1.0, 1.0 + 4 * 2.0 ** -23) == 4
    assert p.ulp_distance_f32(-0.0, 0.0) == 0
    assert p.relative_l2([1, 2, 3], [1, 2, 3.03]) == pytest.approx(0.0079665, abs=1e-6)


# ============================================================== Problem 6: determinism
def test_practice_ch11_p6_order_sweep():
    r = p.arrival_order_sweep()
    assert r[0] == 16777216.0 and r[1] == 16777216.0
    assert r[2] == 16777220.0
    assert r[-1] == 16777232.0
    assert sorted(set(r)) == [16777216.0, 16777220.0, 16777224.0, 16777228.0, 16777232.0]
    assert len(r) == 17


def test_practice_ch11_p6_tree_and_audit():
    assert p.tree_sum_big_plus_ones() == 16777232.0
    assert p.tree_sum_big_plus_ones() == p.tree_sum_big_plus_ones()
    assert float(sum([2.0 ** 24] + [1.0] * 16)) == 16777232.0          # exact sum (float64)
    assert p.audit_script(p.TRAIN_SCRIPT) == [
        "cudnn_benchmark", "missing_cublas_workspace_config", "missing_deterministic_flag", "scatter_add", "unseeded"]
    fixed = p.TRAIN_SCRIPT.replace("benchmark = True", "benchmark = False") + (
        "torch.manual_seed(0)\ntorch.use_deterministic_algorithms(True)\n"
        'import os\nos.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"\nout.index_add_(0, idx, vals)\n')
    assert p.audit_script(fixed) == ["scatter_add"]   # The scatter_add line remains, so it is still reported for review.
    # A setting that is commented out does not count as set.
    assert "missing_deterministic_flag" in p.audit_script("# torch.use_deterministic_algorithms(True)\ny = x + 1")
    assert "float_atomicAdd" in p.audit_script(
        "@cute.kernel\ndef k(gX: cute.Tensor, gOut: cute.Tensor):\n    cute.arch.atomic_add(gOut.iterator, gX[0])"
    )


# ============================================================== Problem 7: sanitizer
def test_practice_ch11_p7_tail_oob():
    assert p.tail_oob(1000, 256) == (4, 24, 232, 7, 24)
    assert p.tail_oob(1024, 256) == (4, 0, None, None, 0)
    assert p.tail_oob(1025, 256) == (5, 255, 1, 0, 31)


def test_practice_ch11_p7_exit_code_and_scratch():
    assert p.ci_exit_code(0, 3) == 0              # Default: the exit code is 0 even when errors are reported.
    assert p.ci_exit_code(0, 3, 1) == 1
    assert p.ci_exit_code(0, 0, 1) == 0
    assert p.ci_exit_code(7, 0, 1) == 7
    x = [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]]
    once = p.accumulate_no_zero([0.0] * 3, x)
    assert once == [6.0, 22.0, 38.0]
    assert p.accumulate_no_zero(list(once), x) == [12.0, 44.0, 76.0]
    assert all(math.isnan(v) for v in p.accumulate_no_zero([math.nan] * 3, x))


# ============================================================== Key numbers of the chapter practice section
def test_practice_ch11_chapter_key_numbers():
    # Practice 1: timer and noise floor
    a, b, a2 = p.bench_stats(p.A1), p.bench_stats(p.B), p.bench_stats(p.A2)
    assert (a["median"], a["p90"]) == (1.00, 1.04) and (b["median"], b["p90"]) == (0.98, 1.02)
    assert (a2["median"], a2["p90"]) == (1.02, 1.06)
    assert a["spread"] * 100 == pytest.approx(4.0, abs=0.05)
    assert b["spread"] * 100 == pytest.approx(4.1, abs=0.05)
    assert a2["spread"] * 100 == pytest.approx(3.9, abs=0.05)
    v = p.ab_verdict(p.A1, p.B, p.A2)
    assert v["effect"] * 100 == pytest.approx(2.0) and v["drift"] * 100 == pytest.approx(2.0)
    assert v["noise"] * 100 == pytest.approx(4.0, abs=0.05)
    assert p.async_timing_ratio(0.07, 0.98) == pytest.approx(14.0, abs=0.1)
    assert 1.00 * (1 - 0.04) == pytest.approx(0.96)                       # the B median must be below this
    # Practice 2: 300 kernels of 3.2 us, 5 us launch in eager mode, 1.5 us per kernel and 10 us per graph launch
    assert p.step_time_us(300, 3.2, 5.0) == pytest.approx(1498.2)
    assert p.step_time_us(300, 3.2, 1.5, 10.0) == pytest.approx(970.0)
    assert p.step_time_us(30, 4.5, 5.0) == pytest.approx(149.5)
    assert p.step_time_us(30, 4.5, 1.5, 10.0) == pytest.approx(145.0)
    assert round(p.gpu_idle_fraction(300, 3.2, 1498.2) * 100, 1) == 35.9
    assert round(p.gpu_idle_fraction(300, 3.2, 970.0) * 100, 1) == 1.0
    assert round(p.gpu_idle_fraction(30, 4.5, 149.5) * 100, 1) == 9.7
    assert round(p.gpu_idle_fraction(30, 4.5, 145.0) * 100, 1) == 6.9
    assert round(1498.2 / 970.0, 2) == 1.54 and round(1498.2 / 149.5, 1) == 10.0
    # Practice 3: 12 sectors per request, 33.3 % efficiency, 512 B and 256 B per warp
    assert p.aos_stride_sectors(3) == 12 and round(4 / 12 * 100, 1) == 33.3
    assert p.warp_traffic_bytes(12, 4) == 512 and p.warp_traffic_bytes(4, 4) == 256
    assert 380 * 256 / 512 == pytest.approx(190.0)
    assert 217.4 / 183.5 == pytest.approx(1.185, abs=1e-3)                  # measured on B300, 2^26 particles
    assert round(2926 / 6720.7 * 100, 1) == 43.5                             # SoA useful GB/s over the measured HBM peak
    # Practice 4: need per SM and the share that each candidate supplies
    assert p.threads_needed_per_sm(6.7207, 600, 2.032, 148, 16) == 839
    assert p.threads_needed_per_sm(6.7207, 600, 2.032, 148, 4) == 3353
    assert round(8192 / 13408.5 * 100) == 61 and round(16384 / 13408.5 * 100) == 122
    assert p.threads_needed_per_sm(8.0, 600, 2.032, 148, 16) == 998
    assert round(8192 / 15961 * 100) == 51 and round(16384 / 15961 * 100) == 103
    assert p.wave_quantization(1200, 2, 148)[1] * 100 == pytest.approx(81.1, abs=0.05)
    assert p.wave_quantization(1200, 4, 148)[1] * 100 == pytest.approx(67.6, abs=0.05)
    assert p.wave_quantization(2400, 8, 148)[1] * 100 == pytest.approx(67.6, abs=0.05)
    assert p.wave_quantization(1200, 8, 148)[1] * 100 == pytest.approx(50.7, abs=0.05)
    # Practice 5: BF16 accumulator versus FP32 accumulator with K = 4096
    assert p.unit_roundoff("bf16") == 2.0 ** -8 and p.unit_roundoff("fp32") == 2.0 ** -24
    worst, typ, pair = p.error_bounds(4096, "bf16")
    assert round(worst, 1) == 16.0 and typ == pytest.approx(0.25) and round(pair * 100, 1) == 4.7
    assert p.error_bounds(4096, "fp32")[1] == pytest.approx(3.81e-6, rel=1e-2)
    assert p.pick_rtol("bf16", "fp32", 4096) == pytest.approx(0.00782, abs=1e-5)
    assert p.pick_rtol("bf16", "bf16", 4096) / p.pick_rtol("bf16", "fp32", 4096) == pytest.approx(65, abs=0.5)
    assert p.ulp_distance_f32(1.0, 1.0 + 4 * 2.0 ** -23) == 4
    assert p.relative_l2([1, 2, 3], [1, 2, 3.03]) == pytest.approx(0.00797, abs=1e-5)
    # Practice 6: arrival order of 2^24 and sixteen 1.0 values
    assert p.arrival_order_sweep()[0:6] == [16777216.0, 16777216.0, 16777220.0, 16777220.0, 16777220.0, 16777220.0]
    assert p.tree_sum_big_plus_ones() == 16777232.0 and 2.0 ** 24 + 16 == 16777232
    assert 5 * 2.0 ** -24 == pytest.approx(2.98e-7, abs=1e-9)               # pairwise bound for 17 values
    # Practice 7: 1,000 and 1,025 inputs with 256 threads per block
    assert p.tail_oob(1000, 256)[:2] == (4, 24) and p.tail_oob(1025, 256)[:2] == (5, 255)
    assert p.ci_exit_code(0, 25) == 0 and p.ci_exit_code(0, 25, 1) == 1
