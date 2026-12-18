# -*- coding: utf-8 -*-
"""Tests for Chapter 13: core problems and practice problems.
Run from the book root: `python -m pytest -q exercises/test_practice_ch13.py`

The expected values are the hand-worked values from Chapter 13 (`chapters/ch13.md`) and
`exercises/problems/ex13_python_native_cuda.md`, entered as literals.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex13_python_native_cuda as b  # noqa: E402
import practice_ch13 as p  # noqa: E402


# ================================================================ Core problems (problems/ex13_python_native_cuda.md)
def test_ex13_b1_fused_traffic():
    r = b.b1_fused_traffic()
    assert (r["bytes_per_elem"], r["flop_per_elem"], r["flop_per_byte"]) == (8, 6, 0.75)


def test_ex13_b2_stage_bytes():
    r = b.b2_stage_bytes()
    assert r["per_stage_bytes"] == 49152
    assert r["total_bytes"] == 147456
    assert r["total_kib"] == pytest.approx(144.0)
    assert 147472 - r["total_bytes"] == 16


def test_ex13_b3_out_of_range_reads():
    r = b.b3_out_of_range()
    assert r["per_row"] == 96
    assert r["elements"] == 393216
    assert r["bytes"] == 786432


def test_ex13_b4_blocks():
    assert b.b4_blocks(50000, 256) == 196
    assert b.b4_blocks(256, 256) == 1
    assert b.b4_blocks(257, 256) == 2


def test_ex13_b5_tile_width_and_padding():
    assert b.b5_next_pow2(4000) == 4096 and b.b5_padding(4000) == 96
    assert b.b5_next_pow2(5000) == 8192 and b.b5_padding(5000) == 3192
    assert b.b5_padding(4096) == 0


def test_ex13_b6_tile_intensity():
    assert b.b6_tile_ai(128, 256) == pytest.approx(85.333, abs=1e-3)


# ================================================================ Practice problems (Chapter 13, Practice 1 to 13)
def test_practice_ch13_p1_bytes_of_one_row():
    assert p.p1_row_bytes(4096) == 32768
    assert p.p1_row_kib(4096) == pytest.approx(32.0)


def test_practice_ch13_p2_bandwidth_and_occupancy():
    assert p.p2_rate_gbs(64, 32, 32) == pytest.approx(3000.0, abs=0.1)
    assert p.p2_rate_gbs(64, 36, 100) == pytest.approx(1000.0, abs=0.1)
    assert p.p2_duration_ratio(100, 32) == pytest.approx(3.125, abs=0.005)
    traffic_ratio = (64 + 36) / (64 + 32)
    assert p.p2_duration_ratio(100, 32) > traffic_ratio
    assert traffic_ratio == pytest.approx(25 / 24)
    assert p.ctas_per_sm(33, 128) == 12  # 1,056 rounds to 1,280 registers per warp.
    assert p.occupancy_percent(77, 128) == pytest.approx(37.50)
    assert p.occupancy_percent(255, 256) == pytest.approx(12.50)


def test_practice_ch13_p3_sixteen_byte_loads():
    assert p.p3_values_per_load() == 8
    assert p.p3_elements_per_thread(4096, 128) == 32
    assert p.p3_loads_per_tensor(4096, 128) == 4
    assert p.p3_total_loads(3, 4096, 128) == 12


def test_practice_ch13_p4_register_change():
    assert p.p4_blocks_and_occupancy(77, 128) == (6, pytest.approx(37.50))
    assert p.p4_blocks_and_occupancy(64, 128) == (8, pytest.approx(50.00))
    assert p.p4_blocks_and_occupancy(203, 128) == (2, pytest.approx(12.50))
    assert 50.0 / 37.5 == pytest.approx(1.333, abs=1e-3)


def test_practice_ch13_p5_byte_model():
    assert p.p5_bytes_per_call(4096, 4096) == 134242304
    assert p.p5_rate_gbs(p.p5_bytes_per_call(4096, 4096), 32) == pytest.approx(4195.072, abs=0.1)
    assert p.p5_rate_gbs(4 * 4096 ** 2, 32) == pytest.approx(2097.152, abs=0.1)


def test_practice_ch13_p6_divisor_bug():
    assert p.p6_mean_factor(4000, 4096) == pytest.approx(0.9765625)
    assert (1.0 - p.p6_mean_factor(4000, 4096)) * 100.0 == pytest.approx(2.34, abs=0.01)
    assert p.p6_rstd_factor(4000, 4096) == pytest.approx(1.01193, abs=1e-5)
    assert p.p6_y_error_percent(4000, 4096) == pytest.approx(1.19, abs=0.01)
    assert p.p6_y_factor(0.0) == 1.0
    assert p.p6_y_factor(1.0) == pytest.approx(1.0119, abs=1e-4)
    # At D = 4096 the tile width equals D, so the divisor is right and the error is zero.
    assert p.p6_rstd_factor(4096, 4096) == 1.0


def test_practice_ch13_p7_padding_and_time_ratio():
    assert p.p7_tile_cols(5000) == 8192
    assert p.p7_padding_share_percent(5000) == pytest.approx(38.96, abs=0.01)
    assert p.p7_time_ratio(96, 64) == pytest.approx(1.5, abs=0.001)


def test_practice_ch13_p8_copy_gap():
    n_bytes = p.p8_bytes_per_copy()
    assert n_bytes == 536870912
    assert n_bytes / p.MIB == pytest.approx(512.0)
    assert n_bytes / 1e6 == pytest.approx(536.87, abs=0.01)
    assert p.p8_rate_gbs(n_bytes, 0.25) == pytest.approx(2147.484, abs=0.1)
    assert p.p8_rate_gbs(n_bytes, 2) == pytest.approx(268.435, abs=0.05)
    assert p.p8_time_ratio(2, 0.25) == pytest.approx(8, abs=0.001)


def test_practice_ch13_p9_gemm_tflops():
    flop = p.p9_gemm_flop(4096, 4096, 4096)
    assert flop == 137438953472
    assert p.p9_tflops(flop, 128) == pytest.approx(1073.742, abs=0.1)
    assert p.p9_tflops(flop, 80) == pytest.approx(1717.987, abs=0.1)
    assert p.p9_share_percent(128, 80) == pytest.approx(62.5, abs=0.05)


def test_practice_ch13_p10_attention_flop():
    flop = p.p10_attention_flop(4, 32, 4096, 64)
    assert flop == 549755813888
    assert flop / 1e9 == pytest.approx(549.8, abs=0.05)
    assert p.p9_tflops(flop, 800) == pytest.approx(687.195, abs=0.1)
    assert p.p9_tflops(flop, 500) == pytest.approx(1099.512, abs=0.1)
    assert p.p10_share_percent(800, 500) == pytest.approx(62.5, abs=0.05)


def test_practice_ch13_p11_warp_sum_shuffles():
    assert p.p11_shuffle_offsets(32) == [16, 8, 4, 2, 1]
    assert len(p.p11_shuffle_offsets(32)) == 5
    assert p.p11_lane_zero_trace() == [18, 52, 120, 256, 528]
    assert p.p11_atomic_adds_per_block(256) == 8
    assert p.p11_atomic_adds_per_block(1024) == 32


def test_practice_ch13_p12_tile_load_to_sass():
    assert p.p12_tile_bytes(4096, 2) == 8192
    assert p.p12_lds128_passes(8192, 256, 16) == 2


def test_practice_ch13_p13_first_warp():
    assert p.p13_first_warp_includes(511) == (False, True)
    assert p.p13_first_warp_includes(512) == (True, False)
    assert p.p13_first_warp_includes(513) == (True, False)
    rows = [p.p13_first_warp_includes(c) for c in range(4096)]
    assert tuple(map(sum, zip(*rows))) == (512, 512)
    with pytest.raises(ValueError):
        p.p13_first_warp_includes(4096)


def test_practice_ch13_chapter_key_numbers():
    # Verify default inputs as well as the explicit calls in each problem.
    assert p.p1_row_bytes() == 32_768 and p.p1_row_kib() == 32
    assert p.p2_rate_gbs(64, 32, 32) == 3000
    assert p.p2_duration_ratio(100, 32) == 3.125
    assert p.p3_loads_per_tensor() == 4 and p.p3_total_loads() == 12
    assert p.p4_blocks_and_occupancy(77)[0] == 6 and p.p4_blocks_and_occupancy(64)[0] == 8
    assert p.p5_rate_gbs(p.p5_bytes_per_call(), 32) == pytest.approx(4195.072)
    assert p.p6_mean_factor() == pytest.approx(0.9766, abs=5e-5)
    assert p.p6_y_error_percent() == pytest.approx(1.19, abs=0.005)
    assert p.p7_tile_cols() == 8192 and p.p7_padding_share_percent() == pytest.approx(38.96, abs=0.01)
    assert p.p7_time_ratio() == 1.5 and p.p8_time_ratio() == 8
    assert p.p8_rate_gbs(p.p8_bytes_per_copy(), 0.25) == pytest.approx(2147.483648)
    assert p.p9_tflops(p.p9_gemm_flop(), 128) == pytest.approx(1073.741824)
    assert p.p9_share_percent() == 62.5
    assert p.p10_attention_flop() == 549755813888 and p.p10_share_percent() == 62.5
    assert p.p11_shuffle_offsets() == [16, 8, 4, 2, 1] and p.p11_atomic_adds_per_block() == 8
    assert p.p12_tile_bytes() == 8192 and p.p12_lds128_passes() == 2
    assert p.p13_first_warp_includes(0) == (True, True)
    assert p.p13_first_warp_includes(4095) == (False, False)
