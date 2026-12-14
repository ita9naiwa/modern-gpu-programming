# -*- coding: utf-8 -*-
"""Tests for Chapter 13 (`ch14` semantic ID): core problems and practice problems.
Run from the book root: `python -m pytest -q exercises/test_practice_ch14.py`

The expected values are the hand-worked values from Chapter 13 (`chapters/ch13.tex`) and
`exercises/problems/ex14_python_native_cuda.md`, entered as literals.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex14_python_native_cuda as b  # noqa: E402
import practice_ch14 as p  # noqa: E402


# ================================================================ Core problems (problems/ex14_python_native_cuda.md)
def test_ex14_b1_fused_traffic():
    r = b.b1_fused_traffic()
    assert (r["bytes_per_elem"], r["flop_per_elem"], r["flop_per_byte"]) == (8, 6, 0.75)


def test_ex14_b2_stage_bytes():
    r = b.b2_stage_bytes()
    assert r["per_stage_bytes"] == 49152
    assert r["total_bytes"] == 147456
    assert r["total_kib"] == pytest.approx(144.0)
    assert 147472 - r["total_bytes"] == 16


def test_ex14_b3_out_of_range_reads():
    r = b.b3_out_of_range()
    assert r["per_row"] == 96
    assert r["elements"] == 393216
    assert r["bytes"] == 786432


def test_ex14_b4_blocks():
    assert b.b4_blocks(50000, 256) == 196
    assert b.b4_blocks(256, 256) == 1
    assert b.b4_blocks(257, 256) == 2


def test_ex14_b5_tile_width_and_padding():
    assert b.b5_next_pow2(4000) == 4096 and b.b5_padding(4000) == 96
    assert b.b5_next_pow2(5000) == 8192 and b.b5_padding(5000) == 3192
    assert b.b5_padding(4096) == 0


def test_ex14_b6_tile_intensity():
    assert b.b6_tile_ai(128, 256) == pytest.approx(85.333, abs=1e-3)


# ================================================================ Practice problems (Chapter 13, Practice 1 to 13)
def test_practice_ch14_p1_bytes_of_one_row():
    assert p.p1_row_bytes(4096) == 32768
    assert p.p1_row_kib(4096) == pytest.approx(32.0)


def test_practice_ch14_p2_two_ncu_reports():
    assert p.p2_rate_gbs(67.13, 20.94, 28.67) == pytest.approx(3071.9, abs=0.1)
    assert p.p2_rate_gbs(67.15, 24.84, 112.67) == pytest.approx(816.5, abs=0.1)
    assert p.p2_duration_ratio(112.67, 28.67) == pytest.approx(3.93, abs=0.005)
    assert p.p2_duration_ratio(112.67, 28.67) < 4.0
    assert 24.84 - 20.94 == pytest.approx(3.90)
    assert p.ctas_per_sm(33, 128) == 12  # 1,056 rounds to 1,280 registers per warp.
    assert p.occupancy_percent(77, 128) == pytest.approx(37.50)
    assert p.occupancy_percent(255, 256) == pytest.approx(12.50)


def test_practice_ch14_p3_sixteen_byte_loads():
    assert p.p3_values_per_load() == 8
    assert p.p3_elements_per_thread(4096, 128) == 32
    assert p.p3_loads_per_tensor(4096, 128) == 4
    assert p.p3_total_loads(3, 4096, 128) == 12


def test_practice_ch14_p4_register_change():
    assert p.p4_blocks_and_occupancy(77, 128) == (6, pytest.approx(37.50))
    assert p.p4_blocks_and_occupancy(64, 128) == (8, pytest.approx(50.00))
    assert p.p4_blocks_and_occupancy(203, 128) == (2, pytest.approx(12.50))
    assert 50.0 / 37.5 == pytest.approx(1.333, abs=1e-3)


def test_practice_ch14_p5_byte_model():
    assert p.p5_bytes_per_call(4096, 4096) == 134242304
    assert p.p5_rate_gbs(p.p5_bytes_per_call(4096, 4096), 24.016) == pytest.approx(5589.7, abs=0.1)
    assert p.p5_rate_gbs(p.p5_bytes_per_call(4096, 4096) / 2, 24.016) == pytest.approx(2794.9, abs=0.1)


def test_practice_ch14_p6_divisor_bug():
    assert p.p6_mean_factor(4000, 4096) == pytest.approx(0.9765625)
    assert (1.0 - p.p6_mean_factor(4000, 4096)) * 100.0 == pytest.approx(2.34, abs=0.01)
    assert p.p6_rstd_factor(4000, 4096) == pytest.approx(1.01193, abs=1e-5)
    assert p.p6_y_error_percent(4000, 4096) == pytest.approx(1.19, abs=0.01)
    assert p.p6_y_factor(0.0) == 1.0
    assert p.p6_y_factor(1.0) == pytest.approx(1.0119, abs=1e-4)
    # At D = 4096 the tile width equals D, so the divisor is right and the error is zero.
    assert p.p6_rstd_factor(4096, 4096) == 1.0


def test_practice_ch14_p7_padding_and_time_ratio():
    assert p.p7_tile_cols(5000) == 8192
    assert p.p7_padding_share_percent(5000) == pytest.approx(38.96, abs=0.01)
    assert p.p7_time_ratio(96.926, 70.547) == pytest.approx(1.374, abs=0.001)


def test_practice_ch14_p8_copy_gap():
    n_bytes = p.p8_bytes_per_copy()
    assert n_bytes == 536870912
    assert n_bytes / p.MIB == pytest.approx(512.0)
    assert n_bytes / 1e6 == pytest.approx(536.87, abs=0.01)
    assert p.p8_rate_gbs(n_bytes, 0.1964) == pytest.approx(2733.6, abs=0.1)
    assert p.p8_rate_gbs(n_bytes, 2.2694) == pytest.approx(236.6, abs=0.05)
    assert p.p8_time_ratio(2.2694, 0.1964) == pytest.approx(11.555, abs=0.001)


def test_practice_ch14_p9_gemm_tflops():
    flop = p.p9_gemm_flop(4096, 4096, 4096)
    assert flop == 137438953472
    assert p.p9_tflops(flop, 124.408) == pytest.approx(1104.7, abs=0.1)
    assert p.p9_tflops(flop, 78.904) == pytest.approx(1741.9, abs=0.1)
    assert p.p9_share_percent(124.408, 78.904) == pytest.approx(63.4, abs=0.05)


def test_practice_ch14_p10_attention_flop():
    flop = p.p10_attention_flop(4, 32, 4096, 64)
    assert flop == 549755813888
    assert flop / 1e9 == pytest.approx(549.8, abs=0.05)
    assert p.p9_tflops(flop, 788.435) == pytest.approx(697.3, abs=0.1)
    assert p.p9_tflops(flop, 519.901) == pytest.approx(1057.4, abs=0.1)
    assert p.p10_share_percent(788.435, 519.901) == pytest.approx(65.9, abs=0.05)


def test_practice_ch14_p11_warp_sum_shuffles():
    assert p.p11_shuffle_offsets(32) == [16, 8, 4, 2, 1]
    assert len(p.p11_shuffle_offsets(32)) == 5
    assert p.p11_atomic_adds_per_block(256) == 8
    assert p.p11_atomic_adds_per_block(1024) == 32


def test_practice_ch14_p12_tile_load_to_sass():
    assert p.p12_tile_bytes(4096, 2) == 8192
    assert p.p12_lds128_passes(8192, 256, 16) == 2


def test_practice_ch14_p13_hopper_team_panel_a():
    assert p.p13_score(p.P13_CUDACORE_HOPPER) == 36
    assert p.p13_score(p.P13_CUTILE_HOPPER) == 18
    assert p.p13_max_score() == 42


def test_practice_ch14_chapter_key_numbers():
    # Key numbers of the chapter practice section, entered as literals and checked against the module.
    assert p.p1_row_bytes(4096) == 32768 and p.p1_row_kib(4096) == pytest.approx(32.0)              # P1
    assert p.p2_rate_gbs(67.13, 20.94, 28.67) == pytest.approx(3071.9, abs=0.1)                     # P2: 3.07 TB/s
    assert p.p2_duration_ratio(112.67, 28.67) == pytest.approx(3.93, abs=0.005)                     # P2(b)
    assert p.p3_loads_per_tensor(4096, 128) == 4 and p.p3_total_loads(3, 4096, 128) == 12           # P3
    assert p.p4_blocks_and_occupancy(77, 128)[0] == 6 and p.p4_blocks_and_occupancy(64, 128)[0] == 8  # P4
    assert p.p5_bytes_per_call(4096, 4096) == 134242304                                             # P5(b)
    assert p.p5_rate_gbs(p.p5_bytes_per_call(4096, 4096), 24.016) == pytest.approx(5589.7, abs=0.1)  # P5(b), chapter prints 5589.6 from 134.24 MB
    assert p.p6_mean_factor(4000, 4096) == pytest.approx(0.9766, abs=5e-5)                          # P6(a)
    assert p.p6_y_error_percent(4000, 4096) == pytest.approx(1.19, abs=0.005)                       # P6(c)
    assert p.p7_tile_cols(5000) == 8192 and p.p7_padding_share_percent(5000) == pytest.approx(38.96, abs=0.01)  # P7
    assert p.p7_time_ratio(96.926, 70.547) == pytest.approx(1.37, abs=0.005)                        # P7(b)
    assert p.p8_bytes_per_copy() == 536870912 and p.p8_rate_gbs(536870912, 0.1964) == pytest.approx(2733.6, abs=0.1)  # P8
    assert p.p8_time_ratio(2.2694, 0.1964) == pytest.approx(11.55, abs=0.005)                       # P8(c)
    assert p.p9_gemm_flop(4096, 4096, 4096) == 137438953472                                         # P9(a)
    assert p.p9_tflops(137438953472, 124.408) == pytest.approx(1104.7, abs=0.1)                     # P9(b)
    assert p.p9_share_percent(124.408, 78.904) == pytest.approx(63.4, abs=0.05)                     # P9(c)
    assert p.p10_attention_flop(4, 32, 4096, 64) == 549755813888                                    # P10(a)
    assert p.p10_share_percent(788.435, 519.901) == pytest.approx(65.9, abs=0.05)                   # P10(c)
    assert p.p11_shuffle_offsets(32) == [16, 8, 4, 2, 1] and p.p11_atomic_adds_per_block(256) == 8  # P11
    assert p.p12_tile_bytes(4096, 2) == 8192 and p.p12_lds128_passes(8192, 256, 16) == 2           # P12
    assert p.p13_score(p.P13_CUDACORE_HOPPER) == 36 and p.p13_max_score() == 42                     # P13(a)
