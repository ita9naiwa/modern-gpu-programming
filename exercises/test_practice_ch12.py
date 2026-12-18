"""Tests for Chapter 12: practice problems.
Run from the book root: `python3 -m pytest -q exercises/test_practice_ch12.py`

The expected values are the hand-worked values from the chapter text and the practice solutions, entered as literals.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch12 as p  # noqa: E402


# ================================================================ Practice problems
def test_practice_ch12_p1_k1_loads():
    assert p.p1_k1_loads() == {"contig_bytes": 16, "scalar_loads": 16, "v4_loads": 4,
                               "warp_bytes_scalar": 128, "warp_bytes_v4": 512}


def test_practice_ch12_p2_wrong_kernel():
    assert p.K1_EXPECTED == {"block": 128, "grid": 8192}
    assert p.p2_is_same_kernel(p.K1_CANDIDATE) is False
    assert p.p2_filter_matches("elementwise", p.K1_CANDIDATE["kernel"]) is True
    assert p.p2_filter_matches("elementwise_add_kernel", p.K1_CANDIDATE["kernel"]) is False
    assert p.p2_filter_matches("elementwise_add_kernel", p.K1_NAME) is True


def test_practice_ch12_p3_smem_map():
    r = p.p3_smem_map()
    assert (r["a_stage"], r["b_stage"], r["stages"]) == (16384, 16384, 6)
    assert (r["b_start"], r["end"]) == (114816, 213120) and r["decimal_kb"] == pytest.approx(213.12)
    assert (r["cap_lo"], r["cap_hi"]) == (231424, 264192)
    assert r["stages_at_capacity"] == 6 and r["remainder"] == 1024


def test_practice_ch12_p4_proxy_fence():
    assert p.P4_FIX["writer_proxy"] == "generic" and p.P4_FIX["reader_proxy"] == "async"
    assert p.P4_FIX["ptx"] == "fence.proxy.async.shared::cta"
    assert p.p4_order_ok(["sts", "fence", "bar", "tma_store"]) is True
    assert p.p4_order_ok(["sts", "bar", "tma_store"]) is False
    # regression: a barrier before the fence (sts, bar, fence, tma_store) must be rejected
    assert p.p4_order_ok(["sts", "bar", "fence", "tma_store"]) is False


def test_practice_ch12_p5_two_cta():
    r = p.p5_two_cta()
    assert (r["a"], r["b"], r["ab"], r["expect_tx"]) == (16384, 8192, 24576, 49152)
    assert r["stages"] == 8 and r["remainder"] == 1024 and r["total"] == 213248
    assert round(r["flop_per_b_2cta"], 1) == 85.3 and r["flop_per_b_1cta"] == 64
    assert round(r["ratio"], 2) == 1.33


def test_practice_ch12_p6_k4_triage():
    r = p.p6_k4()
    assert r["launch_bound"] is False and r["side"] == "memory" and r["layer"] == "L1TEX"
    assert round(r["stall_share"], 3) == 0.800
    assert r["suspect_count"] == 128 and r["stages_without"] == 7 and r["stages_with_tma_store"] == 6


def test_practice_ch12_p7_fmha_grid():
    r = p.p7_fmha()
    assert (r["tiles"], r["grid"], r["waves"]) == (128, 128, 0.86)
    assert r["regs_per_cta"] == 65536 and r["ctas_per_sm"] == 1 and r["occupancy"] == 0.25
    assert (r["s_min"], r["tiles_at_s_min"], r["rounds_at_s_min"], r["tail_ctas"]) == (1280, 160, 1.08, 12)
    assert p.p7_fmha(S=2048)["tiles"] == 256 and p.p7_fmha(S=2048)["grid"] == 148     # quiz question 4


def test_practice_ch12_p8_tmem():
    assert p.p8_tmem() == {"a_need": 192, "a_alloc": 256, "a_waste": 64, "b_need": 256, "b_alloc": 256,
                           "c_need": 512, "c_alloc": 512, "c_ctas": 1}


def test_practice_ch12_p9_k7_swizzle():
    r = p.p9_k7()
    assert (r["plain"], r["swizzled"], r["byte_addr"], r["xor"]) == (167, 162, 648, 2)
    assert (r["banks_plain"], r["banks_swz"]) == (1, 32)
    assert (r["noswz_wavefronts"], r["min_wavefronts"], r["noswz_conflicts"]) == (256, 32, 224)
    assert (r["swz_wavefronts"], r["swz_conflicts"]) == (32, 0)


def test_practice_ch12_p10_overhead():
    assert p.p10_overhead() == {"lo_us": 6.0, "hi_us": 9.0, "lo_pct": 15.0, "hi_pct": 22.5}
    assert p.p10_overhead(200) == {"lo_us": 6.0, "hi_us": 9.0, "lo_pct": 3.0, "hi_pct": 4.5}
