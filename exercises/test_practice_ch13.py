"""Tests for Chapter 12 (`ch13` semantic ID): basic exercises and practice problems.
Run from the book root: `python3 -m pytest -q exercises/test_practice_ch13.py`

The expected values are the hand-worked values from the chapter text and the practice solutions, entered as literals.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex13_cute_dsl_python as ex  # noqa: E402
import practice_ch13 as p  # noqa: E402


# ================================================================ Basic exercises (Chapter 12 / ex13 module)
def test_ex13_layout_offsets():
    assert ex.idx2off(13, (4, 8), (8, 1)) == 11
    assert ex.idx2off(5, ((2, 2), 8), ((1, 16), 2)) == 3
    assert ex.compact_colex_stride((4, 8)) == (1, 4)
    assert ex.compact_colex_stride(((2, 2), 8)) == ((1, 2), 4)
    assert ex.idx2off(229, (32, 32), (32, 1)) == 167


def test_ex13_swizzle_and_banks():
    assert ex.swizzle(5, 0, 5, 167) == 162
    assert ex.column_read_ways(0, 0, 0) == 32
    assert ex.column_read_ways(5, 0, 5) == 1
    assert ex.column_read_ways(5, 0, 6) == 2


def test_ex13_local_tile_and_composition():
    tile, start, zipped = ex.local_tile_2d((32, 32), (32, 1), (16, 16), (1, 0))
    assert tile == ((16, 16), (32, 1)) and start == 512
    assert zipped == (((16, 16), (2, 2)), ((32, 1), (512, 16)))
    assert ex.compose_offsets((32, 32), (32, 1), (8, 4), (4, 1)) == ex.layout_offsets((8, 4), (128, 32))


def test_ex13_smem_budget():
    s = ex.stage_bytes(128, 128, 64)
    assert (s["a"], s["b"], s["ab"], s["expect_tx"]) == (16384, 16384, 32768, 32768)
    assert ex.auto_stages(32768, 16384) == 6
    assert ex.smem_total(128, 16384, 6, 32768) == 213120
    assert ex.ctas_per_sm_smem(213120) == 1
    # A smaller cap exposes the different K2 and K4 reserve policies.
    assert ex.persistent_stages(32768, 0, cap=230400) == 7
    assert ex.auto_stages(32768, 0, cap=230400) == 6
    assert ex.persistent_stages(32768, 0) == 7 and ex.smem_total(256, 0, 7, 32768) == 229632
    assert ex.smem_flop_per_byte(128, 128, 64, 32768) == 64


def test_ex13_tmem_alloc():
    assert [ex.tmem_alloc_columns(c) for c in (1, 32, 33, 128, 192, 256, 512)] == [32, 32, 64, 128, 256, 256, 512]
    with pytest.raises(ValueError):
        ex.tmem_alloc_columns(513)


def test_ex13_roofline():
    t = ex.kernel_table()
    assert t["K1"]["ai"] == pytest.approx(1 / 12)
    assert round(t["K1"]["bw"] / 1e9) == 5412 and ex.pct(t["K1"]["bw"], ex.BW_MEAS) == 80.5
    assert round(t["K1"]["t_min_mem"] * 1e6, 2) == 29.96
    assert round(t["K2a"]["ai"], 1) == 1365.3
    assert round(t["K2a"]["flops"] / 1e12, 1) == 1191.4 and ex.pct(t["K2a"]["flops"], ex.BF16_SPEC) == 53.0
    assert ex.pct(t["K2a"]["flops"], ex.BF16_MEAS) == 67.3
    assert round(t["K2b"]["flops"] / 1e12, 1) == 1458.2 and ex.pct(t["K2b"]["flops"], ex.BF16_MEAS) == 82.4
    assert round(t["K5b"]["ai"], 2) == 2621.44 and ex.pct(t["K5b"]["flops"], ex.NVFP4_SPEC) == 31.0
    assert t["K6"]["ai"] == 512 and round(t["K6"]["flops"] / 1e12, 1) == 127.5


def test_ex13_static_layout_model_and_overhead():
    static3 = ex.compile_static_add_one(3)
    assert static3([10, 11, 12, 13, 14]) == [11, 12, 13, 13, 14]       # The last two elements are not processed.
    assert ex.compile_dynamic_add_one()([10, 11, 12, 13, 14]) == [11, 12, 13, 14, 15]
    assert ex.dlpack_overhead_pct(3, 2, 37.20) == 16.1 and ex.dlpack_overhead_pct(3, 3, 37.20) == 24.2


def test_ex13_ncu_triage():
    assert ex.triage(ex.NCU_K2A) == "compute"
    assert ex.triage(ex.NCU_K4) == "l1tex"
    assert ex.triage(ex.NCU_K6) == "underfilled"
    assert ex.triage({**ex.NCU_K2A, "duration_us": 3.0}) == "launch"


# ================================================================ Practice problems
def test_practice_ch13_p1_k1_loads():
    assert p.p1_k1_loads() == {"contig_bytes": 16, "scalar_loads": 16, "v4_loads": 4,
                               "warp_bytes_scalar": 128, "warp_bytes_v4": 512}


def test_practice_ch13_p2_wrong_kernel():
    assert p.K1_EXPECTED == {"block": 128, "grid": 8192}
    assert p.p2_is_same_kernel(p.K1_NCU_REPORT) is False
    assert p.p2_filter_matches("elementwise", p.K1_NCU_REPORT["kernel"]) is True
    assert p.p2_filter_matches("elementwise_add_kernel", p.K1_NCU_REPORT["kernel"]) is False
    assert p.p2_filter_matches("elementwise_add_kernel", p.K1_PTX_ENTRY) is True


def test_practice_ch13_p3_smem_map():
    r = p.p3_smem_map()
    assert (r["a_stage"], r["b_stage"], r["stages"]) == (16384, 16384, 6)
    assert (r["b_start"], r["end"]) == (114816, 213120) and r["ncu_kbyte"] == pytest.approx(213.12)
    assert (r["cap_lo"], r["cap_hi"]) == (231424, 264192)
    assert r["stages_at_b300"] == 6 and r["remainder"] == 1024


def test_practice_ch13_p4_proxy_fence():
    assert p.P4_FIX["writer_proxy"] == "generic" and p.P4_FIX["reader_proxy"] == "async"
    assert p.P4_FIX["ptx"] == "fence.proxy.async.shared::cta"
    assert p.p4_order_ok(["sts", "fence", "bar", "tma_store"]) is True
    assert p.p4_order_ok(["sts", "bar", "tma_store"]) is False
    # regression: a barrier before the fence (sts, bar, fence, tma_store) must be rejected
    assert p.p4_order_ok(["sts", "bar", "fence", "tma_store"]) is False


def test_practice_ch13_p5_two_cta():
    r = p.p5_two_cta()
    assert (r["a"], r["b"], r["ab"], r["expect_tx"]) == (16384, 8192, 24576, 49152)
    assert r["stages"] == 8 and r["remainder"] == 1024 and r["total"] == 213248
    assert round(r["flop_per_b_2cta"], 1) == 85.3 and r["flop_per_b_1cta"] == 64
    assert round(r["ratio"], 2) == 1.33


def test_practice_ch13_p6_k4_triage():
    r = p.p6_k4()
    assert r["launch_bound"] is False and r["side"] == "memory" and r["layer"] == "L1TEX"
    assert round(r["stall_share"], 3) == 0.805
    assert r["suspect_count"] == 128 and r["stages_without"] == 7 and r["stages_with_tma_store"] == 6


def test_practice_ch13_p7_fmha_grid():
    r = p.p7_fmha()
    assert (r["tiles"], r["grid"], r["waves"]) == (128, 128, 0.86)
    assert r["regs_per_cta"] == 65536 and r["ctas_per_sm"] == 1 and r["occupancy"] == 0.25
    assert (r["s_min"], r["tiles_at_s_min"], r["rounds_at_s_min"], r["tail_ctas"]) == (1280, 160, 1.08, 12)
    assert p.p7_fmha(S=2048)["tiles"] == 256 and p.p7_fmha(S=2048)["grid"] == 148     # quiz question 4


def test_practice_ch13_p8_tmem():
    assert p.p8_tmem() == {"a_need": 192, "a_alloc": 256, "a_waste": 64, "b_need": 256, "b_alloc": 256,
                           "c_need": 512, "c_alloc": 512, "c_ctas": 1}


def test_practice_ch13_p9_k7_swizzle():
    r = p.p9_k7()
    assert (r["plain"], r["swizzled"], r["byte_addr"], r["xor"]) == (167, 162, 648, 2)
    assert (r["banks_plain"], r["banks_swz"]) == (1, 32)
    assert (r["noswz_wavefronts"], r["min_wavefronts"], r["noswz_conflicts"]) == (256, 32, 224)
    assert (r["swz_wavefronts"], r["swz_conflicts"]) == (32, 0)


def test_practice_ch13_p10_overhead():
    assert p.p10_overhead() == {"lo_us": 6.0, "hi_us": 9.0, "lo_pct": 16.1, "hi_pct": 24.2}
