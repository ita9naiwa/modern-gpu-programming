# -*- coding: utf-8 -*-
"""Tests for Chapter 17: ex17_gpu_compiler_internals and Practice Problems 1-12."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex17_gpu_compiler_internals as ex  # noqa: E402
import practice_ch17 as p  # noqa: E402


def test_practice_ch17_p1_nvptx_addrspaces():
    tbl = p.p1_nvptx_addrspaces()
    assert tbl[0]["bits_shortptr"] == 64 and tbl[0]["load_sass"] == "LD.E"
    assert tbl[1]["bits_shortptr"] == 64 and tbl[1]["load_sass"] == "LDG.E"
    assert tbl[3]["bits_shortptr"] == 32 and tbl[3]["load_sass"] == "LDS"
    assert tbl[4]["bits_shortptr"] == 32 and tbl[4]["load_sass"] == "LDCU"
    assert tbl[5]["bits_shortptr"] == 32 and tbl[5]["load_sass"] == "LDL"
    assert tbl[6]["bits_shortptr"] == 32 and tbl[6]["load_sass"] == "LDTM"
    assert tbl[7]["bits_shortptr"] == 32 and tbl[7]["load_sass"] == "LDS"


def test_practice_ch17_p2_decode_four_word1():
    rows = p.p2_decode_four_word1()
    assert len(rows) == 4
    assert rows[0]["stall"] == 7 and rows[0]["wrt"] == "SB1" and rows[0]["wait"] == []
    assert rows[1]["stall"] == 13 and rows[1]["yield"] is True and rows[1]["wait"] == ["SB1"]
    assert rows[2]["stall"] == 1 and rows[2]["wait"] == ["SB2"]
    assert rows[3]["stall"] == 2 and rows[3]["reuse"] == ["src0"]


def test_practice_ch17_p3_gf2_tiers():
    res = p.p3_gf2_tier_classification()
    assert res["pair_A"]["tier"] == 1
    assert res["pair_B"]["tier"] == 2
    assert res["pair_C"]["tier"] == 3
    # Verify identity is Tier 0
    I6 = np.eye(6, dtype=np.int64)
    assert ex.classify_convert_layout_gf2(I6, I6, 1, 2, 3)["tier"] == 0


def test_practice_ch17_p4_maxnreg_3_ctas():
    res = p.p4_maxnreg_for_3_ctas_per_sm(256)
    assert res["target_maxnreg"] == 80
    assert res["occ_at_80"]["ctas_per_sm"] == 3
    assert res["occ_at_80"]["occupancy_pct"] == pytest.approx(37.5)
    assert res["occ_at_88"]["ctas_per_sm"] == 2


def test_practice_ch17_p5_cute_tmem_address():
    res = p.p5_cute_tmem_address(95, 192)
    assert res["offset_dec"] == 6_226_112
    assert res["offset_hex"] == "0x005f00c0"
    assert ex.cute_tmem_offset(37, 96) == 0x00250060


def test_practice_ch17_p6_divisibility():
    d16 = p.p6_divisibility_vector_width(16, 2)
    d1 = p.p6_divisibility_vector_width(1, 2)
    assert d16["max_bytes"] == 16 and d16["size_per_thread"] == 8 and d16["sass"] == "LDG.E.128"
    assert d1["max_bytes"] == 2 and d1["size_per_thread"] == 1 and d1["sass"] == "LDG.E.U16"


def test_practice_ch17_p7_addrspacecast():
    res = p.p7_addrspacecast_damage()
    assert (res["generic_cost"], res["disjoint_cost"]) == (40, 9)
    assert res["speedup"] == pytest.approx(40 / 9)
    assert p.p7_addrspacecast_damage(iterations=16, fixed_cost=0)["speedup"] == 16
    assert res["generic_lds"] == 32 and res["disjoint_lds"] == 1


def test_practice_ch17_p8_2d_packing():
    res = p.p8_2d_smem_tmem_packing()
    # K_stage0 [1,5] and K_stage1 [6,10] do not overlap -> reuse 32 KiB slot -> peak 96 KiB
    assert res["smem_peak_bytes"] == 98_304
    assert res["smem_fits_b300"] is True
    # S_acc [1,4] and P_tmem [4,7] overlap at op 4 -> 256 + 128 + 128 = 512 cols
    assert res["tmem_peak_cols"] == 512
    assert res["tmem_fits_b300"] is True


def test_practice_ch17_p9_epilogue_ldtm_vs_tma():
    res = p.p9_epilogue_ldtm_vs_tma()
    assert res["tile_bytes"] == 65_536
    assert res["pass_bytes"] == 16_384
    assert res["mono_occ_pct"] == pytest.approx(12.5)
    assert res["chunk_occ_pct"] == pytest.approx(75.0)


def test_practice_ch17_p10_register_occupancy():
    res = p.p10_register_occupancy()
    for name, regs, ctas, occ in (("A", 64, 8, 50.0), ("B", 80, 6, 37.5), ("C", 256, 1, 12.5)):
        assert res[name]["alloc_regs_per_thread"] == regs
        assert res[name]["ctas_per_sm"] == ctas
        assert res[name]["occupancy_pct"] == pytest.approx(occ)


def test_practice_ch17_p11_scoreboard_linter():
    res = p.p11_scoreboard_linter_demo()
    assert res["total_insts"] == 4
    assert len(res["resolved_events"]) == 2
    assert res["resolved_events"][0]["sb"] == "SB1"
    assert res["resolved_events"][0]["producer_pc"] == 0x0010
    assert res["resolved_events"][0]["consumer_pc"] == 0x0050
    assert res["resolved_events"][1]["sb"] == "SB2"
    assert res["resolved_events"][1]["producer_pc"] == 0x0210
    assert res["resolved_events"][1]["consumer_pc"] == 0x0320


@pytest.mark.parametrize("width", [256, 257])
def test_practice_ch17_p12_chunked_row_max(width):
    tile = np.random.default_rng(17).standard_normal((128, width)).astype(np.float32)
    tile[0] = -np.abs(tile[0]) - 1
    tile[1, -1] = 100
    np.testing.assert_array_equal(p.p12_chunked_row_max(tile), tile.max(axis=1))
    np.testing.assert_array_equal(p.p12_chunked_row_max(tile, 7), tile.max(axis=1))
    with pytest.raises(ValueError):
        p.p12_chunked_row_max(tile, 0)
