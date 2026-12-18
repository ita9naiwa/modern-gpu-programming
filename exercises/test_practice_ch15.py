# -*- coding: utf-8 -*-
"""Tests for Chapter 15: core exercise module (`ex15_moe_nvfp4_grouped_gemm`) and Practice Problems 1-12 (`practice_ch15`).

Run from the book root:
    python3 -m pytest -q exercises/test_practice_ch15.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex15_moe_nvfp4_grouped_gemm as ex  # noqa: E402
import practice_ch15 as p  # noqa: E402


# ================================================================ Core exercises (ex15_moe_nvfp4_grouped_gemm)
def test_ex15_moe_weight_footprint():
    bf16 = ex.moe_weight_footprint(128, 4096, 1536, L=48, fmt="bf16")
    nvfp4 = ex.moe_weight_footprint(128, 4096, 1536, L=48, fmt="nvfp4")
    assert bf16["params_per_expert"] == 18_874_368
    assert bf16["total_params"] == 115_964_116_992
    assert bf16["gib"] == pytest.approx(216.00)
    assert nvfp4["gib"] == pytest.approx(60.75)
    assert round(bf16["gib"] / nvfp4["gib"], 2) == 3.56
    assert nvfp4["free_hbm_gib"] == pytest.approx(207.85)
    assert nvfp4["fits_single_b300"] is True


def test_ex15_active_experts_and_roofline():
    assert round(ex.active_experts_expected(16, 8, 128), 1) == 82.4
    dec_bf16 = ex.moe_roofline_stats(16, 8, 128, 4096, 1536, active_experts=80, fmt="bf16")
    dec_nvfp4 = ex.moe_roofline_stats(16, 8, 128, 4096, 1536, active_experts=80, fmt="nvfp4")
    assert round(dec_bf16["weight_mib"], 1) == 2880.0
    assert round(dec_bf16["decode_floor_us"], 1) == 471.9
    assert round(dec_bf16["ai_weight_only"], 2) == 1.60
    assert round(dec_nvfp4["weight_mib"], 1) == 810.0
    assert round(dec_nvfp4["decode_floor_us"], 1) == 132.7
    assert round(dec_nvfp4["ai_weight_only"], 2) == 5.69

    pre_bf16 = ex.moe_roofline_stats(8192, 8, 128, 4096, 1536, active_experts=128, fmt="bf16")
    pre_nvfp4 = ex.moe_roofline_stats(8192, 8, 128, 4096, 1536, active_experts=128, fmt="nvfp4")
    assert round(pre_bf16["ai_full"], 1) == 380.0
    assert round(pre_nvfp4["ai_weight_only"], 1) == 1820.4
    assert round(pre_nvfp4["ai_fc1"], 1) == 1129.9
    assert round(pre_nvfp4["ai_fc2"], 1) == 788.0
    assert round(pre_nvfp4["ai_full"], 1) == 987.2


def test_ex15_dsv3_grouped_topk():
    logits = [-1.5, 0.0, 1.0, -0.5, -105.0, -108.0, -2.0, -3.0]
    bias = [0.05, -0.10, -0.20, 0.15, 0.90, 0.85, 0.00, 0.00]
    guarded = ex.dsv3_grouped_topk(logits, bias, n_group=2, topk_group=1, topk=2, eps=1e-20)
    unguarded = ex.dsv3_grouped_topk(logits, bias, n_group=2, topk_group=1, topk=2, eps=None)
    assert float(guarded["s"][4]) == 0.0 and float(guarded["s"][5]) == 0.0
    assert round(float(guarded["group_scores"][0]), 4) == 1.0586
    assert round(float(guarded["group_scores"][1]), 4) == 1.7500
    assert guarded["topk_idx"].tolist() == [4, 5]
    assert np.all(np.isnan(unguarded["weights"]))
    assert guarded["weights"].tolist() == [0.0, 0.0]


def test_ex15_moe_padding_bounds():
    counts = [310, 0, 45, 128, 19, 512, 3, 7]
    reg = ex.moe_padding_bounds(counts, T=512, K=2, tile_m=128)
    swap = ex.moe_padding_bounds(counts, T=512, K=2, tile_m=16)
    assert reg["R"] == 1024
    assert reg["offs"] == [0, 310, 310, 355, 483, 502, 1014, 1017]
    assert reg["padded_counts"] == [384, 0, 128, 128, 128, 512, 128, 128]
    assert reg["m_post_pad"] == 1536 and reg["num_tiles"] == 12
    assert round(reg["padding_overhead_pct"], 1) == 50.0
    assert reg["m_alloc"] == 2040
    assert swap["m_post_pad"] == 1072 and round(swap["padding_overhead_pct"], 1) == 4.7


def test_ex15_nvfp4_quantize_block16():
    blk = [0.18, -0.42, 0.75, -1.10, 0.33, 0.62, -0.88, 1.25, -0.15, 0.51, -0.94, 0.44, -0.29, 0.83, -0.67, 9.60]
    nv = ex.nvfp4_quantize_block16(blk, tensor_amax=48.0)
    mx = ex.mxfp4_quantize_block_ref(blk)
    assert nv["s_enc"] == 56.0 and round(nv["s_raw"], 1) == 89.6 and nv["s_ue4m3"] == 88.0
    assert nv["s_real"] == pytest.approx(88.0 / 56.0)
    assert round(nv["sqnr_db"], 2) == 20.51
    assert mx["scale"] == 2.0 and round(mx["sqnr_db"], 2) == 14.12
    assert round(nv["sqnr_db"] - mx["sqnr_db"], 2) == 6.39


def test_ex15_sm103_circular_smem_and_tmem():
    trace = ex.sm103_circular_smem_trace()
    assert len(trace) == 8
    assert [r["mma_idx"] for r in trace if r["straddle"]] == [2, 5]
    assert (trace[2]["cur_buf"], trace[2]["cur_start"], trace[2]["cur_end"], trace[2]["next_buf"], trace[2]["next_end"]) == (0, 96, 128, 1, 16)
    assert (trace[5]["cur_buf"], trace[5]["cur_start"], trace[5]["cur_end"], trace[5]["next_buf"], trace[5]["next_end"]) == (1, 112, 128, 2, 32)
    for m in range(128):
        for k in range(64):
            assert ex.sf_atom_offset_sm100(m, k) == ex.sf_atom_offset_sm103(m, k)
    ledger = ex.sm103_tmem_ledger()
    assert (ledger["acc_cols"], ledger["sfa_cols"], ledger["sfb_cols"], ledger["total_cols"], ledger["alloc_cols"]) == (256, 12, 24, 292, 512)


# ================================================================ Practice problems 1-12 (practice_ch15)
def test_practice_ch15_p1_storage_and_bw_floor():
    r = p.p1_storage_and_bw_floor()
    assert r["bf16"]["mib"] == pytest.approx(3072.0) and r["bf16"]["gib"] == pytest.approx(3.0)
    assert r["mxfp8"]["mib"] == pytest.approx(1584.0)
    assert r["mxfp4"]["mib"] == pytest.approx(816.0)
    assert r["nvfp4"]["global_scale_bytes"] == 512
    assert r["nvfp4"]["bytes"] == 905_970_176
    assert round(r["bf16"]["all_experts_floor_us"], 2) == 503.32
    assert round(r["nvfp4"]["all_experts_floor_us"], 2) == 141.56


def test_practice_ch15_p2_hand_quantize_nvfp4():
    r = p.p2_hand_quantize_nvfp4()
    assert r["s_enc"] == pytest.approx(2688.0 / 36.0)
    assert round(r["s_raw"], 1) == 89.6 and r["s_ue4m3"] == 88.0
    assert r["s_real"] == pytest.approx(88.0 * 36.0 / 2688.0)
    assert r["rounded_e2m1"][4] == 1.0 and r["exact_e2m1"][4] == 0.5
    assert round(r["sqnr_rounded_db"], 2) == 23.97
    assert round(r["sqnr_exact_db"], 2) == 23.83


def test_practice_ch15_p3_dsv3_grouped_router_16():
    r = p.p3_dsv3_grouped_router_16()
    assert r["normal_groups"] == [0, 1]
    assert r["normal_weight_sum"] == pytest.approx(2.5, abs=1e-5)
    assert r["underflow_groups"] == [2, 3]
    assert r["underflow_affinities"] == [0.0, 0.0, 0.0, 0.0]
    assert r["unguarded_all_nan"] is True
    assert r["guarded_weights"] == [0.0, 0.0, 0.0, 0.0]


def test_practice_ch15_p4_three_token_counts():
    r = p.p4_three_token_counts()
    assert r["R"] == 1024 and r["m_alloc"] == 3056 and r["m_post_pad"] == 2048
    assert r["min_post_pad"] == 1024 and r["max_post_pad"] == 2944
    assert sum(r["witness_max"]) == 1024 and max(r["witness_max"]) <= 256
    assert ex.moe_padding_bounds(r["witness_max"], T=256, K=4, tile_m=128)["m_post_pad"] == 2944
    assert r["can_reach_m_alloc"] is False
    assert p.p4_can_reach_m_alloc(1040, 16, 128) is True


def test_practice_ch15_p5_sf_atom_coalesce_and_offset():
    r = p.p5_sf_atom_coalesce_and_offset(m=77, k_sf=9, num_k_sf=16)
    assert r["in_atom_offset"] == 217
    assert r["byte_offset"] == 1241
    assert r["coalesced_m_mode"] == ((32, 4), (16, 4))
    assert r["matches_sm100_m_mode"] is True
    assert r["exhaustive_mismatches"] == 0


def test_practice_ch15_p6_router_weight_placement_bug():
    r = p.p6_router_weight_placement_bug(alpha=0.4, beta=1.0)
    assert r["ratio_matches_closed_form"] is True
    assert r["max_moe_abs_err"] > 0.05


def test_practice_ch15_p7_tmem_column_budget():
    r = p.p7_tmem_column_budget()
    assert r["stage1"]["total_cols"] == 292 and r["stage1"]["fits"] is True
    assert r["stage2"]["total_cols"] == 548 and r["stage2"]["fits"] is False
    assert r["overflow_cols"] == 36
    assert r["early_subtiles"] == 2 and r["freed_cols"] == 64
    assert r["peak_overlapped_cols"] == 484 and r["overlapped_fits"] is True


def test_practice_ch15_p8_sm103_circular_smem_bug_diagnosis():
    r = p.p8_sm103_circular_smem_bug_diagnosis()
    assert r["straddle_indices"] == [2, 5]
    assert r["lbo1_dot"] == pytest.approx(r["ref_dot"])
    assert r["lbo0_dot"] != pytest.approx(r["ref_dot"])
    assert r["corrupted_k_elems"] == 96 and r["corrupted_fraction"] == pytest.approx(0.125)


def test_practice_ch15_p9_swap_ab_decode_crossover():
    r = p.p9_swap_ab_decode_crossover()
    assert r["table"][2]["amp_reg"] == 64.0 and r["table"][2]["amp_swap"] == 8.0
    assert r["table"][1]["amp_reg"] == 128.0 and r["table"][1]["amp_swap"] == 16.0
    assert r["smem_crossover_m"] == 17
    assert r["flop_equal_m"] == 113


def test_practice_ch15_p10_audit_int32_and_sf_align():
    r = p.p10_audit_int32_and_sf_align()
    assert r["first_overflow_row"] == 65_536
    assert r["wrapped_int32_offset"] == -2_147_483_648
    assert r["exact_int64_offset"] == 2_147_483_648
    assert r["corrupted_logical_rows"] == 65_536
    assert r["buggy_sfa_expert1_byte_offset"] == 9_472
    assert r["fixed_sfa_expert1_byte_offset"] == 32_768
    assert r["sfa_atom_aligned_buggy"] is False and r["sfa_atom_aligned_fixed"] is True
    assert r["padded_zero_rows"] == 91


def test_practice_ch15_p11_fused_swiglu_nvfp4_quant():
    rng = np.random.default_rng(2026)
    fc1_out = rng.standard_normal((256, 512))
    fc1_out[10, 7] = 14.0  # heavy-tail activation spike
    valid_mask = np.zeros(256, dtype=bool)
    valid_mask[:180] = True
    r = p.p11_fused_swiglu_nvfp4_quant(fc1_out, valid_mask)
    assert r["packed_e2m1x2"].shape == (256, 128)
    assert r["swizzled_scales"].shape == (256 * 16,)
    assert r["padded_zero_clean"] is True
    assert r["valid_sqnr_db"] > 19.5
    # Spot-check SWIZZLE_32_4_4 placement at logical (m=77, k_sf=9) -> offset 1241
    off_77_9 = p.p5_sf_atom_coalesce_and_offset(m=77, k_sf=9, num_k_sf=16)["byte_offset"]
    assert off_77_9 == 1241
    assert r["swizzled_scales"][off_77_9] == r["scales_2d"][77, 9]


def test_practice_ch15_p12_graph_workspace_budget():
    r = p.p12_graph_workspace_budget()
    assert r["num_graphs"] == 8
    assert p.p12_graph_workspace_bytes(2) == 142_552_576
    assert r["total_bytes"] == 1_986_493_952
    assert r["shared_bytes"] == 715_843_584
    assert r["fits_budget"] and r["shared_fits_budget"]
    reduced = p.p12_graph_workspace_budget(workspace_limit_gib=1)
    assert not reduced["fits_budget"] and reduced["shared_fits_budget"]
    small = p.p12_graph_workspace_budget(workspace_limit_gib=0.5)
    assert not small["fits_budget"] and not small["shared_fits_budget"]


def test_e2m1_exact_tie_and_sign():
    assert ex.quantize_e2m1_with_code(2.5) == (4, 2.0)
    assert ex.quantize_e2m1_with_code(np.nextafter(2.5, 3.0)) == (5, 3.0)
    code, value = ex.quantize_e2m1_with_code(-0.2)
    assert code == 8 and value == 0 and np.signbit(value)
