# -*- coding: utf-8 -*-
"""Tests for Chapter 16: core exercise module (`ex16_megakernels_persistent_scheduling`) and Practice Problems 1-12 (`practice_ch16`).

Run from the book root:
    python3 -m pytest -q exercises/test_practice_ch16.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex16_megakernels_persistent_scheduling as ex  # noqa: E402
import practice_ch16 as p  # noqa: E402


# ================================================================ Core exercises (`ex16_megakernels_persistent_scheduling`)
def test_ex16_wave_and_busy_sm_skew():
    hom = ex.schedule_wave_vs_streamk(160, 128, num_sms=148)
    assert hom["waves"] == 2
    assert hom["idle_sms_last_wave"] == 136
    assert round(hom["whole_tile_sm_util_pct"], 2) == 54.05
    assert hom["stream_k_max_k_iters"] == 139
    assert round(hom["stream_k_sm_util_pct"], 2) == 99.55
    assert round(hom["ideal_stream_k_speedup"], 2) == 1.84

    skew = ex.busy_sm_skew_completion(592, k_iters_per_tile=128, num_sms=148, busy_sms=28, busy_tiles=2.0)
    assert skew["static_tiles"] == pytest.approx(6.0)
    assert skew["clc_tiles"] == pytest.approx(5.0)
    assert round(skew["clc_stream_k_tiles"], 2) == 4.38


def test_ex16_clc_decode_and_ub_audit():
    dec = ex.decode_clc_response_b128([0x0000001C, 0x0003000A, 0x00000001, 0x00000000], (2, 2, 1))
    assert dec["is_canceled"] is True
    assert dec["first_ctaid"] == (28, 10, 3)
    assert dec["cluster_ctaids"] == [(28, 10, 3), (29, 10, 3), (28, 11, 3), (29, 11, 3)]

    declined = ex.decode_clc_response_b128([0xDEADBEEF, 0xCAFEBABE, 0x00000000, 0x0], (2, 1, 1))
    assert declined["is_canceled"] is False
    assert declined["first_ctaid"] is None


def test_ex16_sense_barrier_epochs():
    ep = ex.simulate_sense_barrier(148, num_epochs=4)
    assert ep[0]["before_last"] == 0x7FFFFFFF and ep[0]["end"] == 0x80000000
    assert ep[1]["before_last"] == 0xFFFFFFFF and ep[1]["end"] == 0x00000000
    assert all(not e["premature_flip"] and e["all_released"] and e["low_bits_zero"] for e in ep)


def test_ex16_layer_l2_budget():
    l1b = ex.transformer_layer_l2_budget(2048, 32, 8, 64, 8192, B=1, fmt="bf16")
    l8b_bf16 = ex.transformer_layer_l2_budget(4096, 32, 8, 128, 14336, B=1, fmt="bf16")
    l8b_fp4 = ex.transformer_layer_l2_budget(4096, 32, 8, 128, 14336, B=1, fmt="nvfp4")
    assert l1b["linear_params"] == 60_817_408
    assert l1b["weight_mib"] == pytest.approx(116.00)
    assert l1b["fits_in_l2"] is True
    assert round(l1b["cold_floor_us"], 2) == 19.01

    assert l8b_bf16["linear_params"] == 218_103_808
    assert l8b_bf16["weight_mib"] == pytest.approx(416.00)
    assert l8b_bf16["fits_in_l2"] is False
    assert round(l8b_bf16["cold_floor_us"], 2) == 68.16
    assert l8b_bf16["live_act_kib"] == pytest.approx(56.0)
    assert l8b_bf16["hot_arena_kib"] == pytest.approx(104.0)

    assert l8b_fp4["weight_mib"] == pytest.approx(117.00)
    assert l8b_fp4["fits_in_l2"] is True
    assert round(l8b_fp4["cold_floor_us"], 2) == 19.17


# ================================================================ Practice Problems 1..12 (`practice_ch16`)
def test_practice_ch16_p1_wave_quantization():
    res = p.p1_wave_quantization_sweep()
    assert round(res[148]["whole_tile_sm_util_pct"], 1) == 100.0
    assert round(res[149]["whole_tile_sm_util_pct"], 2) == 50.34
    assert round(res[149]["ideal_stream_k_speedup"], 2) == 1.97
    assert round(res[222]["whole_tile_sm_util_pct"], 1) == 75.0
    assert round(res[300]["whole_tile_sm_util_pct"], 2) == 67.57


def test_practice_ch16_p2_qwen_residency():
    res = p.p2_qwen_layer_l2_residency()
    assert res["bf16"]["weight_mib"] == pytest.approx(444.5)
    assert res["bf16"]["fits_in_l2"] is False
    assert res["fp8"]["weight_mib"] == pytest.approx(222.25)
    assert res["fp8"]["fits_in_l2"] is False
    assert res["nvfp4"]["weight_mib"] == pytest.approx(125.015625)
    assert res["nvfp4"]["fits_in_l2"] is True


def test_practice_ch16_p3_clc_2x2():
    res = p.p3_decode_clc_2x2()
    assert res["is_canceled"] is True
    assert res["first_ctaid"] == (28, 10, 3)
    assert len(res["cluster_ctaids"]) == 4


def test_practice_ch16_p4_clc_ub_audit():
    res = p.p4_audit_buggy_clc_ptx()
    assert res["buggy"]["is_valid"] is False
    assert res["buggy"]["ub1_violations"] == [1]
    assert res["buggy"]["ub2_violations"] == [2]
    assert res["fixed"]["is_valid"] is True


def test_practice_ch16_p5_sense_barrier():
    res = p.p5_sense_barrier_traces()
    for key in ("sm4_cta0_first", "sm4_cta0_last", "sm148_cta0_first", "sm148_cta0_last"):
        trace = res[key]
        assert trace[0]["end"] == 0x80000000
        assert trace[1]["end"] == 0x00000000
        assert trace[2]["end"] == 0x80000000
        assert all(not ep["premature_flip"] and ep["all_released"] for ep in trace)


def test_practice_ch16_p6_stale_l1_model():
    res = p.p6_memory_ordering_litmus_model()
    assert res["buggy_corrupted"] is True
    assert res["sound_ok"] is True
    assert res["tma_store_requires"] == "cp.async.bulk.wait_group 0"


def test_practice_ch16_p7_paged_smem():
    res = p.p7_paged_smem_schedule()
    assert res["ledger_19_0_kib"]["total_bytes"] == 232_448
    assert res["ledger_19_0_kib"]["slack_bytes"] == 0
    assert res["ledger_19_0_kib"]["fits"] is True
    assert res["ledger_19_5_kib"]["slack_bytes"] == -512
    assert res["ledger_19_5_kib"]["fits"] is False
    assert res["zero_fragmentation_fits"] is True


def test_practice_ch16_p8_setmaxnreg_pairs():
    res = p.p8_valid_setmaxnreg_pairs()
    assert res["count"] == 10
    assert res["max_r_cons"] == 112
    assert res["canonical_64_104_regs"] == 61_440
    assert (48, 112, 63_488) in res["pairs"]
    assert (96, 104, 65_536) in res["pairs"]


def test_practice_ch16_p9_coresidency_deadlock():
    res = p.p9_coresidency_deadlock_check()
    assert res["smem_96kib"]["max_blocks_per_sm"] == 2
    assert res["smem_96kib"]["max_coresident_ctas"] == 296
    assert res["smem_96kib"]["deadlocks"] is False
    assert res["smem_128kib"]["max_blocks_per_sm"] == 1
    assert res["smem_128kib"]["max_coresident_ctas"] == 148
    assert res["smem_128kib"]["deadlocks"] is True


def test_practice_ch16_p10_crossover():
    res = p.p10_llama8b_crossover()
    assert res["saved_overhead_us"] == pytest.approx(11.4)
    assert res["t_mega_b1_us"] < res["t_graph_b1_us"]
    assert res["crossover_batch_B"] == pytest.approx(379.8627, abs=1e-4)
    assert res["crossover_batch_int"] == 380


def test_practice_ch16_p11_chunked_handoff():
    res = p.p11_chunked_swiglu_downproj_cpu()
    assert res["sms_per_chunk"] == 37
    assert res["matches_reference"] is True


def test_practice_ch16_p12_sm_split_tradeoff():
    res = p.p12_moe_megakernel_sm_split(useful_work_us=40.0, padding_waste_frac=0.25)
    assert res["worker_sms"] == 132
    assert round(res["waste_threshold_pct"], 2) == 15.12
    assert res["partitioned_wins"] is True
