"""Tests for the Chapter 7 (`chapters/ch07.tex`, formerly ch04) GEMM optimization ladder practice problems. Run from the book root with `python -m pytest -q exercises/test_practice_ch04.py`.

The expected values are the hand-worked values written in the practice solutions, entered as *literals*
(the values are not copied from the output of the answer module).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch04 as p  # noqa: E402


# ============================================================== Problem 1: log diagnosis, pipeline SMEM
def test_practice_ch04_p1_smem_stages():
    assert p.stage_bytes(128, 256, 64, 2) == 49152
    five = p.check_pipeline_smem(128, 256, 64, 2, 5)
    assert (five["total"], five["fits_block"], five["over_by"]) == (245760, False, 13312)
    four = p.check_pipeline_smem(128, 256, 64, 2, 4)
    assert (four["total"], four["fits_block"], four["blocks_per_sm"]) == (196608, True, 1)
    two = p.check_pipeline_smem(128, 256, 64, 2, 2)
    assert (two["total"], two["blocks_per_sm"]) == (98304, 2)


def test_practice_ch04_p1_max_stages():
    assert p.max_stages_per_block(128, 256, 64, 2) == 4   # 232448 // 49152 = 4 (4.73)


# ============================================================== Problem 2: pruning the tuning search space
def test_practice_ch04_p2_prune_counts():
    r = p.prune_tile_configs()
    assert r["total"] == 81
    assert r["reasons"] == {"ok": 36, "shape": 0, "threads": 12, "regs_thread": 0,
                            "regs_block": 9, "smem": 0, "occupancy": 24}
    assert sum(r["reasons"].values()) == 81


def test_practice_ch04_p2_best_and_rejected_big_tile():
    r = p.prune_tile_configs()
    b = r["best"]
    assert (b["BM"], b["BN"], b["BK"], b["TM"], b["TN"]) == (128, 128, 16, 8, 8)
    assert (b["threads"], b["regs_block"], b["smem"], b["blocks_by_regs"]) == (256, 26624, 16384, 2)
    assert b["ai"] == pytest.approx(64.0)
    # The 128 x 256 tile, with AI 85.3 FLOP/B, is rejected because registers allow only 1 block per SM.
    reason, info = p.config_reject_reason(128, 256, 16, 8, 8)
    assert reason == "occupancy" and info == {}


# ============================================================== Problem 3: judging ladder steps from an ncu table
def test_practice_ch04_p3_ladder_steps():
    steps = p.classify_kernels()
    assert steps == {
        "A_smem_tiled_fp32": "blocktile_2d",
        "B_blocktile_fp32": "double_buffer",
        "C_coalesced_no_smem": "smem_tiling",
        "D_blocktile_fp32_v2": "tensor_core",
    }


def test_practice_ch04_p3_upper_bound_tflops():
    # Compute (SM) % x 75 TFLOP/s (B300 FP32) is an upper bound. SM % is the highest sub-unit utilization.
    assert p.sm_pct_upper_bound_tflops(25.0) == pytest.approx(18.75)
    assert p.sm_pct_upper_bound_tflops(62.0) == pytest.approx(46.5)
    assert p.sm_pct_upper_bound_tflops(12.0) == pytest.approx(9.0)
    assert p.sm_pct_upper_bound_tflops(88.0) == pytest.approx(66.0)


def test_practice_ch04_p3_achieved_tflops_below_bound():
    assert 2 * 4096 ** 3 == 137_438_953_472
    r = p.p3_report()
    want = {"A_smem_tiled_fp32": 10.77, "B_blocktile_fp32": 37.65,
            "C_coalesced_no_smem": 7.20, "D_blocktile_fp32_v2": 52.86}
    for name, v in want.items():
        assert round(r[name]["achieved"], 2) == pytest.approx(v)
        assert r[name]["achieved"] < r[name]["upper"]


# ============================================================== Problem 4: output mapping bug in the 2D blocktile
def test_practice_ch04_p4_coverage_correct():
    c = p.coverage_counts(64, 128, 8, 4, 256, buggy=False)
    assert c == {"once": 8192, "twice": 0, "missing": 0, "oob": 0}


def test_practice_ch04_p4_coverage_buggy():
    c = p.coverage_counts(64, 128, 8, 4, 256, buggy=True)
    assert c == {"once": 2048, "twice": 0, "missing": 6144, "oob": 6144}


# ============================================================== Problem 5: cp.async wait_group safety
def test_practice_ch04_p5_stage_and_smem():
    assert p.stage_bytes(128, 128, 32, 2) == 16384
    t3 = p.check_pipeline_smem(128, 128, 32, 2, 3)
    assert (t3["total"], t3["blocks_per_sm"]) == (49152, 4)


def test_practice_ch04_p5_safe_wait_table():
    T = 8
    assert [p.safe_wait_n(3, k, T) for k in range(T)] == [2, 2, 2, 2, 2, 2, 1, 0]
    unsafe = [k for k, N, ok in p.wait_table(lambda k: 2, 3, T) if not ok]
    assert unsafe == [6, 7]
    assert all(ok for _, _, ok in p.wait_table(lambda k: p.safe_wait_n(3, k, T), 3, T))


# ============================================================== Problem 6: alignment and tail tiles (K = 4100)
def test_practice_ch04_p6_alignment_rows():
    bad = p.misaligned_rows(4100, 4100, 2, 16)
    assert len(bad) == 2050
    assert bad[:5] == [1, 3, 5, 7, 9]           # Only the odd rows are misaligned from a 16-byte boundary.
    assert p.misaligned_rows(4100, 4104, 2, 16)[:3] == []   # Padding K to 4104 gives 0 misaligned rows (8208-byte rows).


def test_practice_ch04_p6_tail_and_padding():
    assert p.tail_plan(4100, 32) == dict(tiles=129, full=128, tail=4)
    assert p.tail_plan(4100, 128) == dict(tiles=33, full=32, tail=4)
    opt = p.k_padding_options(4100, 32, elem_bytes=2, align=16)
    assert (opt["vec_elems"], opt["k_vec"]) == (8, 4104)
    assert opt["waste_vec"] == pytest.approx(4 / 4100)
    assert opt["k_tile"] == 4128
    assert opt["waste_tile"] == pytest.approx(28 / 4100)


# ============================================================== Problem 7: an honest cuBLAS ratio
def test_practice_ch04_p7_cublas_fraction_overlap():
    c = p.cublas_fraction(p.P7_OURS_MS, p.P7_REF_MS, 4096, 4096, 4096)
    assert c["ours"]["median_ms"] == pytest.approx(0.0912)
    assert c["ref"]["median_ms"] == pytest.approx(0.0902)
    assert c["ours"]["tflops_median"] == pytest.approx(1507.0, abs=0.05)   # 137,438,953,472 FLOP / 0.0912 ms
    assert c["ref"]["tflops_median"] == pytest.approx(1523.7, abs=0.05)    # 137,438,953,472 FLOP / 0.0902 ms
    assert c["fraction_pct"] == pytest.approx(98.9035, abs=0.001)          # 0.0902 / 0.0912 x 100
    assert c["overlap"] is True
    assert c["verdict"] == "indistinguishable (the ranges overlap)"


def test_practice_ch04_p7_clear_win_verdict():
    c = p.cublas_fraction([0.10, 0.10, 0.11], [0.20, 0.21, 0.20], 4096, 4096, 4096)
    assert c["overlap"] is False
    assert c["fraction"] == pytest.approx(2.0)
    assert c["verdict"] == "our kernel is faster"


# ============================================================== Extra checks behind the chapter numbers
def test_practice_ch04_p1_limits_and_reserve():
    assert p.smem_over_sm(245760) == 12288                       # over the SM limit
    assert p.check_pipeline_smem(128, 256, 64, 2, 5)["over_by"] == 13312   # over the CTA limit
    assert p.ctas_fit_with_reserve(196608) == pytest.approx(1.18, abs=0.005)   # 4 stages + 1 KiB
    assert p.ctas_fit_with_reserve(98304) == pytest.approx(2.35, abs=0.005)    # 2 stages + 1 KiB
    assert p.ctas_fit_with_reserve(196608, reserve=0) == pytest.approx(1.19, abs=0.005)


def test_practice_ch04_p2_smem_worst_case_and_per_bk():
    assert p.worst_case_smem_2stage() == 131072
    assert [p.smem_per_bk_128(bk) for bk in (16, 32, 64)] == [16384, 32768, 65536]


def test_practice_ch04_p2_tile_ai_values():
    got = [round(p.tile_ai(bm, bn), 2) for bm, bn in [(64, 64), (64, 128), (64, 256), (128, 128), (128, 256), (256, 256)]]
    assert got == [32.0, 42.67, 51.2, 64.0, 85.33, 128.0]


def test_practice_ch04_p2_register_checks_for_big_tiles():
    big = p.cta_regs(128, 256, 8, 8)
    assert (big["threads"], big["regs_block"]) == (512, 53248)
    assert round(big["ctas_exact"], 2) == 1.23 and big["ctas"] == 1
    assert big["warps"] == 16 and big["warp_share_pct"] == pytest.approx(25.0)
    assert p.cta_regs(256, 256, 8, 8)["regs_block"] == 106496
    assert p.cta_regs(128, 128, 8, 8)["regs_block"] == 26624


def test_practice_ch04_p2_ptxas_counts_and_rates():
    t1 = p.cta_regs(128, 128, 8, 8, regs_thread=128)
    t2 = p.cta_regs(64, 256, 8, 8, regs_thread=114)
    t3 = p.cta_regs(128, 64, 8, 8, regs_thread=129)
    assert t1["regs_block"] == 32768 and t1["ctas"] == 2           # exactly 65,536 / 2
    assert t3["regs_block"] == 16512 and t3["ctas"] == 3
    assert (t1["threads"], t2["threads"], t3["threads"]) == (256, 256, 128)
    assert p.P2_MEASURED_US == {"T1": 4555.6, "T2": 4628.4, "T3": 5174.6}
    rates = {k: round(p.tile_rate_tflops(v), 2) for k, v in p.P2_MEASURED_US.items()}
    assert rates == {"T1": 30.17, "T2": 29.69, "T3": 26.56}
    assert round(p.time_vs_base(4628.4, 4555.6), 2) == 1.02
    assert round(p.time_vs_base(5174.6, 4555.6), 2) == 1.14


def test_practice_ch04_p3_achieved_b_rounding():
    # 137,438,953,472 FLOP / 3.65 ms = 37.6545 TFLOP/s (the chapter prints 37.66, a rounding difference of 0.005)
    assert p.tile_rate_tflops(3650.0) == pytest.approx(37.6545, abs=1e-4)


def test_practice_ch04_p7_peak_and_overlap_numbers():
    assert p.peak_fraction_pct(1507.0) == pytest.approx(67.0, abs=0.05)   # 1,507.0 / 2,250
    assert p.peak_fraction_pct(1523.7) == pytest.approx(67.7, abs=0.05)
    assert p.spread_ms(p.P7_OURS_MS) == pytest.approx(0.0031)
    assert p.overlap_window_ms(p.P7_OURS_MS, p.P7_REF_MS) == pytest.approx((0.0904, 0.0923))
    assert p.best_run_ratio_pct(p.P7_OURS_MS, p.P7_REF_MS) == pytest.approx(99.2, abs=0.05)


# ============================================================== Consistency with the chapter practice section
def test_chapter_practice_key_numbers_match_module():
    """Key numbers quoted in the Chapter 7 practice section (literals) against the module output."""
    # Problem 1
    assert p.stage_bytes(128, 256, 64, 2) == 49152                      # 48 KiB per stage
    assert p.check_pipeline_smem(128, 256, 64, 2, 5)["total"] == 245760  # 240 KiB
    assert p.max_stages_per_block(128, 256, 64, 2) == 4                 # 4.73 stages
    # Problem 2
    r = p.prune_tile_configs()
    assert r["reasons"]["ok"] == 36 and r["reasons"]["threads"] == 12 and r["reasons"]["regs_block"] == 9
    assert r["reasons"]["occupancy"] == 24 and r["total"] == 81
    assert r["best"]["BK"] == 16 and r["best"]["smem"] == 16384
    assert p.tile_ai(128, 128) == pytest.approx(64.0)
    # Problem 3
    rep = p.p3_report()
    assert round(rep["A_smem_tiled_fp32"]["achieved"], 2) == 10.77
    assert round(rep["C_coalesced_no_smem"]["achieved"], 2) == 7.20
    assert round(rep["D_blocktile_fp32_v2"]["achieved"], 2) == 52.86
    assert rep["B_blocktile_fp32"]["achieved"] == pytest.approx(37.66, abs=0.01)   # chapter prints 37.66 (exact 37.65)
    assert p.sm_pct_upper_bound_tflops(62.0) == pytest.approx(46.50)
    # Problem 4
    assert p.coverage_counts(64, 128, 8, 4, 256, buggy=True)["once"] == 2048
    assert p.coverage_counts(64, 128, 8, 4, 256, buggy=True)["missing"] == 6144
    # Problem 5
    assert [p.safe_wait_n(3, k, 8) for k in range(8)] == [2, 2, 2, 2, 2, 2, 1, 0]
    assert p.check_pipeline_smem(128, 128, 32, 2, 3)["blocks_per_sm"] == 4
    # Problem 6
    assert len(p.misaligned_rows(4100, 4100, 2)) == 2050
    assert p.tail_plan(4100, 32)["tiles"] == 129 and p.tail_plan(4100, 32)["tail"] == 4
    assert p.k_padding_options(4100, 32)["k_vec"] == 4104
    assert p.k_padding_options(4100, 32)["waste_vec"] == pytest.approx(0.098 / 100, abs=1e-5)
    assert p.k_padding_options(4100, 32)["waste_tile"] == pytest.approx(0.683 / 100, abs=1e-5)
    # Problem 7
    c = p.cublas_fraction(p.P7_OURS_MS, p.P7_REF_MS, 4096, 4096, 4096)
    assert round(c["ours"]["tflops_median"], 1) == 1507.0 and round(c["ref"]["tflops_median"], 1) == 1523.7
    assert round(c["fraction_pct"], 1) == 98.9
    assert round(p.best_run_ratio_pct(p.P7_OURS_MS, p.P7_REF_MS), 1) == 99.2
