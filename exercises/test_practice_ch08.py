"""Tests for the Chapter 9 (`ch08` semantic ID) practice problems. Run: `python -m pytest -q exercises/test_practice_ch08.py` from the book root.

The expected values are the hand-worked values written in the practice solutions, entered as literals.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch08 as p  # noqa: E402


# ---------------------------------------------------------------- Problem 1
def test_practice_ch08_tmem_plan_with_scale_factors():
    assert p.tmem_plan(256, 2, 0) == {"need": 512, "alloc": 512, "fits": True, "wasted": 0, "ctas_per_sm": 1}
    over = p.tmem_plan(256, 2, p.sf_cols(256))
    assert over["need"] == 560 and over["fits"] is False and over["alloc"] is None
    assert p.tmem_plan(192, 2, p.sf_cols(192)) == {"need": 432, "alloc": 512, "fits": True, "wasted": 80, "ctas_per_sm": 1}
    assert p.tmem_plan(128, 2, p.sf_cols(128))["alloc"] == 512         # 256 + 32 = 288 rounds up to the next power of 2 (512).
    assert p.tmem_plan(256, 1, p.sf_cols(256))["need"] == 304 and p.tmem_plan(256, 1, p.sf_cols(256))["alloc"] == 512   # candidate 1 of practice 1


def test_practice_ch08_tmem_plan_fits_256():
    assert p.best_n_tile(2, 256) == 112 and p.best_n_tile(1, 256) == 208 and p.best_n_tile(2, 512) == 232
    small = p.tmem_plan(112, 2, p.sf_cols(112))
    assert (small["need"], small["alloc"], small["wasted"], small["ctas_per_sm"]) == (256, 256, 0, 2)
    assert p.tmem_plan(224, 1, p.sf_cols(224))["ctas_per_sm"] == 1


def test_practice_ch08_relative_ai():
    assert p.relative_ai(256) == pytest.approx(170.667, abs=1e-3)
    assert p.relative_ai(224) == pytest.approx(162.909, abs=1e-3)
    assert p.relative_ai(112) == pytest.approx(119.467, abs=1e-3)


# ---------------------------------------------------------------- Problem 2
def test_practice_ch08_epilogue_quadrants():
    assert [p.tmem_lane_range(w) for w in (2, 3, 4, 5)] == [(64, 95), (96, 127), (0, 31), (32, 63)]
    buggy = p.epilogue_rows_buggy([2, 3, 4, 5], base_warp=4)
    assert [b["first_lane"] for b in buggy] == [-64, -32, 0, 32] and [b["legal"] for b in buggy] == [False, False, True, True]
    fixed = p.epilogue_rows_fixed([2, 3, 4, 5])
    assert sorted(f["first_lane"] for f in fixed) == [0, 32, 64, 96]
    assert [f["first_lane"] for f in p.epilogue_rows_fixed([4, 5, 6, 7])] == [0, 32, 64, 96]


def test_practice_ch08_tmem_address_and_ld():
    assert p.tmem_addr(0, 70, 5) == 0x460005 and hex(p.tmem_addr(0x100, 32, 8)) == "0x200108"
    assert p.tcgen05_ld_iterations(256, 8) == {"iters": 32, "regs_per_thread": 8, "bytes_per_warp": 32768}
    assert p.tcgen05_ld_iterations(256, 64)["iters"] == 4


# ---------------------------------------------------------------- Problem 3
def _data():
    rng = np.random.default_rng(0)
    A = rng.integers(-3, 4, (4, 16)).astype(float)
    B = rng.integers(-3, 4, (16, 4)).astype(float)
    return A, B, np.full((4, 4), 100.0)


def test_practice_ch08_accumulate_flags():
    assert p.accumulate_flags(2, 2, "correct") == [False, True, True, True]
    assert p.accumulate_flags(2, 2, "per_tile") == [False, True, False, True]
    assert p.mma_issues_per_tile(64, 16) == 4
    assert sum(not f for f in p.accumulate_flags(64, 4, "correct")) == 1


def test_practice_ch08_mma_loop_emulation():
    A, B, D0 = _data()
    assert np.array_equal(p.emulate_mma_loop(A, B, 8, 4, "correct", D0), A @ B)
    assert np.array_equal(p.emulate_mma_loop(A, B, 8, 4, "per_tile", D0), A[:, 8:] @ B[8:, :])   # Only the last K tile remains.
    assert np.array_equal(p.emulate_mma_loop(A, B, 8, 4, "always_true", D0), A @ B + D0)         # The old value is mixed in.
    assert np.array_equal(p.emulate_mma_loop(A, B, 8, 4, "always_false", D0), A[:, 12:] @ B[12:, :])


def test_practice_ch08_accumulate_one_element():
    A = np.array([[1.0, 2.0, 3.0, 4.0]])
    B = np.array([[5.0], [6.0], [7.0], [8.0]])
    D0 = np.array([[100.0]])
    run = lambda mode: float(p.emulate_mma_loop(A, B, 2, 1, mode, D0)[0, 0])   # noqa: E731
    assert run("correct") == 70.0 and run("per_tile") == 53.0
    assert run("always_true") == 170.0 and run("always_false") == 32.0


# ---------------------------------------------------------------- Problem 4
def test_practice_ch08_multicast_masks_match_chapter():
    m = p.multicast_masks((4, 4), 0)
    assert (m["a"], m["b"], m["mma"], m["arrival"]) == (0x1111, 0x0005, 0x333F, 5)


def test_practice_ch08_multicast_masks_new_clusters():
    m = p.multicast_masks((4, 2), 0)
    assert (m["a"], m["b"], m["mma"], m["arrival"]) == (0x11, 0x05, 0x3F, 3)
    m = p.multicast_masks((4, 2), 5)
    assert (m["a"], m["b"], m["mma"], m["arrival"]) == (0x22, 0xA0, 0xF3, 3)
    m = p.multicast_masks((2, 4), 0)
    assert (m["a"], m["b"], m["mma"], m["arrival"]) == (0x55, 0x01, 0xFF, 4)
    m = p.multicast_masks((2, 4), 3)
    assert (m["a"], m["b"], m["mma"]) == (0xAA, 0x08, 0xFF)


# ---------------------------------------------------------------- Problem 5
def test_practice_ch08_quant_postmortem():
    r = p.postmortem()
    assert r["mxfp4"]["zero_flush"] == [19, 16]
    assert r["nvfp4"]["zero_flush"] == [0, 9, 0, 0]
    assert r["mxfp4_by16"]["zero_flush"] == [10, 9, 16, 0]
    assert r["mxfp4"]["sqnr_db"] == pytest.approx(17.023, abs=1e-3)
    assert r["nvfp4"]["sqnr_db"] == pytest.approx(20.223, abs=1e-3)
    assert r["nvfp4"]["mse"][1] == pytest.approx(0.087344, abs=1e-6)
    assert r["nvfp4"]["mse"][2] == pytest.approx(2.2148e-07, rel=1e-3)
    assert r["mxfp4"]["mse_total"] == pytest.approx(0.046969, abs=1e-6)
    assert r["nvfp4"]["mse_total"] == pytest.approx(0.022477, abs=1e-6)
    assert float(np.mean(p.postmortem_tensor() ** 2)) == pytest.approx(2.36637, abs=1e-5)


# ---------------------------------------------------------------- Problem 6
def test_practice_ch08_target_runs_on():
    cc = p.GPU_CC
    assert {t: [g for g, c in cc.items() if p.target_runs_on(t, c)] for t in ("sm_100a", "sm_100f", "sm_103a", "sm_103f")} == {
        "sm_100a": ["B200"], "sm_100f": ["B200", "B300"], "sm_103a": ["B300"], "sm_103f": ["B300"]}


def test_practice_ch08_plan_images():
    plan = p.plan_images(list(p.FEATURE_TARGETS))
    assert plan[("basic_mma", "B200")] == "sm_100a" and plan[("basic_mma", "B300")] == "sm_100f"
    assert plan[("int8_mma", "B200")] == "sm_100a" and plan[("int8_mma", "B300")] is None
    assert plan[("mxf4_k96", "B200")] is None and plan[("mxf4_k96", "B300")] == "sm_103a"
    restricted = p.plan_images(["ld_red"], order=("sm_103a",))
    assert restricted == {("ld_red", "B200"): None, ("ld_red", "B300"): "sm_103a"}
    assert plan[("ld_red", "B200")] is None and plan[("ld_red", "B300")] == "sm_103f"
    need = p.images_needed(plan)
    assert need["int8_mma"] == {"sm_100a"} and need["mxf4_k96"] == {"sm_103a"} and need["ld_red"] == {"sm_103f"}


# ---------------------------------------------------------------- Problem 7
def test_practice_ch08_two_cta_stage_sizing():
    assert p.cta_stage_bytes(256, 64, 2, 1) == 49152 and p.cta_stage_bytes(256, 64, 2, 2) == 32768
    assert p.flops_per_smem_byte(256, 64, 2, 1) == pytest.approx(85.333, abs=1e-3)
    assert p.flops_per_smem_byte(256, 64, 2, 2) == pytest.approx(128.0)
    assert p.stages_that_fit(49152, 32768) == 4 and p.stages_that_fit(32768, 32768) == 6
    assert p.leader_expect_tx(32768, 2) == 65536 and p.leader_expect_tx(49152, 1) == 49152


def test_practice_ch08_two_cta_fp8_variant():
    assert p.cta_stage_bytes(256, 64, 1, 1) == 24576 and p.cta_stage_bytes(256, 64, 1, 2) == 16384
    assert p.stages_that_fit(24576, 32768) == 8 and p.stages_that_fit(16384, 32768) == 12
    assert p.flops_per_smem_byte(256, 64, 1, 2) == pytest.approx(256.0)
