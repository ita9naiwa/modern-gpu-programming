"""Tests for the chapter 10 practice problems. Run from the book root: `python -m pytest -q exercises/test_practice_ch10.py`

The expected values are the hand-worked values written in the practice solutions, entered as *literals*
(the values are not copied from the output of the answer module).
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch10 as p  # noqa: E402


# ============================================================== Problem 1: bytes hidden by the fp32 upcast
def test_practice_ch10_p1_upcast_bytes():
    r = p.upcast_rmsnorm_report(4096, 4096)
    md = 4096 * 4096                                              # 16,777,216
    assert r["unfused"] == 46 * md == 771751936
    assert r["fused"] == 8 * md == 134217728
    assert r["bf16_chain"] == 16 * md == 268435456
    assert [b // md for _, b in r["steps"]] == [6, 6, 8, 4, 8, 8, 6]
    assert r["ratio"] == pytest.approx(5.75)
    assert r["upcast_penalty"] == pytest.approx(2.875)                  # based on the 16MD model (four steps grouped)
    assert r["bf16_same_steps"] == 20 * 4096 * 4096 and r["upcast_penalty_same_steps"] == pytest.approx(2.3)   # based on 6 + 4 + 2 + 4 + 4 = 20 MD


def test_practice_ch10_p1_times_and_efficiency():
    r = p.upcast_rmsnorm_report(4096, 4096)
    assert r["t_unfused_us"] == pytest.approx(120.59, abs=0.01)         # 771,751,936 B / 6.4e12 B/s
    assert r["t_bf16_us"] == pytest.approx(41.94, abs=0.01)             # 268,435,456 B / 6.4e12 B/s
    assert r["t_fused_us"] == pytest.approx(20.97, abs=0.01)            # 134,217,728 B / 6.4e12 B/s
    assert r["t_unfused_peak_us"] == pytest.approx(96.47, abs=0.01)       # 771,751,936 B / 8e12 B/s
    assert p.achieved_efficiency(r["unfused"], 130.0) == pytest.approx(0.742, abs=0.001)   # 771,751,936 B / (130 us x 8e12 B/s)


# ============================================================== Problem 2: RoPE cos/sin table
def test_practice_ch10_p2_rope_table():
    r = p.rope_traffic(8, 2048, 32, 128)
    assert (r["m"], r["d"], r["md"], r["table_elems"]) == (16384, 4096, 67108864, 262144)
    assert r["unfused_elems"] == 738197504
    assert r["fused_expanded_elems"] == 268435456
    assert r["fused_table_elems"] == 134742016
    assert r["ratio_expanded"] == pytest.approx(2.75)
    assert r["ratio_table"] == pytest.approx(5.4786, abs=1e-4)
    assert r["fused_table_bytes"] == 269484032


def test_practice_ch10_p2_rope_times():
    r = p.rope_traffic(8, 2048, 32, 128)
    assert r["t_unfused_us"] == pytest.approx(230.69, abs=0.01)         # 1,476,395,008 B / 6.4e12 B/s
    assert r["t_expanded_us"] == pytest.approx(83.89, abs=0.01)         # 536,870,912 B / 6.4e12 B/s
    assert r["t_table_us"] == pytest.approx(42.11, abs=0.01)            # 269,484,032 B / 6.4e12 B/s


# ============================================================== Problem 3: decode limit set by launch cost
def test_practice_ch10_p3_decode_table():
    rows = {m: (u, f, s) for m, u, f, s in p.decode_speedup_table(8192, [1, 16, 64, 256, 1024])}
    assert rows[1][0] == pytest.approx(20.023, abs=0.001) and rows[1][1] == pytest.approx(5.013, abs=0.001)
    assert rows[1][2] == pytest.approx(3.994, abs=0.001)
    assert rows[16][2] == pytest.approx(3.935, abs=0.001)
    assert rows[64][2] == pytest.approx(3.767, abs=0.001)
    assert rows[256][2] == pytest.approx(3.311, abs=0.001)
    assert rows[1024][2] == pytest.approx(2.646, abs=0.001)


def test_practice_ch10_p3_crossover_and_model():
    assert p.launch_crossover_m(8192) == pytest.approx(488.03, abs=0.01)   # 4 x 8192 x M + 8192 = 16,000,000 elements
    u, f = p.model_decode_overhead_us(80, 2, 8192)
    assert u == pytest.approx(3203.69, abs=0.01) and f == pytest.approx(802.05, abs=0.01)
    ug, fg = p.model_decode_overhead_us(80, 2, 8192, graph_launch_us=1.0)
    assert ug == pytest.approx(643.69, abs=0.01) and fg == pytest.approx(162.05, abs=0.01)


# ============================================================== Problem 4: BLOCK and denominator bugs
def test_practice_ch10_p4_block_smaller_than_d():
    h = np.arange(1, 9, dtype=np.float64)
    out, rstd = p.rmsnorm_row_sim(h, np.ones(8), block=4)
    assert rstd == pytest.approx(1 / math.sqrt(30 / 8), rel=1e-12)           # only the first 4 values were seen, so the sum of squares is 30
    assert np.isnan(out[4:]).all() and not np.isnan(out[:4]).any()           # the last 4 columns were not written
    good, rstd_ok = p.rmsnorm_row_sim(h, np.ones(8), block=8)
    assert rstd_ok == pytest.approx(1 / math.sqrt(204 / 8), rel=1e-12)       # correct value 0.19803
    assert rstd / rstd_ok == pytest.approx(2.6077, abs=1e-4)
    # The first example, with denominator BLOCK = 4: 30 / 4 = 7.5
    _, rstd_print = p.rmsnorm_row_sim(h, np.ones(8), block=4, denom=4)
    assert rstd_print == pytest.approx(1 / math.sqrt(7.5), rel=1e-12)       # 0.36515
    assert rstd_print / rstd_ok == pytest.approx(1.8439, abs=1e-4)
    assert p.row_coverage(8192, 2048) == 0.25


def test_practice_ch10_p4_denominator_bug():
    assert p.rstd_scale_error(5000, 8192) == pytest.approx(1.28, abs=1e-12)
    h = np.full(5000, 2.0)
    _, ok = p.rmsnorm_row_sim(h, np.ones(5000), block=8192)
    _, bad = p.rmsnorm_row_sim(h, np.ones(5000), block=8192, denom=8192)
    assert ok == pytest.approx(0.5) and bad / ok == pytest.approx(1.28, abs=1e-12)


# ============================================================== Problem 5: shape bucketing
def test_practice_ch10_p5_uniform_lengths():
    lengths = range(1, 2049)
    n, waste, ok = p.bucket_plan(lengths, p.pow2_buckets(64, 2048))
    assert (n, ok) == (6, True) and waste == pytest.approx(1 / 3, abs=1e-12)
    n, waste, ok = p.bucket_plan(lengths, p.linear_buckets(512, 2048))
    assert (n, ok) == (4, True) and waste == pytest.approx(0.2494, abs=1e-4)
    n, waste, ok = p.bucket_plan(lengths, p.linear_buckets(128, 2048))
    assert (n, ok) == (16, False) and waste == pytest.approx(0.0620, abs=1e-4)
    n, waste, ok = p.bucket_plan(lengths, p.linear_buckets(256, 2048))
    assert (n, ok) == (8, True) and waste == pytest.approx(0.1245, abs=1e-4)


def test_practice_ch10_p5_skewed_lengths():
    lengths = [max(1, 2048 // k) for k in range(1, 2049)]
    assert (len(lengths), sum(lengths)) == (2048, 15937)
    assert p.bucket_plan(lengths, p.pow2_buckets(16, 2048))[:2] == (8, pytest.approx(1.819, abs=1e-3))
    assert p.bucket_plan(lengths, p.pow2_buckets(64, 2048))[:2] == (6, pytest.approx(7.742, abs=1e-3))
    assert p.bucket_plan(lengths, p.linear_buckets(512, 2048))[:2] == (3, pytest.approx(64.96, abs=1e-2))


# ============================================================== Problem 6: backward check
def test_practice_ch10_p6_gradcheck_passes():
    c = p.gradcheck_case()
    assert np.allclose(c["h"], [[1.5, -1.5, 2.0, -3.0], [1.5, 0.5, -0.5, 2.5]])
    assert c["rstd"] == pytest.approx([0.478091, 0.666667], abs=1e-6)
    assert c["dx"][0] == pytest.approx([0.926415, -0.148324, 0.525386, 1.137627], abs=1e-6)
    assert c["dw"] == pytest.approx([1.217137, 0.166667, -1.122849, -4.535215], abs=1e-6)
    assert c["err_dx"] < 1e-7 and c["err_dr"] < 1e-7 and c["err_dw"] < 1e-7
    assert np.array_equal(c["dx"], c["dr"])


def test_practice_ch10_p6_bug_signatures():
    c = p.gradcheck_case()
    assert c["err_no_gh"] == pytest.approx(0.4, abs=1e-6)                    # if gh is left out, the error is the largest |gh|
    assert np.allclose(c["no_gh_diff"], c["gh"])
    assert c["err_no_d"] == pytest.approx(2.09, abs=1e-2)                    # leaving out the division by D gives a large error.


# ============================================================== Problem 7: two-pass kernel
def test_practice_ch10_p7_two_pass_bytes_and_values():
    rng = np.random.default_rng(0)
    m, d, block = 6, 40, 16                                                  # 40 = 16 + 16 + 8 (tail chunk)
    x = rng.standard_normal((m, d)).astype(np.float32)
    r = rng.standard_normal((m, d)).astype(np.float32)
    w = rng.standard_normal(d).astype(np.float32)
    y, h, nbytes = p.rmsnorm_two_pass_sim(x, r, w, block)
    yr, hr, _ = p.fused_add_rmsnorm_fwd(x.astype(np.float64), r.astype(np.float64), w.astype(np.float64))
    assert np.allclose(h, hr, atol=1e-6) and np.allclose(y, yr, atol=1e-5)
    assert nbytes == 4 * (5 * m * d + d)                                     # float32 is 4 bytes; 5MD + D elements


def test_practice_ch10_p7_two_pass_last_chunk():
    x = np.zeros((1, 32768), dtype=np.float32)
    r = np.zeros_like(x)
    w = np.ones(32768, dtype=np.float32)
    x[0, 0], r[0, 0], x[0, -1] = 1, 2, 4
    y, h, count = p.rmsnorm_two_pass_sim(x, r, w, block=4096)
    ref = x.astype(np.float64) + r
    np.testing.assert_array_equal(h, ref)
    np.testing.assert_allclose(y, ref / np.sqrt(25 / 32768 + 1e-6), rtol=1e-6)
    assert count == 786432


def test_practice_ch10_p7_two_pass_report():
    r = p.two_pass_report(8192, 32768)
    assert r["unfused_elems"] == 2147532800 and r["store_h_elems"] == 1342210048
    assert r["recompute_elems"] == 1610645504
    assert r["ratio_store_h"] == pytest.approx(1.6, abs=1e-5)
    assert r["ratio_recompute"] == pytest.approx(1.3333, abs=1e-4)
    assert r["t_store_h_us"] == pytest.approx(419.44, abs=0.01)         # 2,684,420,096 B / 6.4e12 B/s
    assert r["t_recompute_us"] == pytest.approx(503.33, abs=0.01)       # 3,221,291,008 B / 6.4e12 B/s
    assert r["t_unfused_us"] == pytest.approx(671.10, abs=0.01)         # 4,295,065,600 B / 6.4e12 B/s


def test_practice_ch10_p5_optimal_buckets():
    skew = [max(1, 2048 // k) for k in range(1, 2049)]
    b = p.optimal_buckets(skew, 6)
    assert b == [2, 10, 40, 146, 512, 2048]
    n, waste, ok = p.bucket_plan(skew, b)
    assert (n, ok) == (6, True) and waste == pytest.approx(0.8631, abs=1e-4)
    u = p.optimal_buckets(range(1, 2049), 6)
    assert u == [341, 682, 1023, 1364, 1706, 2048]
    assert p.bucket_plan(range(1, 2049), u)[1] == pytest.approx(0.1661, abs=1e-4)


# ============================================================== Key numbers of the chapter practice section
def test_practice_ch10_chapter_key_numbers():
    # Practice 1: M = D = 4096, BF16 at 0.8 x 8 TB/s = 6.4 TB/s, launch cost 5 us per kernel (assumed)
    r = p.upcast_rmsnorm_report(4096, 4096)
    assert r["unfused"] == 771751936 and r["fused"] == 134217728 and r["bf16_chain"] == 268435456
    assert r["ratio"] == pytest.approx(5.75) and r["upcast_penalty"] == pytest.approx(2.875)
    assert r["upcast_penalty_same_steps"] == pytest.approx(2.3)
    assert r["t_unfused_us"] == pytest.approx(120.59, abs=0.01) and r["t_fused_us"] == pytest.approx(20.97, abs=0.01)
    assert r["t_bf16_us"] == pytest.approx(41.94, abs=0.01)
    assert r["unfused"] / 1e9 == pytest.approx(0.772, abs=0.001)                      # GB
    assert r["unfused"] / (130e-6) / 1e12 == pytest.approx(5.94, abs=0.01)           # TB/s implied by 130 us
    assert p.achieved_efficiency(r["unfused"], 130.0) == pytest.approx(0.742, abs=0.001)
    assert r["t_unfused_us"] + 7 * 5.0 == pytest.approx(155.6, abs=0.1)              # adding seven launches in series
    assert 130.0 / r["t_fused_us"] == pytest.approx(6.2, abs=0.05)
    # Practice 2: batch 8, seq 2048, 32 heads, head_dim 128
    q = p.rope_traffic(8, 2048, 32, 128)
    assert (q["unfused_bytes"], q["fused_expanded_bytes"], q["fused_table_bytes"]) == (1476395008, 536870912, 269484032)
    assert q["t_unfused_us"] == pytest.approx(230.69, abs=0.01)
    assert q["t_expanded_us"] == pytest.approx(83.89, abs=0.01)
    assert q["t_table_us"] == pytest.approx(42.11, abs=0.01)
    assert q["ratio_expanded"] == pytest.approx(2.75) and q["ratio_table"] == pytest.approx(5.479, abs=1e-3)
    # Practice 3: 80 layers, 2 chains per layer, D = 8192
    assert p.rmsnorm_chain_us(1, 8192, 4, False, launch_us=5.0) == pytest.approx(20.023, abs=1e-3)
    assert p.rmsnorm_chain_us(1, 8192, 1, True, launch_us=5.0) == pytest.approx(5.013, abs=1e-3)
    assert p.rmsnorm_chain_us(1, 8192, 1, True, launch_us=1.0) == pytest.approx(1.0128, abs=1e-4)
    assert p.rmsnorm_chain_us(1, 8192, 4, False, launch_us=1.0) == pytest.approx(4.023, abs=1e-3)
    u, f = p.model_decode_overhead_us(80, 2, 8192)
    assert u == pytest.approx(3203.7, abs=0.05) and f == pytest.approx(802.05, abs=0.05)
    ug, fg = p.model_decode_overhead_us(80, 2, 8192, graph_launch_us=1.0)
    assert ug == pytest.approx(643.7, abs=0.05) and fg == pytest.approx(162.05, abs=0.05)
    assert p.launch_crossover_m(8192) == pytest.approx(488.0, abs=0.05)
    # Practice 4: D = 8, h = 1 to 8, BLOCK = 4 and D = 5000 with BLOCK = 8192
    assert p.rstd_scale_error(5000, 8192) == pytest.approx(1.28, abs=0.005)
    # Practice 6: M = 2, D = 4 gradcheck values
    c = p.gradcheck_case()
    assert c["err_dx"] == pytest.approx(9.1e-10, abs=1e-11)
    assert c["err_dr"] == pytest.approx(1.4e-9, abs=1e-10)
    assert c["err_dw"] == pytest.approx(3.6e-10, abs=1e-11)
    assert c["err_no_gh"] == pytest.approx(0.4, abs=1e-6)
    assert c["err_no_d"] == pytest.approx(2.09, abs=0.005)
    assert c["dx"][0] == pytest.approx([0.9264, -0.1483, 0.5254, 1.1376], abs=1e-4)
    assert c["dw"] == pytest.approx([1.2171, 0.1667, -1.1228, -4.5352], abs=1e-4)
    # Practice 7: M = 8192, D = 32768, two-pass kernel
    t = p.two_pass_report(8192, 32768)
    assert (t["t_unfused_us"], t["t_store_h_us"], t["t_recompute_us"]) == pytest.approx((671.10, 419.44, 503.33), abs=0.01)
    assert t["ratio_store_h"] == pytest.approx(1.6, abs=1e-5) and t["ratio_recompute"] == pytest.approx(1.3333, abs=1e-4)
