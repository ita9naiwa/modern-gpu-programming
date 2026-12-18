"""Basic exercises ex07 to ex12.

Run `python -m pytest -q exercises/test_part2.py` from the book root.
The expected values come from independent hand calculations.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex07_gemm_tiling as e7  # noqa: E402
import ex08_mbarrier_pipeline as e8  # noqa: E402
import ex09_nvfp4_tmem as e9  # noqa: E402
import ex10_fusion_traffic as e10  # noqa: E402
import ex11_online_softmax as e11  # noqa: E402
import ex12_cute_dsl_python as e12  # noqa: E402


# ============================================================== ex07
def test_ex07_smem():
    assert e7.smem_bytes(128, 128, 32, 4) == 32768
    assert e7.smem_bytes(128, 256, 64, 2, stages=4) == 196608
    assert e7.smem_bytes(128, 256, 64, 2, stages=5) == 245760 > 227 * 1024   # over the 232,448 B opt-in limit
    assert e7.max_stages(128, 256, 64, 2) == 4


def test_ex07_tile_ai():
    assert [e7.tile_ai(n, n, 4) for n in (1, 32, 64, 128)] == [0.25, 8.0, 16.0, 32.0]
    assert e7.tile_ai(256, 256, 2) == 128.0
    ai = e7.ladder_ai()
    assert ai["naive"] == ai["coalesced"] == 0.25 and ai["tensor_core"] == 128.0
    assert ai["blocktile_1d"] > 9.375 > ai["smem_tiled"]         # 64 x 64 (16) is the first tile above the FP32 ridge (75 / 8 = 9.375)


def test_ex07_registers():
    assert e7.blocktile_config(128, 128, 8, 8) == dict(threads=256, acc_regs=64, min_regs=80)
    assert e7.blocktile_config(128, 128, 4, 4) == dict(threads=1024, acc_regs=16, min_regs=24)


def test_ex07_traffic():
    t = e7.gmem_traffic_bytes(4096, 4096, 4096, 128, 128, 4)
    n = e7.naive_traffic_bytes(4096, 4096, 4096, 4)
    assert t == 4_294_967_296 and n == 549_755_813_888 and n // t == 128


def test_ex07_waves():
    w = e7.num_waves(4096, 4096, 128, 128, 148)
    assert (w["tiles"], w["waves"]) == (1024, 7) and w["efficiency"] == pytest.approx(1024 / 1036)
    w2 = e7.num_waves(4096, 4096, 128, 256, 148)
    assert (w2["tiles"], w2["waves"]) == (512, 4) and w2["efficiency"] == pytest.approx(512 / 592)
    assert e7.num_waves(4096, 4096, 128, 128, 128)["efficiency"] == 1.0


@pytest.mark.parametrize("M,N,K", [(64, 64, 64), (70, 45, 70), (33, 129, 31)])
def test_ex07_tiled_gemm(M, N, K):
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    assert np.allclose(e7.tiled_gemm(A, B, 32, 32, 32), A @ B, atol=1e-4)


def test_ex07_buggy_gemm_fails_on_tail():
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((70, 70)), rng.standard_normal((70, 45))
    assert not np.allclose(e7.buggy_tiled_gemm(A, B, 32, 32, 32), A @ B)
    A2, B2 = rng.standard_normal((64, 64)), rng.standard_normal((64, 64))
    assert np.allclose(e7.buggy_tiled_gemm(A2, B2, 32, 32, 32), A2 @ B2)   # It is correct by chance when the sizes are multiples of the tile.


def test_ex07_time_bound():
    r = e7.gemm_time_lower_bound_us(4096, 4096, 4096, 2, 2250, 8)
    assert r["compute_us"] == pytest.approx(61.08, rel=1e-3) and r["memory_us"] == pytest.approx(12.58, rel=1e-3)
    assert r["limiter"] == "compute"
    m = e7.gemm_time_lower_bound_us(4096, 4096, 4096, 2, 1800, 6.4)     # 80% of both peaks (part b)
    assert m["compute_us"] == pytest.approx(76.35, rel=1e-4) and m["memory_us"] == pytest.approx(15.73, rel=1e-3)
    assert m["limiter"] == "compute" and m["ridge_flop_per_b"] == pytest.approx(281.25, abs=0.01)
    assert r["ridge_flop_per_b"] == pytest.approx(281.25)


# ============================================================== ex08
def test_ex08_stage_and_phase():
    assert e8.stage_and_phase(11, 4) == (3, 0)
    assert e8.stage_and_phase(13, 4) == (1, 1)
    assert e8.stage_and_phase(4, 4) == (0, 1)
    # The phase flips once per lap (every stages iterations).
    assert [e8.stage_and_phase(k, 3)[1] for k in range(12)] == [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]


def test_ex08_max_stages():
    assert 16384 + 32768 == 49152
    assert e8.max_stages(16384, 32768) == 4
    assert e8.max_stages(16384, 16384, reserve=0) == 7  # 232448 // 32768


def test_ex08_full_barrier_needs_pending_and_tx_zero():
    ev = [("arrive_expect_tx", 16384), ("complete_tx", 8192), ("complete_tx", 8192)]
    assert e8.simulate_full_barrier(1, ev) == [0, 0, 1]
    # If the TMA finishes first (tx is negative), the phase still does not flip before the arrival.
    assert e8.simulate_full_barrier(1, [("complete_tx", 100), ("arrive_expect_tx", 100)]) == [0, 1]
    # With count 2, two arrivals are needed.
    assert e8.simulate_full_barrier(2, [("arrive",), ("arrive",)]) == [0, 1]


def test_ex08_try_wait_parity_semantics():
    assert e8.wait_succeeds(0, 0) is False   # consumer: waits for the first phase to complete
    assert e8.wait_succeeds(0, 1) is True    # producer: the slot starts empty, so it passes at once
    assert e8.wait_succeeds(1, 0) is True    # after the first phase completes
    assert e8.wait_succeeds(1, 1) is False


def test_ex08_pipeline_bugs():
    ok = e8.simulate_pipeline(16, 4)
    assert ok["status"] == "ok" and ok["producer_k"] == ok["consumer_k"] == 16
    d1 = e8.simulate_pipeline(16, 4, producer_parity_fix=False)
    assert (d1["status"], d1["producer_k"], d1["consumer_k"]) == ("deadlock", 0, 0)
    d2 = e8.simulate_pipeline(16, 4, empty_count=2, consumer_arrivals=1)
    assert (d2["status"], d2["producer_k"], d2["consumer_k"]) == ("deadlock", 4, 4)
    r = e8.simulate_pipeline(16, 4, consumer_parity_fix=False)
    assert r["status"] == "race" and r["consumer_k"] == 0
    # It is correct when empty_count matches the number of arrivals.
    assert e8.simulate_pipeline(16, 4, empty_count=2, consumer_arrivals=2)["status"] == "ok"


def test_ex08_pipeline_time_and_min_stages():
    assert e8.pipeline_total_time(6, 2, 8, 2) == 32
    assert e8.pipeline_total_time(6, 8, 8, 2) == 20
    assert e8.min_stages_to_hide_latency(8, 2) == 5
    assert e8.pipeline_total_time(100, 5, 8, 2) == 8 + 100 * 2     # the latency is fully hidden
    assert e8.pipeline_total_time(100, 4, 8, 2) > 8 + 100 * 2      # one stage too few makes it slower


# ============================================================== ex09
def test_ex09_e2m1_grid_and_rounding():
    assert e9.e2m1_grid() == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    got = [e9.quantize_e2m1(x) for x in (2.4, 2.5, 5.0, 7.3, 0.75)]
    assert got == [2.0, 2.0, 4.0, 6.0, 1.0]
    assert e9.quantize_e2m1(-0.2) == 0 and e9.quantize_e2m1(-5.0) == -4.0


def test_ex09_exact_midpoints_and_neighbors():
    grid = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    for i, (a, b) in enumerate(zip(grid, grid[1:])):
        mid = (a + b) / 2
        assert e9.quantize_e2m1(np.nextafter(mid, a)) == a
        assert e9.quantize_e2m1(mid) == (b if i % 2 else a)
        assert e9.quantize_e2m1(np.nextafter(mid, b)) == b
    assert np.signbit(e9.quantize_e2m1(-0.2))


def test_ex09_scale_boundaries():
    for amax in [6 * 2**-6, 1344]:
        x = np.linspace(-amax, amax, 16)
        np.testing.assert_array_equal(e9.quantize_nvfp4_tensor(2*x), 2*e9.quantize_nvfp4_tensor(x))
    for amax in [0.008, 2688]:
        x = np.full(16, amax)
        assert not np.array_equal(e9.quantize_nvfp4_tensor(2*x), 2*e9.quantize_nvfp4_tensor(x))


def test_ex09_mxfp4_scale_amax10():
    assert e9.mx_scale_exponent(10) == 1
    e, deq = e9.mxfp4_quantize_block([10.0, 1.0])
    assert e == 1 and deq[0] == 8.0            # 10/2 = 5 → 4 → 8, error 2
    assert e9.mx_scale_exponent(6) == 0      # floor(log2 6)=2 → 2−2
    assert e9.mx_scale_exponent(0.75) == -3  # floor(log2 0.75)=−1 → −1−2
    assert e9.mx_scale_exponent(0) == 0


def test_ex09_nvfp4_scale_and_error():
    assert e9.round_e4m3(10 / 6) == 1.625
    assert e9.nvfp4_block_scale(10) == 1.625
    s, deq = e9.nvfp4_quantize_block([10.0] + [0.0] * 15)
    assert s == 1.625 and deq[0] == 9.75       # 10/1.625=6.15 → 6 → 9.75
    block = [10, -3, 0.7, 4.4, 1.1, -8.2, 0.1, 2.9, 5.5, -6.1, 0.4, 7.7, -1.6, 3.3, 9.1, -0.9]
    r = e9.compare_mx_nvfp4(block)
    assert r["amax_err"][0] == pytest.approx(2.0) and r["amax_err"][1] == pytest.approx(0.25)
    assert e9.round_e4m3(1e-5) == 0.0 and e9.round_e4m3(500) == 448.0


def test_ex09_bits_per_element():
    assert e9.bits_per_element(8, 32) == 8.25
    assert e9.bits_per_element(4, 32) == 4.25
    assert e9.bits_per_element(4, 16) == 4.5


def test_ex09_tmem_sizing():
    assert e9.tmem_total_bytes() == 262144
    assert e9.tmem_alloc_columns(192) == 256 and e9.tmem_alloc_columns(1) == 32 and e9.tmem_alloc_columns(512) == 512
    assert e9.max_acc_stages(128) == 4 and e9.max_acc_stages(256) == 2 and e9.max_acc_stages(192) == 2
    with pytest.raises(ValueError):
        e9.tmem_alloc_columns(513)


def test_ex09_wgmma_vs_tcgen05():
    assert e9.accumulator_regs_per_thread_wgmma(64, 256) == 128
    f = e9.wgmma_vs_tcgen05_facts()
    assert f["wgmma"]["accumulator"] == "registers" and f["tcgen05"]["accumulator"] == "tmem"
    assert f["wgmma"]["max_m_per_instr"] == 64 and f["tcgen05"]["max_m_per_instr"] == 256
    assert f["tcgen05"]["issued_by"] == "single thread"


def test_ex09_tensor_quantization_properties():
    rng = np.random.default_rng(0)
    x = rng.normal(size=64) * 3
    q = e9.quantize_nvfp4_tensor(x)
    assert q.shape == x.shape
    for i in range(0, 64, 16):  # Every restored value lies on the scale × E2M1 grid.
        s, _ = e9.nvfp4_quantize_block(x[i:i + 16])
        grid = np.array(e9.e2m1_grid()) * s
        assert all(np.min(np.abs(grid - abs(v))) < 1e-9 for v in q[i:i + 16])
    assert np.all(e9.quantize_nvfp4_tensor(np.zeros(32)) == 0)
    assert np.allclose(e9.quantize_nvfp4_tensor(x * 2), q * 2)


# ============================================================== ex10
def test_ex10_rmsnorm_bytes():
    m = d = 8192
    u, f = e10.chain_elems("rmsnorm", m, d)
    assert u == 8 * m * d + 2 * m + d and f == 4 * m * d + d
    ub, fb = e10.chain_bytes("rmsnorm", m, d)
    assert ub == 1073790976 and fb == 536887296


def test_ex10_speedups_and_time():
    s = {c: e10.predicted_speedup(c, 8192, 8192) for c in ("rmsnorm", "rope", "swiglu", "adaln")}
    assert s["rmsnorm"] == pytest.approx(2.0, abs=1e-3)
    assert s["rope"] == pytest.approx(2.75) and s["swiglu"] == pytest.approx(8 / 3)
    assert s["adaln"] == pytest.approx(2.5, abs=1e-3)
    assert e10.predicted_time_us(1073790976, 6.4, eff=1.0) == pytest.approx(167.78, abs=0.01)
    assert e10.predicted_time_us(1073790976, 8.0) == pytest.approx(e10.predicted_time_us(1073790976, 6.4, eff=1.0))
    assert e10.predicted_time_us(1073790976, 8.0, eff=1.0) == pytest.approx(134.22, abs=0.01)


def test_ex10_gemm_is_compute_bound():
    kind, ai, ridge = e10.roofline_bound(2 * 8192 ** 3, 3 * 8192 ** 2 * 2, 2250e12, 8e12)
    assert kind == "compute" and ai == pytest.approx(2730.67, abs=0.01) and ridge == pytest.approx(281.25, abs=0.01)
    un, fu, frac = e10.epilogue_fusion_gain(8192, 8192, 8192)
    assert frac == pytest.approx(0.07905, abs=1e-5) and un > fu     # 41.94 / (488.67 + 41.94)
    assert e10.roofline_bound(8192, 3 * 8192 * 2, 2250e12, 8e12)[0] == "memory"  # elementwise
    kind_m, ai_m, ridge_m = e10.roofline_bound(2 * 8192 ** 3, 3 * 8192 ** 2 * 2, 1800e12, 6.4e12)   # part (c), 80% of both peaks
    assert kind_m == "compute" and ai_m == pytest.approx(2730.67, abs=0.01) and ridge_m == pytest.approx(281.25, abs=0.01)


def test_ex10_launch_bound_decode():
    ub, fb = e10.chain_bytes("rmsnorm", 1, 4096)
    tu, tf = e10.chain_time_us(ub, 4), e10.chain_time_us(fb, 1)
    assert 20.0 < tu < 20.1 and 5.0 < tf < 5.1
    assert 3.9 < tu / tf < 4.0                       # The ratio is close to the kernel-count ratio (4×), not the byte ratio (2×).
    assert tu / tf > e10.predicted_speedup("rmsnorm", 1, 4096)


def test_ex10_row_does_not_fit():
    assert e10.row_fits_in_regs(16384) and not e10.row_fits_in_regs(32768)
    m, d = 8192, 32768
    assert e10.rmsnorm_fused_elems(m, d, True) == 4 * m * d + d
    assert e10.rmsnorm_fused_elems(m, d, False) == 5 * m * d + d
    u = e10.chain_elems("rmsnorm", m, d)[0]
    assert u / e10.rmsnorm_fused_elems(m, d, False) == pytest.approx(1.6, abs=1e-3)


def test_ex10_traffic_counter_matches_formula():
    rng = np.random.default_rng(0)
    M, D = 8, 16
    x, r = (rng.normal(size=(M, D)).astype(np.float32) for _ in range(2))
    w = rng.normal(size=D).astype(np.float32)
    y1, h1, b1 = e10.rmsnorm_residual_eager(x, r, w)
    y2, h2, b2 = e10.rmsnorm_residual_fused(x, r, w)
    assert np.allclose(y1, y2, atol=1e-5) and np.allclose(h1, h2)
    assert b1 == 4 * (8 * M * D + 2 * M + D) and b2 == 4 * (4 * M * D + D)


# ============================================================== ex11
def test_ex11_online_stats():
    st = e11.online_stats([2, 5, 3, 7, 1, 4], 3)
    e = math.exp
    assert st[0][0] == 5 and st[0][1] == pytest.approx(e(-3) + 1 + e(-2))
    assert st[1][0] == 7
    assert st[1][1] == pytest.approx((e(-3) + 1 + e(-2)) * e(-2) + 1 + e(-6) + e(-3))
    x = np.array([2, 5, 3, 7, 1, 4.0])
    assert st[-1][1] == pytest.approx(np.exp(x - x.max()).sum())


def test_ex11_streaming_matches_naive():
    rng = np.random.default_rng(0)
    Q, K, V = (rng.normal(size=(48, 16)) for _ in range(3))
    for causal in (False, True):
        ref = e11.naive_attention(Q, K, V, causal)
        for block in (1, 7, 16, 48, 100):
            assert np.abs(e11.streaming_attention(Q, K, V, block, causal) - ref).max() < 1e-9


@pytest.mark.parametrize("nq,nk,expected", [(5, 2, [0, 0, 0, 1, 1.5]), (2, 5, [2.5, 3])])
def test_ex11_rectangular_causal(nq, nk, expected):
    Q, K = np.zeros((nq, 1)), np.zeros((nk, 1))
    V = np.arange(1.0, nk + 1)[:, None]
    assert e11.naive_attention(Q, K, V, causal=True).ravel() == pytest.approx(expected)
    for block in (1, 2, 5):
        out = e11.streaming_attention(Q, K, V, block, causal=True)
        assert out.ravel() == pytest.approx(expected)


def test_ex11_hand_two_tile():
    w = np.exp([0, 2, 4, 4.0])
    assert e11.hand_two_tile_output() == pytest.approx((w / w.sum()) @ np.array([1, 2, 3, 4.0]))
    assert e11.hand_two_tile_output() == pytest.approx(3.3844789, abs=1e-6)


def test_ex11_bug_variants():
    rng = np.random.default_rng(0)
    Q, K, V = (rng.normal(size=(64, 16)) for _ in range(3))
    ref = e11.naive_attention(Q, K, V)
    for bug in ("no_rescale_O", "no_rescale_l"):
        assert np.abs(e11.streaming_attention(Q, K, V, 8, bug=bug) - ref).max() > 1e-3
        # With one tile, the rescale bug does not show up.
        assert np.abs(e11.streaming_attention(Q, K, V, 64, bug=bug) - ref).max() < 1e-9
    big_q, big_k = Q * 30, K * 20
    assert np.isfinite(e11.streaming_attention(big_q, big_k, V, 8)).all()
    assert not np.isfinite(e11.streaming_attention(big_q, big_k, V, 8, bug="no_max")).all()


def test_ex11_causal_tiles():
    assert e11.causal_tiles(1024, 128, 128) == 36
    assert e11.causal_tiles(1024, 64, 32) == 272
    for t in (1, 2, 5, 8):
        assert e11.causal_tiles(t * 64, 64, 64) == t * (t + 1) // 2
    assert e11.causal_tiles(256, 64, 32) == 20


def test_ex11_backward_memory_and_flops():
    n, d, h = 16384, 128, 32
    assert e11.backward_saved_bytes(n, d, h, 1, flash=False) == 4 * h * n * d * 2 + h * n * n * 2 == 17716740096
    assert e11.backward_saved_bytes(n, d, h, 1, flash=True) == 536870912 + 32 * 16384 * 4
    assert e11.attention_flops(n, d, kind="bwd") / e11.attention_flops(n, d, kind="fwd") == 2.5
    assert e11.attention_flops(n, d, causal=True) == e11.attention_flops(n, d) / 2


def test_ex11_logsumexp_recompute():
    rng = np.random.default_rng(1)
    S = rng.normal(size=(5, 12)) * 4
    P = np.exp(S - S.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    assert np.abs(e11.recompute_P(S, e11.row_logsumexp(S)) - P).max() < 1e-12


# ============================================================== ex12
def test_ex12_layout_offsets():
    assert e12.idx2off(13, (4, 8), (8, 1)) == 11
    assert e12.idx2off(5, ((2, 2), 8), ((1, 16), 2)) == 3
    assert e12.compact_colex_stride((4, 8)) == (1, 4)
    assert e12.compact_colex_stride(((2, 2), 8)) == ((1, 2), 4)
    assert e12.idx2off(229, (32, 32), (32, 1)) == 167


def test_ex12_swizzle_and_banks():
    assert e12.swizzle(5, 0, 5, 167) == 162
    assert e12.column_read_ways(0, 0, 0) == 32
    assert e12.column_read_ways(5, 0, 5) == 1
    assert e12.column_read_ways(5, 0, 6) == 2


def test_ex12_local_tile_and_composition():
    tile, start, zipped = e12.local_tile_2d((32, 32), (32, 1), (16, 16), (1, 0))
    assert tile == ((16, 16), (32, 1)) and start == 512
    assert zipped == (((16, 16), (2, 2)), ((32, 1), (512, 16)))
    assert e12.compose_offsets((32, 32), (32, 1), (8, 4), (4, 1)) == e12.layout_offsets((8, 4), (128, 32))


def test_ex12_smem_budget():
    s = e12.stage_bytes(128, 128, 64)
    assert (s["a"], s["b"], s["ab"], s["expect_tx"]) == (16384, 16384, 32768, 32768)
    assert e12.auto_stages(32768, 16384) == 6
    assert e12.smem_total(128, 16384, 6, 32768) == 213120
    assert e12.ctas_per_sm_smem(213120) == 1
    # A smaller cap exposes the different K2 and K4 reserve policies.
    assert e12.persistent_stages(32768, 0, cap=230400) == 7
    assert e12.auto_stages(32768, 0, cap=230400) == 6
    assert e12.persistent_stages(32768, 0) == 7 and e12.smem_total(256, 0, 7, 32768) == 229632
    assert e12.smem_flop_per_byte(128, 128, 64, 32768) == 64


def test_ex12_tmem_alloc():
    assert [e12.tmem_alloc_columns(c) for c in (1, 32, 33, 128, 192, 256, 512)] == [32, 32, 64, 128, 256, 256, 512]
    with pytest.raises(ValueError):
        e12.tmem_alloc_columns(513)


def test_ex12_roofline():
    t = e12.kernel_table()
    assert t["K1"]["ai"] == pytest.approx(1 / 12)
    assert round(t["K1"]["bw"] / 1e9) == 5033 and e12.pct(t["K1"]["bw"], e12.BW_MODEL) == 78.6
    assert round(t["K1"]["t_min_mem"] * 1e6, 2) == 31.46
    assert round(t["K2a"]["ai"], 1) == 1365.3
    assert round(t["K2a"]["flops"] / 1e12, 1) == 1145.3 and e12.pct(t["K2a"]["flops"], e12.BF16_SPEC) == 50.9
    assert e12.pct(t["K2a"]["flops"], e12.BF16_MODEL) == 63.6
    assert round(t["K2b"]["flops"] / 1e12, 1) == 1374.4 and e12.pct(t["K2b"]["flops"], e12.BF16_MODEL) == 76.4
    assert round(t["K4"]["flops"] / 1e12, 1) == 687.2 and e12.pct(t["K4"]["flops"], e12.BF16_MODEL) == 38.2
    assert round(t["K5b"]["ai"], 2) == 2621.44 and e12.pct(t["K5b"]["flops"], e12.NVFP4_SPEC) == 31.8
    assert t["K6"]["ai"] == 512 and round(t["K6"]["flops"] / 1e12, 1) == 134.2


def test_ex12_static_layout_model_and_overhead():
    static3 = e12.compile_static_add_one(3)
    assert static3([10, 11, 12, 13, 14]) == [11, 12, 13, 13, 14]       # The last two elements are not processed.
    assert e12.compile_dynamic_add_one()([10, 11, 12, 13, 14]) == [11, 12, 13, 14, 15]
    assert e12.dlpack_overhead_pct(3, 2, 40) == 15.0 and e12.dlpack_overhead_pct(3, 3, 40) == 22.5


def test_ex12_ncu_triage():
    assert e12.triage(e12.CASE_K2A) == "compute"
    assert e12.triage(e12.CASE_K4) == "l1tex"
    assert e12.triage(e12.CASE_K6) == "underfilled"
    assert e12.triage({**e12.CASE_K2A, "duration_us": 3.0}) == "launch"
