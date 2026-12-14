# -*- coding: utf-8 -*-
"""Checks for the solution modules ex07 to ex12. Runs from the book root or from inside exercises/.

    python -m pytest -q exercises/test_part2.py
Each test checks a hand-calculated value. Some tests assert a range. No test checks the code output by running the same code again.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))

import ex07_mbarrier_pipeline as e7  # noqa: E402
import ex08_nvfp4_tmem as e8  # noqa: E402
import ex09_online_softmax as e9  # noqa: E402
import ex10_fusion_traffic as e10  # noqa: E402
import ex11_ncu_triage as e11  # noqa: E402
import ex12_parallelism_sizing as e12  # noqa: E402


# ------------------------------------------------------------------ ex07
def test_ex07_stage_and_phase():
    assert e7.stage_and_phase(11, 4) == (3, 0)
    assert e7.stage_and_phase(13, 4) == (1, 1)
    assert e7.stage_and_phase(4, 4) == (0, 1)
    # The phase flips once per lap (every stages iterations).
    assert [e7.stage_and_phase(k, 3)[1] for k in range(12)] == [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]


def test_ex07_max_stages():
    assert 16384 + 32768 == 49152
    assert e7.max_stages(16384, 32768) == 4
    assert e7.max_stages(16384, 16384, reserve=0) == 7  # 232448 // 32768


def test_ex07_full_barrier_needs_pending_and_tx_zero():
    ev = [("arrive_expect_tx", 16384), ("complete_tx", 8192), ("complete_tx", 8192)]
    assert e7.simulate_full_barrier(1, ev) == [0, 0, 1]
    # If the TMA finishes first (tx is negative), the phase still does not flip before the arrival.
    assert e7.simulate_full_barrier(1, [("complete_tx", 100), ("arrive_expect_tx", 100)]) == [0, 1]
    # With count 2, two arrivals are needed.
    assert e7.simulate_full_barrier(2, [("arrive",), ("arrive",)]) == [0, 1]


def test_ex07_try_wait_parity_semantics():
    assert e7.wait_succeeds(0, 0) is False   # consumer: waits for the first phase to complete
    assert e7.wait_succeeds(0, 1) is True    # producer: the slot starts empty, so it passes at once
    assert e7.wait_succeeds(1, 0) is True    # after the first phase completes
    assert e7.wait_succeeds(1, 1) is False


def test_ex07_pipeline_bugs():
    ok = e7.simulate_pipeline(16, 4)
    assert ok["status"] == "ok" and ok["producer_k"] == ok["consumer_k"] == 16
    d1 = e7.simulate_pipeline(16, 4, producer_parity_fix=False)
    assert (d1["status"], d1["producer_k"], d1["consumer_k"]) == ("deadlock", 0, 0)
    d2 = e7.simulate_pipeline(16, 4, empty_count=2, consumer_arrivals=1)
    assert (d2["status"], d2["producer_k"], d2["consumer_k"]) == ("deadlock", 4, 4)
    r = e7.simulate_pipeline(16, 4, consumer_parity_fix=False)
    assert r["status"] == "race" and r["consumer_k"] == 0
    # It is correct when empty_count matches the number of arrivals.
    assert e7.simulate_pipeline(16, 4, empty_count=2, consumer_arrivals=2)["status"] == "ok"


def test_ex07_pipeline_time_and_min_stages():
    assert e7.pipeline_total_time(6, 2, 8, 2) == 32
    assert e7.pipeline_total_time(6, 8, 8, 2) == 20
    assert e7.min_stages_to_hide_latency(8, 2) == 5
    assert e7.pipeline_total_time(100, 5, 8, 2) == 8 + 100 * 2     # the latency is fully hidden
    assert e7.pipeline_total_time(100, 4, 8, 2) > 8 + 100 * 2      # one stage too few makes it slower


# ------------------------------------------------------------------ ex08
def test_ex08_e2m1_grid_and_rounding():
    assert e8.e2m1_grid() == [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    got = [e8.quantize_e2m1(x) for x in (2.4, 2.5, 5.0, 7.3, 0.75)]
    assert got == [2.0, 2.0, 4.0, 6.0, 1.0]
    assert e8.quantize_e2m1(-0.2) == 0 and e8.quantize_e2m1(-5.0) == -4.0


def test_ex08_exact_midpoints_and_neighbors():
    grid = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    for i, (a, b) in enumerate(zip(grid, grid[1:])):
        mid = (a + b) / 2
        assert e8.quantize_e2m1(np.nextafter(mid, a)) == a
        assert e8.quantize_e2m1(mid) == (b if i % 2 else a)
        assert e8.quantize_e2m1(np.nextafter(mid, b)) == b
    assert np.signbit(e8.quantize_e2m1(-0.2))


def test_ex08_scale_boundaries():
    for amax in [6 * 2**-6, 1344]:
        x = np.linspace(-amax, amax, 16)
        np.testing.assert_array_equal(e8.quantize_nvfp4_tensor(2*x), 2*e8.quantize_nvfp4_tensor(x))
    for amax in [0.008, 2688]:
        x = np.full(16, amax)
        assert not np.array_equal(e8.quantize_nvfp4_tensor(2*x), 2*e8.quantize_nvfp4_tensor(x))


def test_ex08_mxfp4_scale_amax10():
    assert e8.mx_scale_exponent(10) == 1
    e, deq = e8.mxfp4_quantize_block([10.0, 1.0])
    assert e == 1 and deq[0] == 8.0            # 10/2 = 5 → 4 → 8, error 2
    assert e8.mx_scale_exponent(6) == 0      # floor(log2 6)=2 → 2−2
    assert e8.mx_scale_exponent(0.75) == -3  # floor(log2 0.75)=−1 → −1−2
    assert e8.mx_scale_exponent(0) == 0


def test_ex08_nvfp4_scale_and_error():
    assert e8.round_e4m3(10 / 6) == 1.625
    assert e8.nvfp4_block_scale(10) == 1.625
    s, deq = e8.nvfp4_quantize_block([10.0] + [0.0] * 15)
    assert s == 1.625 and deq[0] == 9.75       # 10/1.625=6.15 → 6 → 9.75
    block = [10, -3, 0.7, 4.4, 1.1, -8.2, 0.1, 2.9, 5.5, -6.1, 0.4, 7.7, -1.6, 3.3, 9.1, -0.9]
    r = e8.compare_mx_nvfp4(block)
    assert r["amax_err"][0] == pytest.approx(2.0) and r["amax_err"][1] == pytest.approx(0.25)
    assert e8.round_e4m3(1e-5) == 0.0 and e8.round_e4m3(500) == 448.0


def test_ex08_bits_per_element():
    assert e8.bits_per_element(8, 32) == 8.25
    assert e8.bits_per_element(4, 32) == 4.25
    assert e8.bits_per_element(4, 16) == 4.5


def test_ex08_tmem_sizing():
    assert e8.tmem_total_bytes() == 262144
    assert e8.tmem_alloc_columns(192) == 256 and e8.tmem_alloc_columns(1) == 32 and e8.tmem_alloc_columns(512) == 512
    assert e8.max_acc_stages(128) == 4 and e8.max_acc_stages(256) == 2 and e8.max_acc_stages(192) == 2
    with pytest.raises(ValueError):
        e8.tmem_alloc_columns(513)


def test_ex08_wgmma_vs_tcgen05():
    assert e8.accumulator_regs_per_thread_wgmma(64, 256) == 128
    f = e8.wgmma_vs_tcgen05_facts()
    assert f["wgmma"]["accumulator"] == "registers" and f["tcgen05"]["accumulator"] == "tmem"
    assert f["wgmma"]["max_m_per_instr"] == 64 and f["tcgen05"]["max_m_per_instr"] == 256
    assert f["tcgen05"]["issued_by"] == "single thread"


def test_ex08_tensor_quantization_properties():
    rng = np.random.default_rng(0)
    x = rng.normal(size=64) * 3
    q = e8.quantize_nvfp4_tensor(x)
    assert q.shape == x.shape
    for i in range(0, 64, 16):  # Every restored value lies on the scale × E2M1 grid.
        s, _ = e8.nvfp4_quantize_block(x[i:i + 16])
        grid = np.array(e8.e2m1_grid()) * s
        assert all(np.min(np.abs(grid - abs(v))) < 1e-9 for v in q[i:i + 16])
    assert np.all(e8.quantize_nvfp4_tensor(np.zeros(32)) == 0)
    assert np.allclose(e8.quantize_nvfp4_tensor(x * 2), q * 2)


# ------------------------------------------------------------------ ex09
def test_ex09_online_stats():
    st = e9.online_stats([2, 5, 3, 7, 1, 4], 3)
    e = math.exp
    assert st[0][0] == 5 and st[0][1] == pytest.approx(e(-3) + 1 + e(-2))
    assert st[1][0] == 7
    assert st[1][1] == pytest.approx((e(-3) + 1 + e(-2)) * e(-2) + 1 + e(-6) + e(-3))
    x = np.array([2, 5, 3, 7, 1, 4.0])
    assert st[-1][1] == pytest.approx(np.exp(x - x.max()).sum())


def test_ex09_streaming_matches_naive():
    rng = np.random.default_rng(0)
    Q, K, V = (rng.normal(size=(48, 16)) for _ in range(3))
    for causal in (False, True):
        ref = e9.naive_attention(Q, K, V, causal)
        for block in (1, 7, 16, 48, 100):
            assert np.abs(e9.streaming_attention(Q, K, V, block, causal) - ref).max() < 1e-9


def test_ex09_hand_two_tile():
    w = np.exp([0, 2, 4, 4.0])
    assert e9.hand_two_tile_output() == pytest.approx((w / w.sum()) @ np.array([1, 2, 3, 4.0]))
    assert e9.hand_two_tile_output() == pytest.approx(3.3844789, abs=1e-6)


def test_ex09_bug_variants():
    rng = np.random.default_rng(0)
    Q, K, V = (rng.normal(size=(64, 16)) for _ in range(3))
    ref = e9.naive_attention(Q, K, V)
    for bug in ("no_rescale_O", "no_rescale_l"):
        assert np.abs(e9.streaming_attention(Q, K, V, 8, bug=bug) - ref).max() > 1e-3
        # With one tile, the rescale bug does not show up.
        assert np.abs(e9.streaming_attention(Q, K, V, 64, bug=bug) - ref).max() < 1e-9
    big_q, big_k = Q * 30, K * 20
    assert np.isfinite(e9.streaming_attention(big_q, big_k, V, 8)).all()
    assert not np.isfinite(e9.streaming_attention(big_q, big_k, V, 8, bug="no_max")).all()


def test_ex09_causal_tiles():
    assert e9.causal_tiles(1024, 128, 128) == 36
    assert e9.causal_tiles(1024, 64, 32) == 272
    for t in (1, 2, 5, 8):
        assert e9.causal_tiles(t * 64, 64, 64) == t * (t + 1) // 2
    assert e9.causal_tiles(256, 64, 32) == 20


def test_ex09_backward_memory_and_flops():
    n, d, h = 16384, 128, 32
    assert e9.backward_saved_bytes(n, d, h, 1, flash=False) == 4 * h * n * d * 2 + h * n * n * 2 == 17716740096
    assert e9.backward_saved_bytes(n, d, h, 1, flash=True) == 536870912 + 32 * 16384 * 4
    assert e9.attention_flops(n, d, kind="bwd") / e9.attention_flops(n, d, kind="fwd") == 2.5
    assert e9.attention_flops(n, d, causal=True) == e9.attention_flops(n, d) / 2


def test_ex09_logsumexp_recompute():
    rng = np.random.default_rng(1)
    S = rng.normal(size=(5, 12)) * 4
    P = np.exp(S - S.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    assert np.abs(e9.recompute_P(S, e9.row_logsumexp(S)) - P).max() < 1e-12


# ------------------------------------------------------------------ ex10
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
    assert e10.predicted_time_us(1073790976, 6.2217, eff=1.0) == pytest.approx(172.59, abs=0.01)   # measured copy rate, 1.0738e9 B / 6.2217e12 B/s
    assert e10.predicted_time_us(1073790976, 8.0) < e10.predicted_time_us(1073790976, 6.2217, eff=1.0)   # 167.78 us at 8 TB/s x 0.8


def test_ex10_gemm_is_compute_bound():
    kind, ai, ridge = e10.roofline_bound(2 * 8192 ** 3, 3 * 8192 ** 2 * 2, 2250e12, 8e12)
    assert kind == "compute" and ai == pytest.approx(2730.67, abs=0.01) and ridge == pytest.approx(281.25, abs=0.01)
    un, fu, frac = e10.epilogue_fusion_gain(8192, 8192, 8192)
    assert frac == pytest.approx(0.0811, abs=1e-4) and un > fu     # 43.15 / (488.67 + 43.15) = 0.08113 (B300 measured copy rate)
    assert e10.roofline_bound(8192, 3 * 8192 * 2, 2250e12, 8e12)[0] == "memory"  # elementwise
    kind_m, ai_m, ridge_m = e10.roofline_bound(2 * 8192 ** 3, 3 * 8192 ** 2 * 2, 1770.6e12, 6.2217e12)   # part (c), measured roof
    assert kind_m == "compute" and ai_m == pytest.approx(2730.67, abs=0.01) and ridge_m == pytest.approx(284.58, abs=0.01)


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


# ------------------------------------------------------------------ ex11
def test_ex11_classify_bound():
    cases = [((12, 87), "memory-bound"), ((85, 30), "compute-bound"), ((18, 22), "latency-bound"),
             ((75, 80), "memory-bound"), ((50, 50), "balanced")]
    for args, want in cases:
        assert e11.classify_bound(*args) == want


def test_ex11_occupancy():
    assert e11.occupancy_limiter(256, 128, 48 * 1024) == (2, "registers", 0.25)
    blocks, lim, occ = e11.occupancy_limiter(256, 32, 100 * 1024)
    assert lim == "smem" and blocks == 2
    assert e11.occupancy_limiter(1024, 32, 0)[2] == 1.0


def test_ex11_stall_fix():
    st = {"long_scoreboard": 55, "barrier": 20, "short_scoreboard": 10, "not_selected": 12, "wait": 3}
    assert e11.top_stall_fix(st)[0] == "long_scoreboard"
    assert e11.top_stall_fix({"math_pipe_throttle": 62, "not_selected": 25, "wait": 13}) == (
        "math_pipe_throttle", "use_tensor_cores_or_lower_precision")
    assert e11.top_stall_fix({"not_selected": 90, "wait": 10})[0] == "wait"  # not_selected is not a bottleneck candidate


def test_ex11_coalescing_and_banks():
    assert [e11.sectors_per_request(s) for s in (1, 2, 4, 32)] == [4, 8, 16, 32]
    assert [e11.bank_conflict_ways(s) for s in (1, 2, 3, 4, 32)] == [1, 2, 1, 4, 32]
    assert e11.sectors_per_request(1, elem_bytes=8) == 8  # 8 B elements span 256 B


def test_ex11_triage_table():
    rows = {
        "A": (dict(sm_pct=8, dram_pct=91, duration_us=420, sectors_per_request=4.0, stalls={"long_scoreboard": 70}),
              ("memory-bound", "reduce_bytes_fuse_or_compress")),
        "B": (dict(sm_pct=35, dram_pct=30, duration_us=900, sectors_per_request=4.0, stalls={"long_scoreboard": 55, "wait": 5}),
              ("latency-bound", "prefetch_cp_async_or_improve_locality")),
        "C": (dict(sm_pct=12, dram_pct=18, duration_us=3.2, sectors_per_request=4.0, stalls={"wait": 50}),
              ("launch-bound", "fuse_kernels_or_cuda_graph")),
        "D": (dict(sm_pct=20, dram_pct=78, duration_us=600, sectors_per_request=16, stalls={"long_scoreboard": 60}),
              ("memory-bound", "fix_coalescing")),
        "E": (dict(sm_pct=88, dram_pct=25, duration_us=1500, sectors_per_request=4.0, stalls={"math_pipe_throttle": 62, "not_selected": 20}),
              ("compute-bound", "use_tensor_cores_or_lower_precision")),
    }
    for name, (t, want) in rows.items():
        assert e11.triage(t) == want, name


def test_ex11_determinism():
    assert e11.float_sum_distinct_results() > 1          # A change of order changes the bits.
    x = np.random.default_rng(3).normal(size=1001).astype(np.float32)
    assert e11.fixed_tree_sum(x) == e11.fixed_tree_sum(x.copy())
    assert e11.fixed_tree_sum(np.ones(1000)) == 1000.0
    src = "torch.backends.cudnn.benchmark = True\ny = x @ w\nout.index_add_(0, idx, vals)"
    assert e11.determinism_audit(src) == ["cudnn_benchmark", "missing_cublas_workspace_config",
                                          "missing_deterministic_flag", "scatter_add", "unseeded"]
    good = ("import os; os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'\ntorch.manual_seed(0)\n"
            "torch.use_deterministic_algorithms(True)\ny = x @ w")
    assert e11.determinism_audit(good) == []
    assert "float_atomicAdd" in e11.determinism_audit("__global__ void k(float* s){ atomicAdd(&s[0], 1.0f); }")


# ------------------------------------------------------------------ ex12
def test_ex12_zero_memory():
    gib = lambda t: sum(t) / 2 ** 30  # noqa: E731  (GiB = 2^30 B)
    assert gib(e12.adam_bytes_per_gpu(7e9, 8, 0)) == pytest.approx(104.31, abs=0.01)  # 112e9 B = 104.308 GiB
    assert gib(e12.adam_bytes_per_gpu(7e9, 8, 1)) == pytest.approx(35.86, abs=0.01)   # 38.5e9 B
    assert gib(e12.adam_bytes_per_gpu(7e9, 8, 2)) == pytest.approx(24.45, abs=0.01)   # 26.25e9 B: param 14 + grad 1.75 + optim 10.5 (GB)
    assert gib(e12.adam_bytes_per_gpu(7e9, 8, 3)) == pytest.approx(13.04, abs=0.01)   # 14e9 B


def test_ex12_ring_allreduce():
    assert e12.ring_allreduce_bytes(2e9, 8) == pytest.approx(3.5e9)
    assert e12.ring_allreduce_bytes(100, 2) == 100
    assert e12.ring_allreduce_bytes(100, 10 ** 6) == pytest.approx(200, abs=1e-3)
    assert e12.ring_allreduce_time_s(2e9, 8, e12.NVLINK_EFF_BPS) * 1e3 == pytest.approx(4.8611, abs=1e-3)  # 3.5e9 / 720e9
    assert e12.ring_allreduce_time_s(2e9, 8, e12.IB_EFF_BPS) * 1e3 == pytest.approx(87.5, abs=1e-6)
    assert e12.ring_allreduce_time_s(100, 1, 1e9) == 0


def test_ex12_tp_comm():
    b = e12.tp_comm_bytes_per_layer(4096, 1, 8192, 8)
    assert b == pytest.approx(4 * 1.75 * 67108864)
    assert b / e12.NVLINK_EFF_BPS * 1e3 == pytest.approx(0.6524, abs=1e-3)  # 469.76e6 B / 720 GB/s
    assert b / e12.IB_EFF_BPS * 1e3 == pytest.approx(11.744, abs=1e-3)
    assert 80 * b / e12.IB_EFF_BPS == pytest.approx(0.9395, abs=1e-3)


def test_ex12_pipeline_bubble():
    assert e12.pp_bubble_fraction(8, 32) == pytest.approx(7 / 39)
    assert e12.pp_min_microbatches(8, 0.05) == 133
    assert e12.pp_bubble_fraction(8, 133) <= 0.05 < e12.pp_bubble_fraction(8, 132)
    assert e12.pp_bubble_fraction(1, 4) == 0


def test_ex12_overlap():
    assert e12.overlap_times([10] * 4, [12] * 4) == (88, 58)
    assert e12.overlap_times([10] * 4, [6] * 4) == (64, 46)
    s, o = e12.overlap_times([80], [20])
    assert s == o == 100                      # With one bucket, there is no overlap.
    for comm in ([1] * 4, [10] * 4, [30] * 4):  # Invariant: max(sum of compute, sum of communication) ≤ overlapped ≤ serial
        s, o = e12.overlap_times([10] * 4, comm)
        assert max(40, sum(comm)) <= o <= s


def test_ex12_ep_and_cp_bytes():
    assert e12.ep_alltoall_bytes(8192, 4096, 2, 8) == 117440512
    assert 4 * e12.ep_alltoall_bytes(8192, 4096, 2, 8) == 469762048
    assert e12.cp_ring_kv_bytes_fwd(32768, 1, 1024, 4) == 100663296
    assert e12.ep_alltoall_bytes(8192, 4096, 2, 1) == 0


def test_ex12_config_search():
    act = 20e9 / 2 ** 30                                            # 20 x 10^9 B = 18.6 GiB of activations
    assert e12.config_memory_gib(70e9, 8, 1, 8, act) == pytest.approx(63.44, abs=0.01)  # 68.125e9 B
    feas = e12.feasible_configs(70e9, 64, 268.6, act)              # B300: 268.6 GiB (288.4 x 10^9 B) per GPU
    assert (8, 1, 8) in feas and (4, 2, 8) in feas and (4, 1, 16) in feas
    assert (1, 1, 64) not in feas                                   # 313.125e9 B = 291.6 GiB > 268.6 GiB
    assert len(feas) == 15
    assert all(e12.config_memory_gib(70e9, *c[:2], c[2], act) <= 268.6 for c in feas)
    assert all(a * b * c == 64 for a, b, c in feas)
