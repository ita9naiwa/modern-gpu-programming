"""Tests for the Chapter 14 basic exercises and practice problems. Run from the book root: `python -m pytest -q exercises/test_practice_ch14.py`

The expected values are the hand-worked values written in the practice solutions, entered as *literals*
(the values are not copied from the output of the answer module).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex14_parallelism_sizing as e14  # noqa: E402
import practice_ch14 as p  # noqa: E402

GB = 1e9      # decimal GB (10^9 bytes)


# ============================================================== Basic exercises (ex14)
def test_ex14_zero_memory():
    gib = lambda t: sum(t) / 2 ** 30  # noqa: E731  (GiB = 2^30 B)
    assert gib(e14.adam_bytes_per_gpu(7e9, 8, 0)) == pytest.approx(104.31, abs=0.01)  # 112e9 B = 104.308 GiB
    assert gib(e14.adam_bytes_per_gpu(7e9, 8, 1)) == pytest.approx(35.86, abs=0.01)   # 38.5e9 B
    assert gib(e14.adam_bytes_per_gpu(7e9, 8, 2)) == pytest.approx(24.45, abs=0.01)   # 26.25e9 B: param 14 + grad 1.75 + optim 10.5 (GB)
    assert gib(e14.adam_bytes_per_gpu(7e9, 8, 3)) == pytest.approx(13.04, abs=0.01)   # 14e9 B


def test_ex14_ring_allreduce():
    assert e14.ring_allreduce_bytes(2e9, 8) == pytest.approx(3.5e9)
    assert e14.ring_allreduce_bytes(100, 2) == 100
    assert e14.ring_allreduce_bytes(100, 10 ** 6) == pytest.approx(200, abs=1e-3)
    assert e14.ring_allreduce_time_s(2e9, 8, e14.NVLINK_EFF_BPS) * 1e3 == pytest.approx(4.8611, abs=1e-3)  # 3.5e9 / 720e9
    assert e14.ring_allreduce_time_s(2e9, 8, e14.IB_EFF_BPS) * 1e3 == pytest.approx(87.5, abs=1e-6)
    assert e14.ring_allreduce_time_s(100, 1, 1e9) == 0


def test_ex14_tp_comm():
    b = e14.tp_comm_bytes_per_layer(4096, 1, 8192, 8)
    assert b == pytest.approx(4 * 1.75 * 67108864)
    assert b / e14.NVLINK_EFF_BPS * 1e3 == pytest.approx(0.6524, abs=1e-3)  # 469.76e6 B / 720 GB/s
    assert b / e14.IB_EFF_BPS * 1e3 == pytest.approx(11.744, abs=1e-3)
    assert 80 * b / e14.IB_EFF_BPS == pytest.approx(0.9395, abs=1e-3)


def test_ex14_pipeline_bubble():
    assert e14.pp_bubble_fraction(8, 32) == pytest.approx(7 / 39)
    assert e14.pp_min_microbatches(8, 0.05) == 133
    assert e14.pp_bubble_fraction(8, 133) <= 0.05 < e14.pp_bubble_fraction(8, 132)
    assert e14.pp_bubble_fraction(1, 4) == 0


def test_ex14_overlap():
    assert e14.overlap_times([10] * 4, [12] * 4) == (88, 58)
    assert e14.overlap_times([10] * 4, [6] * 4) == (64, 46)
    s, o = e14.overlap_times([80], [20])
    assert s == o == 100                      # With one bucket, there is no overlap.
    for comm in ([1] * 4, [10] * 4, [30] * 4):  # Invariant: max(sum of compute, sum of communication) ≤ overlapped ≤ serial
        s, o = e14.overlap_times([10] * 4, comm)
        assert max(40, sum(comm)) <= o <= s


def test_ex14_ep_and_cp_bytes():
    assert e14.ep_alltoall_bytes(8192, 4096, 2, 8) == 117440512
    assert 4 * e14.ep_alltoall_bytes(8192, 4096, 2, 8) == 469762048
    assert e14.cp_ring_kv_bytes_fwd(32768, 1, 1024, 4) == 100663296
    assert e14.ep_alltoall_bytes(8192, 4096, 2, 1) == 0


def test_ex14_config_search():
    act = 20e9 / 2 ** 30                                            # 20 x 10^9 B = 18.6 GiB of activations
    assert e14.config_memory_gib(70e9, 8, 1, 8, act) == pytest.approx(63.44, abs=0.01)  # 68.125e9 B
    feas = e14.feasible_configs(70e9, 64, 268.6, act)              # B300: 268.6 GiB (288.4 x 10^9 B) per GPU
    assert (8, 1, 8) in feas and (4, 2, 8) in feas and (4, 1, 16) in feas
    assert (1, 1, 64) not in feas                                   # 313.125e9 B = 291.6 GiB > 268.6 GiB
    assert len(feas) == 15
    assert all(e14.config_memory_gib(70e9, *c[:2], c[2], act) <= 268.6 for c in feas)
    assert all(a * b * c == 64 for a, b, c in feas)


# ============================================================== Practice problem 1: modeled all-reduce bandwidth
def test_practice_ch14_p1_bandwidths():
    alg, bus = p.algbw_busbw(2e9, 0.0104, 8)
    assert alg / GB == pytest.approx(192.3077, abs=1e-3)
    assert bus / GB == pytest.approx(336.5385, abs=1e-3)           # 192.31 x 1.75
    assert bus / 720e9 == pytest.approx(0.4674, abs=1e-4)          # NVLink 720 GB/s per GPU
    alg2, bus2 = p.algbw_busbw(2e9, 0.130, 16)
    assert alg2 / GB == pytest.approx(15.3846, abs=1e-3)
    assert bus2 / GB == pytest.approx(28.8462, abs=1e-3)           # 15.38 x 1.875
    assert bus2 / 40e9 == pytest.approx(0.7212, abs=1e-4)


def test_practice_ch14_p1_floor_and_naive():
    assert p.bus_factor("allreduce", 8) == 1.75 and p.bus_factor("allgather", 8) == 0.875
    assert p.allreduce_floor_ms(2e9, 8, 720e9) == pytest.approx(4.8611, abs=1e-3)
    assert p.allreduce_floor_ms(2e9, 16, 40e9) == pytest.approx(93.75)
    assert 130 / p.allreduce_floor_ms(2e9, 16, 40e9) == pytest.approx(1.3867, abs=1e-3)
    assert p.naive_gather_ms(2e9, 8, 720e9) == pytest.approx(19.4444, abs=1e-3)
    # Hierarchical bound: NVLink ring (4.8611 ms) plus the IB step on 0.25 GB per GPU (6.25 ms) = 11.11 ms.
    hier = p.allreduce_floor_ms(2e9, 8, 720e9) + p.allreduce_floor_ms(0.25e9, 2, 40e9)
    assert hier == pytest.approx(11.1111, abs=1e-3) and 130 / hier == pytest.approx(11.7, abs=1e-2)
    assert 10.4 / p.allreduce_floor_ms(2e9, 8, 720e9) == pytest.approx(2.14, abs=5e-3)     # run A versus its flat-ring bound
    assert p.naive_gather_ms(2e9, 8, 720e9) / p.allreduce_floor_ms(2e9, 8, 720e9) == pytest.approx(4.0)   # problem 1(e)


# ============================================================== Problem 2: ZeRO stage before running out of memory
def test_practice_ch14_p2_zero_table():
    t = p.zero_table(60e9, 8, 18)                                   # 60B model, 8 B300 GPUs, 18 GB activations
    assert t == {0: pytest.approx(978.0), 1: pytest.approx(348.0), 2: pytest.approx(243.0), 3: pytest.approx(138.0)}
    assert 288.4 - t[2] == pytest.approx(45.4)                      # memory left with ZeRO-2 (288.4 x 10^9 B budget)
    assert p.min_zero_stage(60e9, 8, 18, 288.4) == 2
    assert p.min_zero_stage(60e9, 8, 18, 40) is None
    assert p.min_zero_stage(60e9, 8, 18, 150) == 3
    assert p.zero_comm_multiplier(2) == 1.0 and p.zero_comm_multiplier(3) == 1.5
    assert t[0] / 288.4 == pytest.approx(3.4, abs=0.05)             # DDP total is 3.4 times the budget
    assert t[2] / 288.4 * 100 == pytest.approx(84, abs=0.5)         # ZeRO-2 uses 84 % of the budget


# ============================================================== Problem 3: DDP buckets
def test_practice_ch14_p3_bucket_sweep():
    exp = {1e6: (2000, 293.95), 5e6: (400, 0.534), 25e6: (80, 1.472), 100e6: (20, 4.988), 500e6: (4, 23.738), 2e9: (1, 94.05)}
    for b, (nb, exposed) in exp.items():
        r = p.bucket_overlap(2e9, b, 16, 40e9, 10e-6, 0.4)
        assert r["buckets"] == nb
        assert r["exposed_ms"] == pytest.approx(exposed, abs=1e-2)


def test_practice_ch14_p3_bucket_details():
    r = p.bucket_overlap(2e9, 1e6, 16, 40e9, 10e-6, 0.4)
    assert r["comm_each_ms"] == pytest.approx(0.346875)             # 300 µs latency + 46.875 µs transfer
    assert r["comm_total_ms"] == pytest.approx(693.75)              # longer than the 400 ms backward time, so communication is the bottleneck
    one = p.bucket_overlap(2e9, 2e9, 16, 40e9, 10e-6, 0.4)
    assert one["serial_ms"] == pytest.approx(494.05) and one["total_ms"] == pytest.approx(494.05)   # nothing to overlap with


# ============================================================== Problem 4: EP all-to-all
def test_practice_ch14_p4_ep_split_and_time():
    s8 = p.ep_alltoall_split(8192, 4096, 2, 8)
    assert s8["total"] == 134_217_728 and s8["nvlink"] == 117_440_512 and s8["ib"] == 0
    assert p.alltoall_time_ms(s8) == pytest.approx(0.1631, abs=1e-4)
    s16 = p.ep_alltoall_split(8192, 4096, 2, 16)
    assert (s16["local"], s16["nvlink"], s16["ib"]) == (8_388_608, 58_720_256, 67_108_864)
    assert p.alltoall_time_ms(s16) == pytest.approx(1.6777, abs=1e-4)
    assert 4 * 60 * p.alltoall_time_ms(s16) == pytest.approx(402.65, abs=1e-2)
    assert 4 * 60 * p.alltoall_time_ms(s8) == pytest.approx(39.15, abs=1e-2)
    nv16, ib16 = p.alltoall_link_times_ms(s16)
    assert nv16 == pytest.approx(0.0816, abs=1e-4) and ib16 == pytest.approx(1.6777, abs=1e-4)
    assert ib16 / nv16 == pytest.approx(20.6, abs=0.05)                  # 18 x 1.14 = 20.6 times the NVLink time
    assert p.alltoall_time_ms(s16) / p.alltoall_time_ms(s8) == pytest.approx(10.3, abs=0.05)


def test_practice_ch14_p4_node_limited_routing():
    s = p.ep_alltoall_split(8192, 4096, 2, 16, remote_node_frac=0.25)
    assert s["ib"] == 33_554_432 and s["nvlink"] == 88_080_384 and s["local"] == 12_582_912
    assert p.alltoall_time_ms(s) == pytest.approx(0.8389, abs=1e-4)
    assert p.alltoall_link_times_ms(s)[0] == pytest.approx(0.1223, abs=1e-4)   # NVLink share, 88,080,384 B
    assert p.ep_alltoall_split(8192, 4096, 2, 32)["ib"] == 100_663_296
    s4 = p.ep_alltoall_split(8192, 4096, 2, 4)                       # inside one node: the IB share is 0 (never negative)
    assert (s4["local"], s4["nvlink"], s4["ib"]) == (33_554_432, 100_663_296, 0)


# ============================================================== Problem 5: inference capacity
def test_practice_ch14_p5_kv_capacity():
    gqa = p.kv_bytes_per_token(80, 8, 128)
    mha = p.kv_bytes_per_token(80, 64, 128)
    assert (gqa, mha) == (327_680, 2_621_440)
    assert p.paged_tokens(1500) == 1504 and p.paged_tokens(1500, 16) // 16 == 94
    free = 8 * 288.4e9 * 0.9 - 140e9                                 # 8 B300 GPUs, 90 % in use, 140 GB of weights
    assert free == pytest.approx(1936.48e9)
    assert p.max_requests(free, 4096, gqa) == 1442
    assert p.max_requests(free, 1504, gqa) == 3929
    assert p.max_requests(free, 1504, gqa) / p.max_requests(free, 4096, gqa) == pytest.approx(2.72, abs=1e-2)
    assert p.max_requests(free, 1504, mha) == 491 and p.max_requests(free, 4096, mha) == 180
    assert p.paged_tokens(1500) * gqa == 492_830_720 and 4096 * gqa == 1_342_177_280    # bytes per request


def test_practice_ch14_p5_decode_floor():
    kv = 3929 * 1500 * 327_680                                       # HBM traffic covers the 1500 valid tokens. The 4 empty slots are not read.
    assert kv == 1_931_182_080_000
    ms = p.decode_floor_ms_multi(140e9, kv, 8)                       # 6.4 TB/s assumed HBM per GPU
    assert ms == pytest.approx(40.453, abs=1e-3)
    assert 3929 / (ms / 1e3) == pytest.approx(97126, abs=1)
    compute_ms = p.decode_compute_ms(3929, 70e9, 8)                 # compute lower bound at 2250 TFLOP/s per GPU (efficiency 1)
    assert compute_ms == pytest.approx(30.56, abs=1e-2)
    assert p.decode_compute_ms(3929, 70e9, 8, eff=0.4) == pytest.approx(76.4, abs=1e-1)
    assert compute_ms / ms == pytest.approx(0.756, abs=0.001)         # compute is about 76 % of the HBM time


# ============================================================== Problem 6: mismatched order of collective calls
def test_practice_ch14_p6_mismatch_found():
    ok = p.ddp_call_sequence(5, 4, 25_000_000)
    bad = p.ddp_call_sequence(5, 4, 25_000_000, skip_backward_at=(2,))
    assert len(ok) == 20 and len(bad) == 16
    i, row = p.first_collective_mismatch({0: ok, 1: ok, 2: ok, 3: bad})
    assert i == 16 and row[3] == "MISSING" and row[0] == ("allreduce", 25_000_000)
    assert p.first_collective_mismatch({0: ok, 1: ok}) is None


def test_practice_ch14_p6_size_mismatch():
    a = [("allreduce", 100), ("allgather", 50)]
    b = [("allreduce", 100), ("allreduce", 50)]
    i, row = p.first_collective_mismatch({0: a, 1: b})
    assert i == 1 and row == {0: ("allgather", 50), 1: ("allreduce", 50)}


# ============================================================== Problem 7: parallel configuration comparison
def test_practice_ch14_p7_8_1_8():
    r = p.step_time_model(70e9, 80, 8192, 4096, 256, 8, 1, 64)
    assert (r["dp"], r["m"]) == (8, 32)
    assert r["t_comp"] == pytest.approx(7.646, abs=1e-3)              # 6 x 70e9 x 1,048,576 / (64 x 2250e12 x 0.4)
    assert r["tp_s"] == pytest.approx(1.670, abs=1e-3)                # 1.2026e12 B / 720 GB/s
    assert r["dp_s"] == pytest.approx(0.766, abs=1e-3)
    assert r["ag_s"] == pytest.approx(0.3828, abs=1e-4)              # all-gather half: after the optimizer, exposed.
    assert r["rs_exposed_s"] == pytest.approx(0.0191, abs=1e-4)      # reduce-scatter half: only the last bucket is exposed.
    assert r["step_s"] == pytest.approx(9.718, abs=1e-3)
    assert r["mem_gb"] == pytest.approx(68.125)


def test_practice_ch14_p7_4_4_4_is_best():
    table = {}
    for cfg in [(8, 1, 8), (4, 2, 8), (8, 2, 4), (2, 4, 8), (1, 8, 8), (8, 4, 2), (4, 4, 4)]:
        table[cfg] = p.step_time_model(70e9, 80, 8192, 4096, 256, *cfg[:2], 64)
    best = min(table, key=lambda c: table[c]["step_s"])
    assert best == (4, 4, 4)
    r = table[best]
    assert r["t_pipe"] == pytest.approx(8.004, abs=1e-3) and r["tp_s"] == pytest.approx(0.716, abs=1e-3)
    assert r["step_s"] == pytest.approx(8.892, abs=1e-3)
    assert r["eff_mfu"] == pytest.approx(0.3439, abs=1e-3)
    assert table[(8, 1, 8)]["step_s"] / r["step_s"] == pytest.approx(1.0929, abs=1e-3)   # (8,1,8) is 9.3 % longer
    assert table[(4, 2, 8)]["step_s"] == pytest.approx(9.003, abs=1e-3)
    steps = {c: round(v["step_s"], 2) for c, v in table.items()}
    assert steps == {(8, 1, 8): 9.72, (4, 2, 8): 9.00, (2, 4, 8): 9.00, (1, 8, 8): 9.72,
                     (8, 2, 4): 9.61, (4, 4, 4): 8.89, (8, 4, 2): 9.55}


# ============================================================== Examples from the extra sections of the chapter text
def test_practice_ch14_text_tp_split_example():
    d = p.tp_mlp_split_demo()
    assert d["full"] == [[9, -2]] and d["gpu0"] == [[5, 1]] and d["gpu1"] == [[4, -3]] and d["sum"] == [[9, -2]]


def test_practice_ch14_text_pipeline_grid_and_ring_owner():
    g = p.pp_forward_grid(4, 4)
    assert g[0] == [1, 2, 3, 4, None, None, None] and g[3] == [None, None, None, 1, 2, 3, 4]
    idle = sum(c is None for row in g for c in row)
    assert idle == 12 and idle / 28 == pytest.approx(3 / 7)
    assert [p.ring_owner(c, 4) for c in range(4)] == [3, 0, 1, 2]
    assert p.static_vs_continuous_util([1, 4, 2], 3) == pytest.approx(7 / 12)


def test_practice_ch14_p3_alpha_sensitivity():
    # Practice 3(c): the boundary bucket size with alpha = 10 µs, and Practice 3(e): with alpha = 100 µs.
    assert p.boundary_bucket_bytes(2e9, 16, 40e9, 10e-6, 0.4) == pytest.approx(1.96e6, rel=1e-3)
    assert p.boundary_bucket_bytes(2e9, 16, 40e9, 100e-6, 0.4) == pytest.approx(19.6e6, rel=1e-3)
    assert p.bucket_overlap(2e9, 5e6, 16, 40e9, 100e-6, 0.4)["exposed_ms"] == pytest.approx(894.75, abs=1e-2)
    assert p.bucket_overlap(2e9, 25e6, 16, 40e9, 100e-6, 0.4)["exposed_ms"] == pytest.approx(4.17, abs=1e-2)
    # Practice 3(b): the 25 x 10^6 B exposure is 0.37 % of the 400 ms backward time.
    assert p.bucket_overlap(2e9, 25e6, 16, 40e9, 10e-6, 0.4)["exposed_ms"] / 400 * 100 == pytest.approx(0.37, abs=0.01)


def test_practice_ch14_p7_tp_cost_depends_only_on_tp():
    tp_s = {}
    for cfg in [(8, 1, 8), (8, 2, 4), (8, 4, 2), (4, 2, 8), (4, 4, 4)]:
        tp_s[cfg] = p.step_time_model(70e9, 80, 8192, 4096, 256, *cfg[:2], 64)["tp_s"]
    assert tp_s[(8, 1, 8)] == pytest.approx(tp_s[(8, 2, 4)]) == pytest.approx(tp_s[(8, 4, 2)]) == pytest.approx(1.670, abs=1e-3)
    assert tp_s[(4, 2, 8)] == pytest.approx(tp_s[(4, 4, 4)]) == pytest.approx(0.716, abs=1e-3)


def test_practice_ch14_p7_table_matches_chapter():
    # Practice 7(c) table, entered as literals: (t_pipe, TP comm, DP exposed, step, effective MFU, memory x 10^9 B).
    chapter = {
        (8, 1, 8): (7.646, 1.670, 0.402, 9.718, 0.315, 68.1),
        (4, 2, 8): (7.885, 0.716, 0.402, 9.003, 0.340, 68.1),
        (2, 4, 8): (8.363, 0.239, 0.402, 9.003, 0.340, 68.1),
        (1, 8, 8): (9.318, 0.0, 0.402, 9.720, 0.315, 68.1),
        (8, 2, 4): (7.765, 1.670, 0.172, 9.608, 0.318, 50.6),
        (4, 4, 4): (8.004, 0.716, 0.172, 8.892, 0.344, 50.6),
        (8, 4, 2): (7.825, 1.670, 0.057, 9.553, 0.320, 41.9),
    }
    for cfg, (tpipe, tp_comm, dp_exp, step, mfu, mem) in chapter.items():
        r = p.step_time_model(70e9, 80, 8192, 4096, 256, cfg[0], cfg[1], 64)
        assert r["t_pipe"] == pytest.approx(tpipe, abs=1e-3), cfg
        assert r["tp_s"] == pytest.approx(tp_comm, abs=1e-3), cfg
        assert r["dp_exposed_s"] == pytest.approx(dp_exp, abs=1e-3), cfg
        assert r["step_s"] == pytest.approx(step, abs=1e-3), cfg
        assert r["eff_mfu"] == pytest.approx(mfu, abs=1e-3), cfg
        assert r["mem_gb"] == pytest.approx(mem, abs=0.05), cfg           # decimal GB per GPU
    best = min(chapter, key=lambda c: chapter[c][3])
    assert best == (4, 4, 4)


def test_practice_ch14_chapter_key_numbers():
    # Headline numbers of the chapter practice section, entered as literals, checked against the module.
    assert p.algbw_busbw(2e9, 0.0104, 8)[1] / GB == pytest.approx(336.5, abs=0.05)        # P1(a) run A busbw
    assert p.algbw_busbw(2e9, 0.130, 16)[1] / GB == pytest.approx(28.85, abs=0.005)       # P1(a) run B busbw
    assert p.allreduce_floor_ms(2e9, 8, 720e9) == pytest.approx(4.86, abs=0.005)          # P1(c) run A bound
    assert p.zero_table(60e9, 8, 18)[1] == pytest.approx(348)                             # P2(b) ZeRO-1 total, 10^9 B
    assert p.min_zero_stage(60e9, 8, 18, 288.4) == 2                                      # P2(c) ZeRO-2
    assert p.bucket_overlap(2e9, 1e6, 16, 40e9, 10e-6, 0.4)["exposed_ms"] == pytest.approx(293.95, abs=0.01)   # P3(b)
    assert p.bucket_overlap(2e9, 2e9, 16, 40e9, 10e-6, 0.4)["exposed_ms"] == pytest.approx(94.05, abs=0.01)    # P3(b)
    assert p.alltoall_time_ms(p.ep_alltoall_split(8192, 4096, 2, 8)) == pytest.approx(0.163, abs=1e-3)       # P4(b)
    assert p.alltoall_time_ms(p.ep_alltoall_split(8192, 4096, 2, 16)) == pytest.approx(1.678, abs=1e-3)      # P4(b)
    assert p.max_requests(1936.48e9, 4096, p.kv_bytes_per_token(80, 8, 128)) == 1442                        # P5(c)
    assert p.max_requests(1936.48e9, 1504, p.kv_bytes_per_token(80, 8, 128)) == 3929                        # P5(c)
    assert p.decode_floor_ms_multi(140e9, 3929 * 1500 * 327_680, 8) == pytest.approx(40.5, abs=0.05)        # P5(d)
    ok = p.ddp_call_sequence(5, 4, 25_000_000)
    bad = p.ddp_call_sequence(5, 4, 25_000_000, skip_backward_at=(2,))
    assert p.first_collective_mismatch({0: ok, 1: ok, 2: ok, 3: bad})[0] + 1 == 17        # P6(b): SeqNum 17
