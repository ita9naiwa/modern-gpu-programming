"""Tests for the solution modules ex01 to ex06.  Run: `python -m pytest -q exercises/test_part1.py` (from the book root or from inside exercises/).

The expected values are hand-calculated values from the problem files, written as literals. They were derived separately, not copied from the solution module output.
"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex01_roofline_occupancy as e1  # noqa: E402
import ex02_coalescing_reduction as e2  # noqa: E402
import ex03_ptx_proxy as e3  # noqa: E402
import ex04_gemm_tiling as e4  # noqa: E402
import ex05_cute_layout as e5  # noqa: E402
import ex06_swizzle_banks as e6  # noqa: E402


# ============================================================== ex01
def test_ex01_arithmetic_intensity():
    assert e1.arithmetic_intensity(1, 12) == pytest.approx(1 / 12)
    assert e1.arithmetic_intensity(2, 12) == pytest.approx(1 / 6)


def test_ex01_ridge_and_classify():
    assert e1.ridge_point(75, 8) == pytest.approx(9.375)
    assert e1.ridge_point(2250, 8) == pytest.approx(281.25)
    assert e1.classify(8, 75, 8) == "memory-bound"
    assert e1.classify(8, 2250, 8) == "memory-bound"
    assert e1.classify(32, 75, 8) == "compute-bound"
    assert e1.classify(32, 2250, 8) == "memory-bound"


def test_ex01_attainable():
    t = e1.attainable_tflops(1 / 12, 75, 8)
    assert t == pytest.approx(0.6667, rel=1e-3)
    assert 100 * t / 75 == pytest.approx(0.889, rel=1e-3)
    assert e1.attainable_tflops(1000, 75, 8) == 75


def test_ex01_gemm_and_gemv():
    assert e1.gemm_ai(4096, 4096, 4096, 2) == pytest.approx(4096 / 3)
    assert e1.gemm_ai(1, 8192, 8192, 2) == pytest.approx(0.99977, rel=1e-4)
    assert e1.memory_time_us(134250496, 8) == pytest.approx(16.78, abs=0.01)


def test_ex01_occupancy_hand_values():
    o = e1.occupancy(256, 128, 48 * 1024)
    assert (o["blocks"], o["warps"], o["occupancy"], o["limiter"]) == (2, 16, 0.25, "registers")
    o = e1.occupancy(128, 64, 0)
    assert (o["blocks"], o["warps"], o["occupancy"]) == (8, 32, 0.5)
    assert e1.occupancy(1024, 32, 0)["occupancy"] == 1.0
    assert e1.occupancy(64, 16, 100 * 1024)["limiter"] == "smem"        # 228 KiB // 100 KiB = 2 blocks


def test_ex01_bug_is_missing_register_limit():
    assert e1.buggy_occupancy(256, 128, 48 * 1024) == 0.5      # the symptom of problem 7
    assert e1.occupancy(256, 128, 48 * 1024)["occupancy"] == 0.25
    # The bug does not show up in a setting where registers are not the bottleneck.
    assert e1.buggy_occupancy(256, 16, 0) == e1.occupancy(256, 16, 0)["occupancy"]


def test_ex01_little_law():
    lat_ns = e1.cycles_to_ns(600, 2.032)                    # 600 cycles @ 2.032 GHz = 295.28 ns
    assert lat_ns == pytest.approx(295.28, abs=0.01)
    assert e1.bytes_in_flight(lat_ns, 8) == pytest.approx(2_362_205, abs=1)
    assert e1.bytes_in_flight(lat_ns, 8) / 148 == pytest.approx(15_960.8, abs=0.1)
    warps = e1.warps_to_saturate(lat_ns, 8, 148, 512)
    assert warps == 32
    assert 100 * warps / 64 == 50.0


def test_ex01_roofline_table():
    rows = e1.roofline_table([("vec_add", 1, 12), ("gemm4096_fp16", 2 * 4096 ** 3, 3 * 4096 ** 2 * 2)], 2250, 8)
    assert [r[0] for r in rows] == ["vec_add", "gemm4096_fp16"]
    assert rows[0][2] == "memory-bound" and rows[1][2] == "compute-bound"
    assert rows[0][3] == pytest.approx(8 / 12) and rows[1][3] == 2250


# ============================================================== ex02
def test_ex02_sector_counts():
    got = [(e2.sectors_touched(e2.warp_addresses(0, s)), e2.lines_touched(e2.warp_addresses(0, s))) for s in (1, 2, 32)]
    assert got == [(4, 1), (8, 2), (32, 32)]
    assert (e2.sectors_touched(e2.warp_addresses(16, 1)), e2.lines_touched(e2.warp_addresses(16, 1))) == (5, 2)


def test_ex02_efficiency():
    eff = [e2.efficiency(e2.warp_addresses(0, s)) for s in (1, 2, 32)]
    assert eff == pytest.approx([1.0, 0.5, 0.125])


def test_ex02_aos():
    a = e2.aos_field_addresses()
    assert e2.sectors_touched(a) == 12
    assert e2.efficiency(a) == pytest.approx(128 / 384)


def test_ex02_transpose():
    assert e2.transpose_sector_counts(1024) == (32, 4)


def test_ex02_shfl_down_trace():
    tr = e2.shfl_down_trace([1] * 32)
    assert len(tr) == 6
    assert [s[0] for s in tr] == [1, 2, 4, 8, 16, 32]
    vals = list(range(1, 33))
    assert e2.warp_reduce_sum(vals) == 528
    assert e2.shfl_xor_reduce(vals) == [528] * 32


def test_ex02_block_reduce_and_bug():
    assert e2.block_reduce(list(range(256))) == 32640
    assert e2.block_reduce([1.0] * 32) == 32
    vals = list(range(1, 33))
    assert e2.buggy_warp_result(vals) != 528
    assert e2.buggy_warp_result(vals) == 32 * 2 ** 5   # Lane 31 is out of range at every step, so it only doubles its own value. The result is not the sum.


def test_ex02_scan():
    assert e2.warp_inclusive_scan([1] * 32) == list(range(1, 33))
    v = [3, 1, 4, 1, 5, 9, 2, 6] * 4
    assert e2.warp_inclusive_scan(v) == list(itertools.accumulate(v))
    assert e2.warp_exclusive_scan([1] * 32) == list(range(32))
    assert e2.hillis_steele_adds(32) == 31 + 30 + 28 + 24 + 16 == 129


def test_ex02_reduction_time():
    assert e2.reduction_time_ms(2 ** 30, 8) == pytest.approx(0.5369, rel=1e-3)


# ============================================================== ex03
def test_ex03_state_space():
    ins = ["ld.global.nc.v4.f32 {a,b,c,d}, [%rd1]", "st.shared.u32 [%r2], %r3", "ld.param.u64 %rd4, [p0]",
           "ld.f32 %f1, [%rd5]", "ld.local.f32 %f2, [%rd6]", "ld.const.f32 %f3, [c0]",
           "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd2], 4096, [%r3]",
           "mov.u32 %r1, %tid.x"]
    assert [e3.state_space(i) for i in ins] == ["global", "shared", "param", "generic", "local", "const", "shared", "register"]


def test_ex03_bytes_and_sass():
    assert e3.bytes_per_thread("ld.global.nc.v4.f32") == 16
    assert 32 * e3.bytes_per_thread("ld.global.nc.v4.f32") == 512
    assert e3.bytes_per_thread("st.shared.b16") == 2
    assert e3.bytes_per_thread("ld.global.u64") == 8
    assert e3.sass_mem_op("LDG.E.128") == ("global", "load", 16)
    assert e3.sass_mem_op("LDS.U8") == ("shared", "load", 1)
    assert e3.sass_mem_op("LDGSTS.E.BYPASS.128") == ("global->shared", "async copy", 16)


@pytest.mark.parametrize("seq,racy", [
    ([e3.A_ST, e3.MBAR_TX, e3.G_LD], False),
    ([e3.G_ST, e3.SYNC, e3.A_LD], True),
    ([e3.G_ST, e3.FENCE_PA, e3.SYNC, e3.A_LD], False),
    ([e3.A_LD, e3.SYNC, e3.G_ST], True),
    ([e3.A_LD, e3.WAIT_READ, e3.SYNC, e3.G_ST], False),
    ([e3.G_ST, e3.G_LD], True),
    ([e3.G_ST, e3.SYNC, e3.FENCE_PA, e3.A_LD], True),   # The fence comes after SYNC, so there is no way to tell the issuing thread.
    ([e3.G_ST, e3.SYNC, e3.G_LD], False),
    ([e3.G_LD, e3.A_LD], False),   # A read after a read is not a conflict.
])
def test_ex03_find_races(seq, racy):
    assert bool(e3.find_races(seq)) is racy


def test_ex03_missing_fence_is_reported():
    assert e3.find_races([e3.G_ST, e3.SYNC, e3.A_LD]) == [(0, 2, [e3.FENCE_PA])]


def test_ex03_insert_missing_syncs():
    for consumer in (e3.G_LD, e3.G_ST, e3.A_LD):
        seq = [e3.A_ST, consumer]
        fixed = e3.insert_missing_syncs(seq)
        assert fixed == [e3.A_ST, e3.MBAR_TX, consumer]
        assert not e3.find_races(fixed)
        assert seq == [e3.A_ST, consumer]
    assert e3.insert_missing_syncs([e3.G_ST, e3.A_LD]) == [e3.G_ST, e3.FENCE_PA, e3.SYNC, e3.A_LD]
    # The fence must come before SYNC. A sequence with only SYNC gets the fence inserted before SYNC.
    assert e3.insert_missing_syncs([e3.G_ST, e3.SYNC, e3.A_LD]) == [e3.G_ST, e3.FENCE_PA, e3.SYNC, e3.A_LD]
    # If the fence comes after SYNC, the sequence is still racy. Fix it by adding one more SYNC after the fence.
    swapped = [e3.G_ST, e3.SYNC, e3.FENCE_PA, e3.A_LD]
    assert e3.find_races(swapped) == [(0, 3, [e3.SYNC])]
    assert e3.insert_missing_syncs(swapped) == [e3.G_ST, e3.SYNC, e3.FENCE_PA, e3.SYNC, e3.A_LD]
    assert e3.find_races(e3.insert_missing_syncs(swapped)) == []
    # WAIT_READ must also come before SYNC.
    assert e3.find_races([e3.A_LD, e3.SYNC, e3.WAIT_READ, e3.G_ST]) == [(0, 3, [e3.SYNC])]
    assert e3.insert_missing_syncs([e3.A_LD, e3.SYNC, e3.G_ST]) == [e3.A_LD, e3.WAIT_READ, e3.SYNC, e3.G_ST]
    fixed = e3.insert_missing_syncs(e3.BUGGY_EPILOGUE)
    assert e3.find_races(fixed) == []
    assert e3.find_races(e3.BUGGY_EPILOGUE) != []
    # A sequence that is already safe does not change.
    safe = [e3.A_ST, e3.MBAR_TX, e3.G_LD]
    assert e3.insert_missing_syncs(safe) == safe


def test_ex03_buggy_epilogue_pairs():
    assert e3.find_races(e3.BUGGY_EPILOGUE) == [(3, 5, ["FENCE_PA"]), (5, 6, ["SYNC", "WAIT_READ"]), (6, 8, ["FENCE_PA"])]


def test_ex03_expect_tx_and_parity():
    assert e3.expect_tx_bytes((128, 64), 2, num_tiles=2) == 32768
    assert e3.expect_tx_bytes((64, 64), 4) == 16384
    assert [e3.mbarrier_parity(n) for n in range(4)] == [0, 1, 0, 1]
    assert e3.REQUIRED[(e3.A_ST, e3.G_LD)] == {e3.MBAR_TX}


# ============================================================== ex04
def test_ex04_smem():
    assert e4.smem_bytes(128, 128, 32, 4) == 32768
    assert e4.smem_bytes(128, 256, 64, 2, stages=4) == 196608
    assert e4.smem_bytes(128, 256, 64, 2, stages=5) == 245760 > 227 * 1024   # over the 232,448 B opt-in limit
    assert e4.max_stages(128, 256, 64, 2) == 4


def test_ex04_tile_ai():
    assert [e4.tile_ai(n, n, 4) for n in (1, 32, 64, 128)] == [0.25, 8.0, 16.0, 32.0]
    assert e4.tile_ai(256, 256, 2) == 128.0
    ai = e4.ladder_ai()
    assert ai["naive"] == ai["coalesced"] == 0.25 and ai["tensor_core"] == 128.0
    assert ai["blocktile_1d"] > 9.375 > ai["smem_tiled"]         # 64 x 64 (16) is the first tile above the FP32 ridge (75 / 8 = 9.375)


def test_ex04_registers():
    assert e4.blocktile_config(128, 128, 8, 8) == dict(threads=256, acc_regs=64, min_regs=80)
    assert e4.blocktile_config(128, 128, 4, 4) == dict(threads=1024, acc_regs=16, min_regs=24)


def test_ex04_traffic():
    t = e4.gmem_traffic_bytes(4096, 4096, 4096, 128, 128, 4)
    n = e4.naive_traffic_bytes(4096, 4096, 4096, 4)
    assert t == 4_294_967_296 and n == 549_755_813_888 and n // t == 128


def test_ex04_waves():
    w = e4.num_waves(4096, 4096, 128, 128, 148)
    assert (w["tiles"], w["waves"]) == (1024, 7) and w["efficiency"] == pytest.approx(1024 / 1036)
    w2 = e4.num_waves(4096, 4096, 128, 256, 148)
    assert (w2["tiles"], w2["waves"]) == (512, 4) and w2["efficiency"] == pytest.approx(512 / 592)
    assert e4.num_waves(4096, 4096, 128, 128, 128)["efficiency"] == 1.0


@pytest.mark.parametrize("M,N,K", [(64, 64, 64), (70, 45, 70), (33, 129, 31)])
def test_ex04_tiled_gemm(M, N, K):
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    assert np.allclose(e4.tiled_gemm(A, B, 32, 32, 32), A @ B, atol=1e-4)


def test_ex04_buggy_gemm_fails_on_tail():
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((70, 70)), rng.standard_normal((70, 45))
    assert not np.allclose(e4.buggy_tiled_gemm(A, B, 32, 32, 32), A @ B)
    A2, B2 = rng.standard_normal((64, 64)), rng.standard_normal((64, 64))
    assert np.allclose(e4.buggy_tiled_gemm(A2, B2, 32, 32, 32), A2 @ B2)   # It is correct by chance when the sizes are multiples of the tile.


def test_ex04_time_bound():
    r = e4.gemm_time_lower_bound_us(4096, 4096, 4096, 2, 2250, 8)
    assert r["compute_us"] == pytest.approx(61.08, rel=1e-3) and r["memory_us"] == pytest.approx(12.58, rel=1e-3)
    assert r["limiter"] == "compute"
    m = e4.gemm_time_lower_bound_us(4096, 4096, 4096, 2, 1770.6, 6.7207)     # measured roof of chapter 1 (part b)
    assert m["compute_us"] == pytest.approx(77.62, rel=1e-4) and m["memory_us"] == pytest.approx(14.98, rel=1e-3)
    assert m["limiter"] == "compute" and m["ridge_flop_per_b"] == pytest.approx(263.45, abs=0.01)
    assert r["ridge_flop_per_b"] == pytest.approx(281.25)


# ============================================================== ex05
def test_ex05_idx2crd():
    assert e5.idx2crd(11, (4, 3)) == (3, 2)
    assert e5.idx2crd(11, ((2, 2), 3)) == ((1, 1), 2)
    assert e5.idx2crd(5, (4, 3)) == (1, 1) and e5.buggy_idx2crd_rowmajor(5, (4, 3)) == (1, 2)


def test_ex05_layout_tables():
    assert e5.layout_table((4, 2), (2, 8)) == [0, 2, 4, 6, 8, 10, 12, 14]
    assert e5.layout_table((2, 3), (3, 1)) == [0, 3, 1, 4, 2, 5]
    assert e5.layout_table(((2, 2), 3), ((1, 6), 2)) == [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
    assert (e5.size((4, 2)), e5.cosize((4, 2), (2, 8))) == (8, 15)


def test_ex05_coalesce():
    cases = [(((2, (1, 6)), (1, (6, 2))), "12:1"), (((4, 2), (1, 4)), "8:1"), (((4, 2), (2, 8)), "8:2"),
             (((4, 2), (1, 8)), "(4,2):(1,8)")]
    for lay, want in cases:
        c = e5.coalesce(lay)
        assert e5.show(c) == want
        assert e5.same_function(lay, c)


def test_ex05_composition_matches_definition():
    A, B = ((6, 2), (8, 2)), ((4, 3), (3, 1))
    C = e5.composition(A, B)
    assert e5.show(C) == "((2,2),3):((24,2),8)"
    assert all(e5.layout_eval(*A, e5.layout_eval(*B, i)) == e5.layout_eval(*C, i) for i in range(12))
    A2 = ((4, 2), (1, 4))           # compact: A2(j) = j.  B = 4:2  ->  (A2∘B)(i) = A2(2i) = 0,2,4,6
    C2 = e5.composition(A2, (4, 2))
    assert e5.layout_table(*C2) == [e5.layout_eval(*A2, 2 * i) for i in range(4)]


def test_ex05_complement():
    cases = [(((4), (1)), 24, "6:4"), ((6, 4), 24, "4:1"), ((6, 4), 48, "(4,2):(1,24)"),
             (((2, 2), (1, 4)), 16, "(2,2):(2,8)")]
    for lay, m, want in cases:
        c = e5.complement(lay, m)
        assert e5.show(c) == want
        assert e5.is_bijection_onto(e5.make_layout(lay, c), m)


def test_ex05_divide_and_product():
    L, T = ((4, 2, 3), (2, 1, 8)), (4, 2)
    assert e5.show(e5.logical_divide(L, T)) == "((2,2),(2,3)):((4,1),(2,8))"
    assert e5.show(e5.logical_product((2, 1), (3, 1))) == "(2,3):(1,2)"
    assert e5.show(e5.logical_product(((2, 2), (1, 2)), (3, 1))) == "((2,2),3):((1,2),4)"
    # Splitting does not lose elements. It lists the same offset set in a different order.
    d = e5.logical_divide(L, T)
    assert sorted(e5.layout_table(*d)) == sorted(e5.layout_table(*L))


def test_ex05_random_composition_property():
    # The lhs is coalesced first (as in CuTe). A = (4,6):(1,4) becomes 24:1, so (A∘B)(i) = d·i holds without a rejection.
    A = ((4, 6), (1, 4))
    for d in (1, 2, 4):
        for s in (1, 2, 3, 4):
            C = e5.composition(A, (s, d))
            assert [e5.layout_eval(*C, i) for i in range(s)] == [d * i for i in range(s)]
    assert [e5.layout_eval(*e5.composition(A, (3, 2)), i) for i in range(3)] == [0, 2, 4]
    # For the lhs (4,6):(6,1), which is not coalesced, the first mode (4) is involved. If it does not divide evenly, the composition is rejected.
    A2 = ((4, 6), (6, 1))
    with pytest.raises(ValueError):
        e5.composition(A2, (3, 3))


# ============================================================== ex06
def test_ex06_bank_of():
    assert [e6.bank_of(a) for a in (0, 4, 128, 132)] == [0, 1, 0, 1]


def test_ex06_conflict_degrees():
    assert e6.conflict_degree(e6.column_read_addrs(32, 32, 4, 0)) == 32
    assert e6.conflict_degree([4 * c for c in range(32)]) == 1                    # row read
    assert e6.conflict_degree([0] * 32) == 1                                       # broadcast
    assert e6.conflict_degree(e6.column_read_addrs(32, 32, 4, 0, pad=1)) == 1


def test_ex06_padding():
    assert e6.padded_row_stride(32, 32) == 33
    assert 100 * 1 / 32 == 3.125
    assert (33 * 4) % 16 != 0           # the 16 B alignment that float4 and ldmatrix need is broken


def test_ex06_swizzle_hand_values():
    assert [e6.swizzle_offset(3, 3, 3, o) for o in (64, 192, 448)] == [72, 216, 504]
    assert e6.swizzle_offset(3, 3, 3, 0) == 0 and e6.swizzle_offset(3, 3, 3, 63) == 63     # row 0 stays the same
    assert all(e6.swizzle_offset(5, 0, 5, 32 * r + c) == 32 * r + (c ^ r) for r in range(32) for c in range(32))
    assert e6.swizzle_offset(3, 3, 3, 1 << 6 | 1 << 3) == (1 << 6)         # chunk 1 ^ row 1 = chunk 0


def test_ex06_swizzle_removes_conflicts():
    assert max(e6.swizzle_conflict_degree(5, 0, 5, 32, 32, 4, c, 4) for c in range(32)) == 1
    assert e6.conflict_degree(e6.column_read_addrs(32, 32, 4, 5)) == 32
    assert [e6.ldmatrix_phase_degree(0, 3, 3, 64, c) for c in range(8)] == [8] * 8
    assert [e6.ldmatrix_phase_degree(3, 3, 3, 64, c) for c in range(8)] == [1] * 8


def test_ex06_swizzle_properties():
    assert e6.swizzle_is_bijection(3, 3, 3, 512) and e6.is_involution(3, 3, 3, 512)
    assert e6.swizzle_is_bijection(5, 0, 5, 1024)
    assert e6.swizzle_is_bijection(2, 4, 3, 1 << 9)
    with pytest.raises(AssertionError):
        e6.swizzle_offset(3, 3, 2, 5)      # |S| >= B is violated (static_assert in swizzle.hpp)


def test_ex06_wrong_tile_width_bug():
    assert [e6.ldmatrix_phase_degree(3, 3, 3, 128, c) for c in range(8)] == [2] * 8
    assert [e6.ldmatrix_phase_degree(3, 3, 4, 128, c) for c in range(8)] == [1] * 8
