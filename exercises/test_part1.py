"""Basic exercises ex01 to ex06.

Run `python -m pytest -q exercises/test_part1.py` from the book root.
The expected values come from independent hand calculations.
"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import ex01_roofline_occupancy as e1  # noqa: E402
import ex02_cute_layout as e2  # noqa: E402
import ex03_coalescing_reduction as e3  # noqa: E402
import ex04_ptx_proxy as e4  # noqa: E402
import ex05_ncu_triage as e5  # noqa: E402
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
def test_ex02_idx2crd():
    assert e2.idx2crd(11, (4, 3)) == (3, 2)
    assert e2.idx2crd(11, ((2, 2), 3)) == ((1, 1), 2)
    assert e2.idx2crd(5, (4, 3)) == (1, 1) and e2.buggy_idx2crd_rowmajor(5, (4, 3)) == (1, 2)


def test_ex02_layout_tables():
    assert e2.layout_table((4, 2), (2, 8)) == [0, 2, 4, 6, 8, 10, 12, 14]
    assert e2.layout_table((2, 3), (3, 1)) == [0, 3, 1, 4, 2, 5]
    assert e2.layout_table(((2, 2), 3), ((1, 6), 2)) == [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
    assert (e2.size((4, 2)), e2.cosize((4, 2), (2, 8))) == (8, 15)


def test_ex02_coalesce():
    cases = [(((2, (1, 6)), (1, (6, 2))), "12:1"), (((4, 2), (1, 4)), "8:1"), (((4, 2), (2, 8)), "8:2"),
             (((4, 2), (1, 8)), "(4,2):(1,8)")]
    for lay, want in cases:
        c = e2.coalesce(lay)
        assert e2.show(c) == want
        assert e2.same_function(lay, c)


def test_ex02_composition_matches_definition():
    A, B = ((6, 2), (8, 2)), ((4, 3), (3, 1))
    C = e2.composition(A, B)
    assert e2.show(C) == "((2,2),3):((24,2),8)"
    assert all(e2.layout_eval(*A, e2.layout_eval(*B, i)) == e2.layout_eval(*C, i) for i in range(12))
    A2 = ((4, 2), (1, 4))           # compact: A2(j) = j.  B = 4:2  ->  (A2∘B)(i) = A2(2i) = 0,2,4,6
    C2 = e2.composition(A2, (4, 2))
    assert e2.layout_table(*C2) == [e2.layout_eval(*A2, 2 * i) for i in range(4)]


def test_ex02_complement():
    cases = [(((4), (1)), 24, "6:4"), ((6, 4), 24, "4:1"), ((6, 4), 48, "(4,2):(1,24)"),
             (((2, 2), (1, 4)), 16, "(2,2):(2,8)")]
    for lay, m, want in cases:
        c = e2.complement(lay, m)
        assert e2.show(c) == want
        assert e2.is_bijection_onto(e2.make_layout(lay, c), m)


def test_ex02_divide_and_product():
    L, T = ((4, 2, 3), (2, 1, 8)), (4, 2)
    assert e2.show(e2.logical_divide(L, T)) == "((2,2),(2,3)):((4,1),(2,8))"
    assert e2.show(e2.logical_product((2, 1), (3, 1))) == "(2,3):(1,2)"
    assert e2.show(e2.logical_product(((2, 2), (1, 2)), (3, 1))) == "((2,2),3):((1,2),4)"
    # Splitting does not lose elements. It lists the same offset set in a different order.
    d = e2.logical_divide(L, T)
    assert sorted(e2.layout_table(*d)) == sorted(e2.layout_table(*L))


def test_ex02_random_composition_property():
    # The lhs is coalesced first (as in CuTe). A = (4,6):(1,4) becomes 24:1, so (A∘B)(i) = d·i holds without a rejection.
    A = ((4, 6), (1, 4))
    for d in (1, 2, 4):
        for s in (1, 2, 3, 4):
            C = e2.composition(A, (s, d))
            assert [e2.layout_eval(*C, i) for i in range(s)] == [d * i for i in range(s)]
    assert [e2.layout_eval(*e2.composition(A, (3, 2)), i) for i in range(3)] == [0, 2, 4]
    # For the lhs (4,6):(6,1), which is not coalesced, the first mode (4) is involved. If it does not divide evenly, the composition is rejected.
    A2 = ((4, 6), (6, 1))
    with pytest.raises(ValueError):
        e2.composition(A2, (3, 3))


# ============================================================== ex03
def test_ex03_sector_counts():
    got = [(e3.sectors_touched(e3.warp_addresses(0, s)), e3.lines_touched(e3.warp_addresses(0, s))) for s in (1, 2, 32)]
    assert got == [(4, 1), (8, 2), (32, 32)]
    assert (e3.sectors_touched(e3.warp_addresses(16, 1)), e3.lines_touched(e3.warp_addresses(16, 1))) == (5, 2)


def test_ex03_efficiency():
    eff = [e3.efficiency(e3.warp_addresses(0, s)) for s in (1, 2, 32)]
    assert eff == pytest.approx([1.0, 0.5, 0.125])


def test_ex03_aos():
    a = e3.aos_field_addresses()
    assert e3.sectors_touched(a) == 12
    assert e3.efficiency(a) == pytest.approx(128 / 384)


def test_ex03_transpose():
    assert e3.transpose_sector_counts(1024) == (32, 4)


def test_ex03_shfl_down_trace():
    tr = e3.shfl_down_trace([1] * 32)
    assert len(tr) == 6
    assert [s[0] for s in tr] == [1, 2, 4, 8, 16, 32]
    vals = list(range(1, 33))
    assert e3.warp_reduce_sum(vals) == 528
    assert e3.shfl_xor_reduce(vals) == [528] * 32


def test_ex03_block_reduce_and_bug():
    assert e3.block_reduce(list(range(256))) == 32640
    assert e3.block_reduce([1.0] * 32) == 32
    vals = list(range(1, 33))
    assert e3.buggy_warp_result(vals) != 528
    assert e3.buggy_warp_result(vals) == 32 * 2 ** 5   # Lane 31 is out of range at every step, so it only doubles its own value. The result is not the sum.


def test_ex03_scan():
    assert e3.warp_inclusive_scan([1] * 32) == list(range(1, 33))
    v = [3, 1, 4, 1, 5, 9, 2, 6] * 4
    assert e3.warp_inclusive_scan(v) == list(itertools.accumulate(v))
    assert e3.warp_exclusive_scan([1] * 32) == list(range(32))
    assert e3.hillis_steele_adds(32) == 31 + 30 + 28 + 24 + 16 == 129


def test_ex03_reduction_time():
    assert e3.reduction_time_ms(2 ** 30, 8) == pytest.approx(0.5369, rel=1e-3)


# ============================================================== ex04
def test_ex04_state_space():
    ins = ["ld.global.nc.v4.f32 {a,b,c,d}, [%rd1]", "st.shared.u32 [%r2], %r3", "ld.param.u64 %rd4, [p0]",
           "ld.f32 %f1, [%rd5]", "ld.local.f32 %f2, [%rd6]", "ld.const.f32 %f3, [c0]",
           "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd2], 4096, [%r3]",
           "mov.u32 %r1, %tid.x"]
    assert [e4.state_space(i) for i in ins] == ["global", "shared", "param", "generic", "local", "const", "shared", "register"]


def test_ex04_bytes_and_sass():
    assert e4.bytes_per_thread("ld.global.nc.v4.f32") == 16
    assert 32 * e4.bytes_per_thread("ld.global.nc.v4.f32") == 512
    assert e4.bytes_per_thread("st.shared.b16") == 2
    assert e4.bytes_per_thread("ld.global.u64") == 8
    assert e4.sass_mem_op("LDG.E.128") == ("global", "load", 16)
    assert e4.sass_mem_op("LDS.U8") == ("shared", "load", 1)
    assert e4.sass_mem_op("LDGSTS.E.BYPASS.128") == ("global->shared", "async copy", 16)


@pytest.mark.parametrize("seq,racy", [
    ([e4.A_ST, e4.MBAR_TX, e4.G_LD], False),
    ([e4.G_ST, e4.SYNC, e4.A_LD], True),
    ([e4.G_ST, e4.FENCE_PA, e4.SYNC, e4.A_LD], False),
    ([e4.A_LD, e4.SYNC, e4.G_ST], True),
    ([e4.A_LD, e4.WAIT_READ, e4.SYNC, e4.G_ST], False),
    ([e4.G_ST, e4.G_LD], True),
    ([e4.G_ST, e4.SYNC, e4.FENCE_PA, e4.A_LD], True),   # The fence comes after SYNC, so there is no way to tell the issuing thread.
    ([e4.G_ST, e4.SYNC, e4.G_LD], False),
    ([e4.G_LD, e4.A_LD], False),   # A read after a read is not a conflict.
])
def test_ex04_find_races(seq, racy):
    assert bool(e4.find_races(seq)) is racy


def test_ex04_missing_fence_is_reported():
    assert e4.find_races([e4.G_ST, e4.SYNC, e4.A_LD]) == [(0, 2, [e4.FENCE_PA])]


def test_ex04_insert_missing_syncs():
    for consumer in (e4.G_LD, e4.G_ST, e4.A_LD):
        seq = [e4.A_ST, consumer]
        fixed = e4.insert_missing_syncs(seq)
        assert fixed == [e4.A_ST, e4.MBAR_TX, consumer]
        assert not e4.find_races(fixed)
        assert seq == [e4.A_ST, consumer]
    assert e4.insert_missing_syncs([e4.G_ST, e4.A_LD]) == [e4.G_ST, e4.FENCE_PA, e4.SYNC, e4.A_LD]
    # The fence must come before SYNC. A sequence with only SYNC gets the fence inserted before SYNC.
    assert e4.insert_missing_syncs([e4.G_ST, e4.SYNC, e4.A_LD]) == [e4.G_ST, e4.FENCE_PA, e4.SYNC, e4.A_LD]
    # If the fence comes after SYNC, the sequence is still racy. Fix it by adding one more SYNC after the fence.
    swapped = [e4.G_ST, e4.SYNC, e4.FENCE_PA, e4.A_LD]
    assert e4.find_races(swapped) == [(0, 3, [e4.SYNC])]
    assert e4.insert_missing_syncs(swapped) == [e4.G_ST, e4.SYNC, e4.FENCE_PA, e4.SYNC, e4.A_LD]
    assert e4.find_races(e4.insert_missing_syncs(swapped)) == []
    # WAIT_READ must also come before SYNC.
    assert e4.find_races([e4.A_LD, e4.SYNC, e4.WAIT_READ, e4.G_ST]) == [(0, 3, [e4.SYNC])]
    assert e4.insert_missing_syncs([e4.A_LD, e4.SYNC, e4.G_ST]) == [e4.A_LD, e4.WAIT_READ, e4.SYNC, e4.G_ST]
    fixed = e4.insert_missing_syncs(e4.BUGGY_EPILOGUE)
    assert e4.find_races(fixed) == []
    assert e4.find_races(e4.BUGGY_EPILOGUE) != []
    # A sequence that is already safe does not change.
    safe = [e4.A_ST, e4.MBAR_TX, e4.G_LD]
    assert e4.insert_missing_syncs(safe) == safe


def test_ex04_buggy_epilogue_pairs():
    assert e4.find_races(e4.BUGGY_EPILOGUE) == [(3, 5, ["FENCE_PA"]), (5, 6, ["SYNC", "WAIT_READ"]), (6, 8, ["FENCE_PA"])]


def test_ex04_expect_tx_and_parity():
    assert e4.expect_tx_bytes((128, 64), 2, num_tiles=2) == 32768
    assert e4.expect_tx_bytes((64, 64), 4) == 16384
    assert [e4.mbarrier_parity(n) for n in range(4)] == [0, 1, 0, 1]
    assert e4.REQUIRED[(e4.A_ST, e4.G_LD)] == {e4.MBAR_TX}


# ============================================================== ex05
def test_ex05_classify_bound():
    cases = [((12, 87), "memory-bound"), ((85, 30), "compute-bound"), ((18, 22), "latency-bound"),
             ((75, 80), "memory-bound"), ((50, 50), "balanced")]
    for args, want in cases:
        assert e5.classify_bound(*args) == want


def test_ex05_occupancy():
    assert e5.occupancy_limiter(256, 128, 48 * 1024) == (2, "registers", 0.25)
    blocks, lim, occ = e5.occupancy_limiter(256, 32, 100 * 1024)
    assert lim == "smem" and blocks == 2
    assert e5.occupancy_limiter(1024, 32, 0)[2] == 1.0


def test_ex05_stall_fix():
    st = {"long_scoreboard": 55, "barrier": 20, "short_scoreboard": 10, "not_selected": 12, "wait": 3}
    assert e5.top_stall_fix(st)[0] == "long_scoreboard"
    assert e5.top_stall_fix({"math_pipe_throttle": 62, "not_selected": 25, "wait": 13}) == (
        "math_pipe_throttle", "use_tensor_cores_or_lower_precision")
    assert e5.top_stall_fix({"not_selected": 90, "wait": 10})[0] == "wait"  # not_selected is not a bottleneck candidate


def test_ex05_coalescing_and_banks():
    assert [e5.sectors_per_request(s) for s in (1, 2, 4, 32)] == [4, 8, 16, 32]
    assert [e5.bank_conflict_ways(s) for s in (1, 2, 3, 4, 32)] == [1, 2, 1, 4, 32]
    assert e5.sectors_per_request(1, elem_bytes=8) == 8  # 8 B elements span 256 B


def test_ex05_triage_table():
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
        assert e5.triage(t) == want, name


def test_ex05_determinism():
    assert e5.float_sum_distinct_results() > 1          # A change of order changes the bits.
    x = np.random.default_rng(3).normal(size=1001).astype(np.float32)
    assert e5.fixed_tree_sum(x) == e5.fixed_tree_sum(x.copy())
    assert e5.fixed_tree_sum(np.ones(1000)) == 1000.0
    src = "torch.backends.cudnn.benchmark = True\ny = x @ w\nout.index_add_(0, idx, vals)"
    assert e5.determinism_audit(src) == ["cudnn_benchmark", "missing_cublas_workspace_config",
                                          "missing_deterministic_flag", "scatter_add", "unseeded"]
    good = ("import os; os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'\ntorch.manual_seed(0)\n"
            "torch.use_deterministic_algorithms(True)\ny = x @ w")
    assert e5.determinism_audit(good) == []
    reduction = "cute.arch.atomic_add(gOut.iterator, cutlass.Float32(1.0))"
    counter = "arch.atomic_add(gCounter.iterator, cutlass.Int32(1))"
    assert "float_atomicAdd" in e5.determinism_audit(reduction)
    assert "float_atomicAdd" not in e5.determinism_audit(counter)
    assert "float_atomicAdd" in e5.determinism_audit(counter + "\n" + reduction)
    assert "float_atomicAdd" not in e5.determinism_audit("# " + reduction)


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
