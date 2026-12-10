"""Extra worked-example checks for Chapter 12 (`ch13` semantic ID: CuTe DSL in Python). Run from the book root: python3 -m pytest -q exercises/test_practice_ch13_extra.py

Every value below comes from the CPU oracles in labs/: ch05_cute_layout_cpu.py (layouts), ch06_swizzle_verifier.py (swizzle and waves),
and ch13_cute_dsl_python.py (SMEM and TMEM budget, local_tile, bank counts).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labs"))

import ch05_cute_layout_cpu as c5  # noqa: E402
import ch06_swizzle_verifier as c6  # noqa: E402
import ch13_cute_dsl_python as c13  # noqa: E402


# ---- Extra 1: make_layout, size, cosize on a 2x4 tile
def test_ch13x_p1_size_cosize_no_holes():
    a = c5.L("(2,4):(4,1)")
    assert c5.size(a) == 8 and a.cosize() == 8


def test_ch13x_p1_offset_and_colex_index():
    a = c5.L("(2,4):(4,1)")
    assert a((1, 2)) == 6
    assert c5.idx2crd(3, (2, 4)) == (1, 1) and a(3) == 5


# ---- Extra 2: coalesce a 2x4 layout with a gap
def test_ch13x_p2_coalesce_same_function():
    b = c5.L("(2,4):(2,4)")
    co = c5.coalesce(b)
    assert repr(co) == "8:2"
    assert c5.same_function(co, b)


def test_ch13x_p2_size_cosize_and_index_6():
    b = c5.L("(2,4):(2,4)")
    co = c5.coalesce(b)
    assert c5.size(co) == 8 and co.cosize() == 15
    assert c5.idx2crd(6, (2, 4)) == (0, 3) and b(6) == 12 and co(6) == 12


# ---- Extra 3: composition with a tiler 4:2
def test_ch13x_p3_composition_offsets():
    a = c5.L("(2,4):(1,2)")
    r = c5.composition(a, c5.L("4:2"))
    assert repr(r) == "4:2"
    assert [r(c) for c in range(4)] == [0, 2, 4, 6]
    assert [a(c5.L("4:2")(c)) for c in range(4)] == [0, 2, 4, 6]


def test_ch13x_p3_index3_is_coordinate_0_3():
    r = c5.composition(c5.L("(2,4):(1,2)"), c5.L("4:2"))
    assert r(3) == 6 and c5.idx2crd(6, (2, 4)) == (0, 3)


# ---- Extra 4: local_tile on a 4x8 row-major tensor
def test_ch13x_p4_local_tile_start_and_layout():
    tile, start, zipped = c13.local_tile_2d((4, 8), (8, 1), (2, 4), (1, 1))
    assert tile == ((2, 4), (8, 1))
    assert start == 20
    assert [start + o for o in c13.layout_offsets((2, 4), (8, 1))] == [20, 28, 21, 29, 22, 30, 23, 31]
    assert zipped == (((2, 4), (2, 2)), ((8, 1), (16, 4)))
    assert c5.size(zipped[0][1]) == 4


# ---- Extra 5: make_swizzle(1, 0, 2) on eight offsets
def test_ch13x_p5_swizzle_moves_and_is_an_involution():
    s = c6.Swizzle(1, 0, 2)
    assert [s(x) for x in range(8)] == [0, 1, 2, 3, 5, 4, 7, 6]
    assert [c13.swizzle(1, 0, 2, x) for x in range(8)] == [0, 1, 2, 3, 5, 4, 7, 6]
    assert [s(s(x)) for x in range(8)] == list(range(8))


# ---- Extra 6: layout plus make_swizzle(3, 0, 3) on an 8x8 fp32 tile
def test_ch13x_p6_column_read_waves_without_and_with_swizzle():
    lay = c5.L("(8,8):(8,1)")
    plain = [lay((r, 0)) for r in range(8)]
    assert plain == [0, 8, 16, 24, 32, 40, 48, 56]
    assert c13.wavefronts_32bit(plain) == 2
    swz = [c13.swizzle(3, 0, 3, lay((r, 0))) for r in range(8)]
    assert swz == [0, 9, 18, 27, 36, 45, 54, 63]
    assert [w % 32 for w in swz] == [0, 9, 18, 27, 4, 13, 22, 31]
    assert c13.wavefronts_32bit(swz) == 1
    assert c13.swizzle(3, 0, 3, lay((3, 0))) == 27
    assert c6.Swizzle(3, 0, 3)(24) == 27


# ---- Extra 7: TV layout ((2,2),(2,2)):((1,8),(4,2)) on a 4x4 tile
def test_ch13x_p7_owner_of_tile_element_1_2():
    tv = c5.L("((2,2),(2,2)):((1,8),(4,2))")
    owners = [(t, v) for t in range(4) for v in range(4)
              if tv(((t % 2, t // 2), (v % 2, v // 2))) == 1 + 4 * 2]
    assert owners == [(3, 0)]


def test_ch13x_p7_thread0_elements_and_cover():
    tv = c5.L("((2,2),(2,2)):((1,8),(4,2))")
    offs0 = [tv(((0, 0), (v % 2, v // 2))) for v in range(4)]
    assert offs0 == [0, 4, 2, 6]
    assert [(o % 4, o // 4) for o in offs0] == [(0, 0), (0, 1), (2, 0), (2, 1)]
    allo = sorted(tv(((t % 2, t // 2), (v % 2, v // 2))) for t in range(4) for v in range(4))
    assert allo == list(range(16))


# ---- Extra 8: stages and SMEM for a 128x256x64 bf16 tile (TMA store, one accumulator buffer)
def test_ch13x_p8_stage_bytes_stages_and_smem():
    g = c13.gemm_budget(128, 256, 64)
    assert g["a"] == 16384 and g["b"] == 32768 and g["ab"] == 49152
    assert g["c_bytes"] == 16384 and g["barrier"] == 128
    assert g["auto_st"] == 4 and g["st"] == 4
    assert g["total"] == 213120
    assert g["cta_smem"] == 1 and g["cols_alloc"] == 256 and g["cta_tmem"] == 2 and g["cta_per_sm"] == 1


# ---- Extra 9: TMEM columns for two accumulator buffers
def test_ch13x_p9_tmem_columns_and_ctas():
    expect = {64: (128, 128, 4), 96: (192, 256, 2), 160: (320, 512, 1), 224: (448, 512, 1), 320: (640, 1024, 0)}
    for n, (need, alloc, ctas) in expect.items():
        g = c13.gemm_budget(128, n, 64, acc=2)
        assert (g["cols_need"], g["cols_alloc"], g["cta_tmem"]) == (need, alloc, ctas), n


# ---- Extra 10: stage count is Constexpr, K loop count is runtime
def test_ch13x_p10_stage_count_no_c_staging():
    g = c13.gemm_budget(128, 128, 64, epi="none", acc=1)
    assert g["ab"] == 32768 and g["auto_st"] == 7 and g["st"] == 7


def test_ch13x_p10_k_loop_counts_and_variants():
    counts = [c5.ceil_div(k, 64) for k in (4096, 1000, 4096, 64)]
    assert counts == [64, 16, 64, 1]
    assert len(set(counts)) == 3


# ---- Extra 11: wrong row stride in a 64x8 fp16 tile
def test_ch13x_p11_intended_and_edited_stride():
    ok = c5.L("(64,8):(8,1)")
    bad = c5.L("(64,8):(64,1)")
    assert c5.size(ok) == 512 and ok.cosize() == 512 and ok.cosize() * 2 == 1024
    assert c5.size(bad) == 512 and bad.cosize() == 4040 and bad.cosize() * 2 == 8080
    assert bad((63, 7)) == 4039


# ---- Extra 12: static tile count drops the partial last tile
def test_ch13x_p12_ceil_div_and_partial_tile_predicate():
    assert c5.ceil_div(100, 64) == 2 and 100 // 64 == 1
    assert 100 - 64 == 36
    # the second row tile covers rows 64..127; a predicate keeps only rows < 100
    valid_rows = [r for r in range(64, 128) if r < 100]
    assert len(valid_rows) == 36 and valid_rows[0] == 64 and valid_rows[-1] == 99


# ---- Extra 13: expect_tx byte count for a 128x192x64 bf16 stage
def test_ch13x_p13_stage_expect_tx_bytes():
    g = c13.gemm_budget(128, 192, 64)
    assert g["a"] == 16384 and g["b"] == 24576
    assert g["expect_tx"] == 40960


# ---- Extra 14: missing fence before a TMA store of the C tile (128x256 fp16)
def test_ch13x_p14_c_tile_and_staging_bytes():
    g = c13.gemm_budget(128, 256, 64)
    assert g["c_bytes"] == 16384
    assert c5.ceil_div(256, 32) == 8
    assert 128 * 32 * 2 == 8192 and 128 * 256 * 2 == 65536
    assert g["c_bytes"] == 2 * (128 * 32 * 2)


# ---- Extra 15: bank conflict in a 16x16 fp32 tile, pitch 16 and pitch 17
def test_ch13x_p15_pitch16_conflict_and_pitch17_fix():
    pitch16 = [16 * r for r in range(16)]
    assert sorted({w % 32 for w in pitch16}) == [0, 16]
    assert c13.wavefronts_32bit(pitch16) == 8
    pitch17 = [17 * r for r in range(16)]
    assert c13.wavefronts_32bit(pitch17) == 1
    assert c5.L("(16,16):(16,1)").cosize() == 256
    assert c5.L("(16,16):(17,1)").cosize() == 271


# ---- Extra 16: choose the swizzle for an 8x64 fp16 tile (16 B reads, 8 threads)
def test_ch13x_p16_swizzle_choice_by_wavefronts():
    def addrs(kind):
        out = []
        for r in range(8):
            e = 64 * r
            if kind == "s233":
                e = c13.swizzle(2, 3, 3, e)
            elif kind == "s333":
                e = c13.swizzle(3, 3, 3, e)
            out.append(2 * e)
        return out

    assert c6.wavefronts(addrs("none"), 16) == 8
    assert c6.wavefronts(addrs("s233"), 16) == 2
    assert c6.wavefronts(addrs("s333"), 16) == 1
    assert all(c6.Swizzle(3, 3, 3)(64 * r) == c13.swizzle(3, 3, 3, 64 * r) for r in range(8))
