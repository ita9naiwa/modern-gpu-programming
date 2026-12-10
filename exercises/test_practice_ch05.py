"""Tests for the Chapter 2 (`ch05` semantic ID) practice problems. Run from the book root with `python -m pytest -q exercises/test_practice_ch05.py`.

The expected values are the hand-worked values written in the practice solutions, entered as *literals*
(the values are not copied from the output of the answer module).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch05 as p  # noqa: E402


# ============================================================== Problem 1: cost of a padded SMEM tile
def test_practice_ch05_p1_padded_tile_cost():
    r = p.padded_tile_report((128, 32), (1, 136), 2)
    assert (r["size"], r["cosize"], r["holes"]) == (4096, 4344, 248)   # cosize = 1 + 127 + 31 x 136
    assert (r["bytes_used"], r["bytes_ideal"]) == (8688, 8192)
    assert r["overhead_pct"] == pytest.approx(6.0546875)
    assert r["hole_offsets"][:9] == [128, 129, 130, 131, 132, 133, 134, 135, 264]
    assert r["coalesced"] == "(128,32):(1,136)"                         # 128 x 1 is not 136, so the modes do not merge


def test_practice_ch05_p1_index_to_offset():
    assert p.idx2crd(700, (128, 32)) == (60, 5)
    assert p.layout_eval((128, 32), (1, 136), 700) == 740               # 60 + 5 x 136
    assert p.layout_eval((128, 32), (1, 136), 100 + 128 * 5) == 780     # coordinate (100, 5)
    assert p.padded_tile_report((128, 32), (1, 128), 2)["coalesced"] == "4096:1"


# ============================================================== Problem 2: stores through an overlapping layout
def test_practice_ch05_p2_broadcast_store_collides():
    r = p.collision_report((128, 256), (0, 1))
    assert (r["size"], r["distinct"], r["max_multiplicity"], r["injective"]) == (32768, 256, 128, False)
    assert r["first_collision"] == (0, 1)


def test_practice_ch05_p2_stride_typo_collides():
    bad = p.collision_report((4, 8), (1, 3))
    assert (bad["size"], bad["distinct"], bad["max_multiplicity"]) == (32, 25, 2)
    assert bad["first_collision"] == (3, 4)                             # both (3, 0) and (0, 1) have offset 3
    assert p.collision_report((4, 8), (1, 4))["injective"] is True


# ============================================================== Problem 3: vector load width
def test_practice_ch05_p3_vector_width_vs_lda():
    shape, bits = ((8, 16), 64), 16
    got = {lda: p.vector_width_elems(shape, ((1, 8), lda), bits) for lda in (4096, 4100, 4104, 4101)}
    assert got == {4096: 8, 4100: 4, 4104: 8, 4101: 1}
    assert p.vector_width_elems(shape, ((1, 8), 4100), 32) == 4         # for fp32, the limit is 4 elements (16 bytes)
    assert p.show(p.coalesce((shape, ((1, 8), 4100)))) == "(128,64):(1,4100)"
    assert p.vector_width_elems((128, 64), (2, 256), 16) == 1           # If the first stride is not 1, no vectorization is possible.


# ============================================================== Problem 4: TV layout ownership and composition
def test_practice_ch05_p4_exact_cover():
    good = (((8, 4), 4), ((1, 8), 32))
    bad = (((8, 4), 4), ((1, 8), 24))
    assert p.tv_ownership(good, 128)["exact_cover"] is True
    r = p.tv_ownership(bad, 128)
    assert (r["distinct"], r["duplicated_cells"], r["missing_cells"]) == (104, 24, 24)
    assert r["dup_example"] == (24, [(0, 1), (24, 0)])                  # (t0, v1) and (t24, v0) share cell 24.
    assert r["oob_cells"] == 0
    # Even without overlaps, the addresses are not an exact cover if they do not fill [0, cosize) of the tile.
    sparse = p.tv_ownership(((2, 2), (2, 4)), 4)
    assert (sparse["distinct"], sparse["duplicated_cells"], sparse["exact_cover"]) == (4, 0, False)
    assert sparse["missing_cells"] == 2 and sparse["oob_cells"] == 2    # addresses {0, 2, 4, 6}: cells 1 and 3 are empty, and 4 and 6 are outside the tile


def test_practice_ch05_p4_compose_with_row_major():
    rm = ((8, 16), (16, 1))
    strided = (((8, 4), 4), ((1, 8), 32))
    contig = (((8, 4), 4), ((1, 32), 8))
    assert p.show(p.composition(rm, strided)) == "((8,4),4):((16,1),4)"
    assert p.show(p.composition(rm, contig)) == "((8,4),4):((16,4),1)"
    assert p.tv_thread_offsets(rm, strided, 0) == [0, 4, 8, 12]
    assert p.tv_thread_offsets(rm, contig, 0) == [0, 1, 2, 3]
    assert p.tv_thread_offsets(rm, contig, 9) == [20, 21, 22, 23]


# ============================================================== Problem 5: boundary tiles
def test_practice_ch05_p5_boundary_grid():
    r = p.boundary_report(1000, 500, 128, 64)
    assert (r["grid"], r["ctas"]) == ((8, 8), 64)
    assert (r["padded"], r["real"], r["wasted"]) == (524288, 500000, 24288)
    assert r["waste_pct"] == pytest.approx(4.6325683594)
    assert r["last_valid"] == (104, 52) and r["exact"] is False


def test_practice_ch05_p5_divide_covers_more_than_extent():
    r = p.divide_1d_oob(1000, 128)
    assert (r["layout"], r["size"], r["covered"], r["oob"]) == ("(128,8):(1,128)", 1024, 1024, 24)
    assert p.divide_1d_oob(1024, 128)["oob"] == 0


# ============================================================== Problem 6: SM80 C fragment store
def test_practice_ch05_p6_c_fragment_sectors():
    compact = [p.c_store_sectors(8, 2, i) for i in (0, 1)]
    assert [(c["sectors"], c["useful_bytes"], c["efficiency_pct"]) for c in compact] == [(4, 128, 100.0)] * 2
    wide = [p.c_store_sectors(4096, 2, i) for i in (0, 1)]
    assert [(c["sectors"], c["efficiency_pct"]) for c in wide] == [(8, 50.0)] * 2
    odd = p.c_store_sectors(4100, 2, 0)
    assert (odd["sectors"], odd["efficiency_pct"]) == (10, 40.0)
    assert p.c_store_sectors(4096, 4, 0)["efficiency_pct"] == 100.0     # an fp32 pair is 8 bytes, x 4 lanes = 32 bytes


# ============================================================== Problem 7: composition that fails silently
def test_practice_ch05_p7_silent_composition():
    r = p.silent_composition_scan(((4, 6), (6, 1)), (1, 2, 3, 4, 6), 24)
    assert (len(r["raised"]), len(r["ok"]), len(r["silent"])) == (27, 24, 3)
    assert r["silent"] == [(4, 3, "(2,2):(18,1)"), (6, 3, "(2,3):(18,1)"), (8, 3, "(2,4):(18,1)")]
    assert (3, 3) in r["raised"]                                        # the pair 3:3 is rejected cleanly
    assert p.offsets(p.composition(((4, 6), (6, 1)), (4, 2))) == [0, 12, 1, 13]   # (2,2):(12,1) = A(B(i)), with B = 4:2
