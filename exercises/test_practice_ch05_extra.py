"""Extra worked-example checks for ch05 (CuTe layout algebra). Run from the book root: python3 -m pytest -q exercises/test_practice_ch05_extra.py"""

# ---- part 1
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labs"))

from ch05_cute_layout_cpu import (  # noqa: E402
    Layout,
    L,
    composition,
    compact_col_major,
    crd2idx,
    depth,
    idx2crd,
    rank,
    same_function,
    size,
)


def test_ch05x_p1_colex_2x3_table():
    expected = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    assert [idx2crd(i, (2, 3)) for i in range(6)] == expected


def test_ch05x_p1_colex_back_2x3():
    stride = compact_col_major((2, 3))
    assert stride == (1, 2)
    assert crd2idx((1, 2), (2, 3), stride) == 5
    assert crd2idx((0, 2), (2, 3), stride) == 4


def test_ch05x_p1_colex_3mode_i7():
    assert idx2crd(7, (3, 2, 2)) == (1, 0, 1)
    stride = compact_col_major((3, 2, 2))
    assert stride == (1, 3, 6)
    assert crd2idx((1, 0, 1), (3, 2, 2), stride) == 7


def test_ch05x_p1_colex_16x8_i37():
    assert idx2crd(37, (16, 8)) == (5, 2)
    assert L("(16,8):(1,16)")((5, 2)) == 37
    assert L("(16,8):(8,1)")((5, 2)) == 42


def test_ch05x_p1_colex_nested_i17():
    shape = ((2, 3), 4)
    assert idx2crd(17, shape) == ((1, 2), 2)
    assert compact_col_major(shape) == ((1, 2), 6)
    assert crd2idx(((1, 2), 2), shape, ((1, 2), 6)) == 17
    assert crd2idx(((1, 2), 2), shape, ((1, 2), 8)) == 21


def test_ch05x_p1_outside_shape_no_wrap():
    assert idx2crd(30, (3, 4)) == (0, 10)
    assert L("(3,4):(1,3)")(30) == 30


def test_ch05x_p1_rank_depth_size():
    assert rank((2, (2, 2))) == 2
    assert depth((2, (2, 2))) == 2
    assert size((2, (2, 2))) == 8
    assert rank(((2, 3), 4)) == 2
    assert depth(((2, 3), 4)) == 2
    assert size(((2, 3), 4)) == 24


def test_ch05x_p1_congruent_rejected():
    rejected = False
    try:
        Layout((2, (2, 2)), (4, 2, 1))
    except AssertionError:
        rejected = True
    assert rejected


def test_ch05x_p1_nested_stride_table_2_2_4():
    lay = L("(2,(2,2)):(4,(2,1))")
    rows = [
        (0, (0, (0, 0)), 0),
        (1, (1, (0, 0)), 4),
        (2, (0, (1, 0)), 2),
        (3, (1, (1, 0)), 6),
        (4, (0, (0, 1)), 1),
        (5, (1, (0, 1)), 5),
        (6, (0, (1, 1)), 3),
        (7, (1, (1, 1)), 7),
    ]
    for i, coord, off in rows:
        assert idx2crd(i, lay.shape) == coord
        assert lay(i) == off
    assert lay.size() == 8
    assert lay.cosize() == 8


def test_ch05x_p1_fig2_trace_i7():
    lay = L("((2,2),3):((1,6),2)")
    assert idx2crd(7, lay.shape) == ((1, 1), 1)
    assert lay(7) == 9
    assert lay.size() == 12
    assert lay.cosize() == 12


def test_ch05x_p1_2x4_col_row_tables():
    col = L("(2,4):(1,2)")
    row = L("(2,4):(4,1)")
    assert [col(i) for i in range(8)] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert [row(i) for i in range(8)] == [0, 4, 1, 5, 2, 6, 3, 7]
    assert [col((0, n)) for n in range(4)] == [0, 2, 4, 6]
    assert [col((1, n)) for n in range(4)] == [1, 3, 5, 7]
    assert [row((0, n)) for n in range(4)] == [0, 1, 2, 3]
    assert [row((1, n)) for n in range(4)] == [4, 5, 6, 7]
    assert col((1, 2)) == 5
    assert row((1, 2)) == 6


def test_ch05x_p1_4x8_col_row_13():
    assert idx2crd(13, (4, 8)) == (1, 3)
    assert L("(4,8):(1,4)")(13) == 13
    assert L("(4,8):(8,1)")(13) == 11
    row = L("(4,8):(8,1)")
    assert [row(i) for i in range(6)] == [0, 8, 16, 24, 1, 9]


def test_ch05x_p1_size_cosize_2x4():
    compact = L("(2,4):(1,2)")
    padded = L("(2,4):(1,3)")
    bcast = L("(2,4):(0,1)")
    assert (compact.size(), compact.cosize()) == (8, 8)
    assert (padded.size(), padded.cosize()) == (8, 11)
    assert (bcast.size(), bcast.cosize()) == (8, 4)
    assert sorted(padded.image()) == [0, 1, 3, 4, 6, 7, 9, 10]
    holes = sorted(set(range(padded.cosize())) - set(padded.image()))
    assert holes == [2, 5, 8]
    assert sorted(set(bcast.image())) == [0, 1, 2, 3]
    assert len(set(bcast.image())) == 4


def test_ch05x_p1_size_cosize_examples():
    lay = L("(4,8):(1,5)")
    assert (lay.size(), lay.cosize()) == (32, 39)
    assert lay((3, 7)) == 38
    lay2 = L("(4,2):(2,8)")
    assert (lay2.size(), lay2.cosize()) == (8, 15)
    assert sorted(lay2.image()) == [0, 2, 4, 6, 8, 10, 12, 14]
    lay3 = L("(2,2):(0,3)")
    assert lay3.image() == [0, 0, 3, 3]
    assert (lay3.size(), lay3.cosize()) == (4, 4)
    blk = L("((2,2),(2,4)):((0,2),(0,4))")
    assert (blk.size(), blk.cosize()) == (32, 15)
    assert len(set(blk.image())) == 8


def test_ch05x_p1_tile32_padded():
    lay = L("(32,32):(33,1)")
    assert (lay.size(), lay.cosize()) == (1024, 1055)
    assert len(set(lay.image())) == 1024
    holes = sorted(set(range(lay.cosize())) - set(lay.image()))
    assert len(holes) == 31
    assert holes[0] == 32
    assert holes[1] == 65
    assert holes[-1] == 1022
    assert lay((31, 31)) == 1054
    assert lay.cosize() * 4 == 4220
    assert lay.size() * 4 == 4096


def test_ch05x_p1_nested_holes_17_23():
    lay = L("((2,3),4):((1,2),8)")
    assert (lay.size(), lay.cosize()) == (24, 30)
    assert idx2crd(17, lay.shape) == ((1, 2), 2)
    assert lay(17) == 21
    assert idx2crd(23, lay.shape) == ((1, 2), 3)
    assert lay(23) == 29
    assert lay(lay.size() - 1) + 1 == 30
    holes = sorted(set(range(lay.cosize())) - set(lay.image()))
    assert holes == [6, 7, 14, 15, 22, 23]


def test_ch05x_p1_objective_compositions():
    r1 = composition(L("20:2"), L("(5,4):(4,1)"))
    assert repr(r1) == "(5,4):(8,2)"
    assert same_function(r1, L("(5,4):(8,2)"))
    r2 = composition(L("(6,2):(8,2)"), L("(4,3):(3,1)"))
    assert repr(r2) == "((2,2),3):((24,2),8)"
    assert same_function(r2, L("((2,2),3):((24,2),8)"))

# ---- part 2
"""ch05 CuTe layout algebra: extra worked examples (part p2).

Every expected value is a literal copied from the hand worked examples in the chapter.
The oracle is labs/ch05_cute_layout_cpu.py, imported from the book's labs folder.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labs"))

import pytest  # noqa: E402

from ch05_cute_layout_cpu import (  # noqa: E402
    Layout,
    L,
    coalesce,
    complement,
    composition,
    crd2idx,
    idx2crd,
    logical_divide,
    logical_product,
)


# ---------------------------------------------------------------- hierarchy
def test_ch05x_p2_hierarchy_offsets_of_nested_shape():
    h = Layout((2, (2, 2)), (2, (1, 4)))
    assert h.image() == [0, 2, 1, 3, 4, 6, 5, 7]
    assert idx2crd(5, h.shape) == (1, (0, 1))
    assert h((1, (0, 1))) == 6
    assert h((1, 3)) == 7
    assert h.size() == 8 and h.cosize() == 8


def test_ch05x_p2_hierarchy_mode1_is_not_one_stride():
    h = Layout((2, (2, 2)), (2, (1, 4)))
    assert [crd2idx((0, c), h.shape, h.stride) for c in range(4)] == [0, 1, 4, 5]


def test_ch05x_p2_hierarchy_fold_rank3_into_rank2():
    f3 = Layout((2, 2, 2), (2, 1, 4))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                assert f3((a, b, c)) == 2 * (a + 2 * c) + b  # merge c into a: (4,2):(2,1)
    assert [f3((0, b, c)) for c in range(2) for b in range(2)] == [0, 1, 4, 5]


def test_ch05x_p2_hierarchy_mixed_layout_index_22():
    m = Layout(((2, 2), (4, 2)), ((1, 8), (2, 16)))
    assert idx2crd(22, m.shape) == ((0, 1), (1, 1))
    assert m(22) == 26
    assert m.size() == 32 and m.cosize() == 32


# ---------------------------------------------------------------- coalesce
def test_ch05x_p2_coalesce_rule1_drop_size1_mode():
    assert coalesce(L("(4,1):(1,7)")) == Layout(4, 1)


def test_ch05x_p2_coalesce_rule2_drop_leading_size1_mode():
    assert coalesce(L("(1,4):(7,2)")) == Layout(4, 2)


def test_ch05x_p2_coalesce_rule3_merge_contiguous_modes():
    assert coalesce(L("(4,2):(1,4)")) == Layout(8, 1)


def test_ch05x_p2_coalesce_rule4_no_merge_when_gap():
    assert coalesce(L("(4,2):(1,8)")) == L("(4,2):(1,8)")


def test_ch05x_p2_coalesce_realistic_two_runs_of_32():
    before = L("(8,(4,2)):(1,(8,64))")
    after = coalesce(before)
    assert after == L("(32,2):(1,64)")
    assert before.image() == after.image()
    assert before.image()[30:34] == [30, 31, 64, 65]


def test_ch05x_p2_coalesce_flat_example_and_row_major_no_merge():
    assert coalesce(L("(2,(1,6)):(1,(6,2))")) == Layout(12, 1)
    assert coalesce(L("(4,8):(8,1)")) == L("(4,8):(8,1)")


# ---------------------------------------------------------------- composition
def test_ch05x_p2_composition_rank1_a_on_2x4_b():
    assert composition(Layout(20, 2), L("(5,4):(4,1)")) == L("(5,4):(8,2)")
    assert composition(Layout(8, 3), L("(2,4):(4,1)")) == L("(2,4):(12,3)")
    r = composition(Layout(8, 3), L("(2,4):(4,1)"))
    assert [r((m, n)) for m in range(2) for n in range(4)] == [0, 3, 6, 9, 12, 15, 18, 21]


def test_ch05x_p2_composition_divide_out_mod_out_second_case():
    a = L("(6,4):(1,8)")
    assert a.image() == [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29]
    b = Layout(4, 3)
    assert [a(b(i)) for i in range(4)] == [0, 3, 8, 11]
    r = composition(a, b)
    assert r == L("(2,2):(3,8)")
    assert [r(i) for i in range(4)] == [0, 3, 8, 11]


def test_ch05x_p2_composition_wide_b_keeps_shape():
    assert composition(L("(6,4):(1,8)"), Layout(8, 3)) == L("(2,4):(3,8)")


def test_ch05x_p2_composition_divisibility_failure_raises():
    with pytest.raises(AssertionError):
        composition(L("(6,4):(1,8)"), Layout(5, 3))  # 5 % 2 != 0
    with pytest.raises(AssertionError):
        composition(L("(4,6):(6,1)"), Layout(3, 3))


def test_ch05x_p2_composition_silent_error_stride4_on_6x4():
    a = L("(6,4):(1,8)")
    b = Layout(4, 4)
    r = composition(a, b)
    assert r == L("(2,2):(4,8)")
    assert [a(b(i)) for i in range(4)] == [0, 4, 10, 16]
    assert [r(i) for i in range(4)] == [0, 4, 8, 12]  # i = 2 is wrong: 8 != 10


def test_ch05x_p2_composition_silent_error_stride2_on_3x6():
    a = L("(3,6):(2,3)")
    r = composition(a, Layout(6, 2))
    assert r == L("(2,3):(4,3)")
    assert r(2) == 3 and a(4) == 5


# ---------------------------------------------------------------- complement
def test_ch05x_p2_complement_tiny_2_in_8():
    c = complement(Layout(2, 1), 8)
    assert c == Layout(4, 2)
    covered = sorted(t + o for t in Layout(2, 1).image() for o in c.image())
    assert covered == list(range(8))


def test_ch05x_p2_complement_4_stride2_in_24():
    c = complement(L("4:2"), 24)
    assert c == L("(2,3):(1,8)")
    assert c.image() == [0, 1, 8, 9, 16, 17]


def test_ch05x_p2_complement_holes_first_6_stride4_in_24():
    assert complement(L("6:4"), 24) == Layout(4, 1)


def test_ch05x_p2_complement_table_rows():
    assert complement(L("4:1"), 24) == L("6:4")
    assert complement(L("(2,4):(1,6)"), 24) == L("3:2")
    assert complement(L("(2,2):(1,6)"), 24) == L("(3,2):(2,12)")
    assert complement(L("(4,6):(1,4)"), 24) == L("1:0")


def test_ch05x_p2_complement_non_injective_raises_in_oracle():
    with pytest.raises(AssertionError):
        complement(L("(3,2):(3,1)"), 24)


# ---------------------------------------------------------------- divide and product
def test_ch05x_p2_divide_tiny_1d():
    assert logical_divide(Layout(8, 1), Layout(4, 1)) == L("(4,2):(1,4)")
    assert logical_divide(Layout(8, 1), Layout(4, 2)) == L("(4,2):(2,1)")


def test_ch05x_p2_divide_4x8_by_2x4_logical():
    a = L("(4,8):(1,4)")
    assert a.image() == list(range(32))
    d = logical_divide(a, (2, 4))
    assert d == L("((2,2),(4,2)):((1,2),(4,16))")
    assert sorted(d.image()) == list(range(32))


def test_ch05x_p2_divide_4x8_by_2x4_mode_steps():
    assert logical_divide(L("4:1"), 2) == L("(2,2):(1,2)")
    assert complement(L("2:1"), 4) == Layout(2, 2)
    assert composition(L("4:1"), L("(2,2):(1,2)")) == L("(2,2):(1,2)")
    assert complement(L("4:1"), 8) == Layout(2, 4)
    assert logical_divide(L("8:4"), L("4:1")) == L("(4,2):(4,16)")


def test_ch05x_p2_zipped_tiled_flat_4x8_by_2x4():
    zipped = L("((2,4),(2,2)):((1,4),(2,16))")
    tiled = L("((2,4),2,2):((1,4),2,16)")
    flat = L("(2,4,2,2):(1,4,2,16)")
    assert zipped.image() == tiled.image() == flat.image()
    assert [zipped(((a, b), (0, 0))) for a in range(2) for b in range(4)] == [0, 4, 8, 12, 1, 5, 9, 13]
    assert zipped(((1, 3), (1, 1))) == 31
    assert L("(4,8):(1,4)")((3, 7)) == 31


def test_ch05x_p2_logical_product_1d_matches_divide():
    p = logical_product(L("(2,2):(4,1)"), L("6:1"))
    assert p == L("((2,2),(2,3)):((4,1),(2,8))")
    assert sorted(p.image()) == list(range(24))


def test_ch05x_p2_logical_product_2x4_block_by_2x2_grid():
    p = logical_product(L("(2,4):(1,2)"), L("(2,2):(1,2)"))
    assert p == L("((2,4),(2,2)):((1,2),(8,16))")
    assert p.image() == list(range(32))
    assert complement(L("(2,4):(1,2)"), 32) == L("4:8")
    assert composition(L("4:8"), L("(2,2):(1,2)")) == L("(2,2):(8,16)")


def test_ch05x_p2_divide_1d_example_four_by_two_by_three():
    a = L("(4,2,3):(2,1,8)")
    assert a.image()[:8] == [0, 2, 4, 6, 1, 3, 5, 7]
    d = logical_divide(a, Layout(4, 2))
    assert d == L("((2,2),(2,3)):((4,1),(2,8))")
    assert sorted(d.image()) == list(range(24))


def test_ch05x_p2_divide_figure5_by_4x8_tiles():
    a = L("(8,24):(1,8)")
    d = logical_divide(a, (Layout(4, 1), Layout(8, 1)))
    assert d == L("((4,2),(8,3)):((1,4),(8,64))")
    z = L("((4,8),(2,3)):((1,8),(4,64))")
    assert [z(((0, 0), (x, y))) for x in range(2) for y in range(3)] == [0, 64, 128, 4, 68, 132]
    assert z(((3, 7), (1, 2))) == 191 == a((7, 23))


def test_ch05x_p2_divide_9_by_nested_tile():
    a = L("(9,(4,8)):(59,(13,1))")
    d = logical_divide(a, (Layout(3, 3), L("(2,4):(1,8)")))
    assert d == L("((3,3),((2,4),(2,2))):((177,59),((13,2),(26,1)))")


def test_ch05x_p2_tiler_by_mode_composition():
    a = L("(12,(4,8)):(59,(13,1))")
    assert composition(a, (Layout(3, 4), Layout(8, 2))) == L("(3,(2,4)):(236,(26,1))")
    assert composition(a, (Layout(3, 1), Layout(8, 1))) == L("(3,(4,2)):(59,(13,1))")


def test_ch05x_p2_product_2x5_block_on_3x4_grid():
    p = logical_product(L("(2,5):(5,1)"), L("(3,4):(1,3)"))
    assert p == L("((2,5),(3,4)):((5,1),(10,30))")
    assert complement(L("(2,5):(5,1)"), 120) == Layout(12, 10)

# ---- part 3
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labs"))

from ch05_cute_layout_cpu import (  # noqa: E402
    L,
    Layout,
    ceil_div,
    coalesce,
    composition,
    cosize,
    crd2idx,
    idx2crd,
    rank,
    same_function,
)


def test_ch05x_p3_engine_toy_2x4_offsets():
    # Layout (2,4):(1,2); element (1,2) reads engine[5]
    A = L("(2,4):(1,2)")
    assert A((1, 2)) == 5
    assert A.image() == [0, 1, 2, 3, 4, 5, 6, 7]


def test_ch05x_p3_engine_toy_zipped_2x2_tiles():
    # zipped_divide by (2,2) gives ((2,2),(1,2)):((1,2),(0,4)). The rest mode of size 1 prints stride 0.
    Z = Layout(((2, 2), (1, 2)), ((1, 2), (0, 4)))
    assert repr(Z) == "((2,2),(1,2)):((1,2),(0,4))"
    A = L("(2,4):(1,2)")
    for i in range(2):
        for j in range(2):
            for t0 in range(1):
                for t1 in range(2):
                    assert Z(((i, j), (t0, t1))) == A((i + 2 * t0, j + 2 * t1))
    assert [Z(((i, j), (0, 0))) for j in range(2) for i in range(2)] == [0, 1, 2, 3]
    assert [Z(((i, j), (0, 1))) for j in range(2) for i in range(2)] == [4, 5, 6, 7]


def test_ch05x_p3_engine_toy_thread3_offsets():
    # thread 3 of a (2,2):(1,2) thread layout is at coordinate (1,1)
    Z = Layout(((2, 2), (1, 2)), ((1, 2), (2, 4)))
    assert idx2crd(3, (2, 2)) == (1, 1)
    assert Z(((1, 1), (0, 0))) == 3
    assert Z(((1, 1), (0, 1))) == 7


def test_ch05x_p3_realistic_zipped_8x24_matches_parent():
    # ((4,8),(2,3)):((1,8),(4,64)) reads the 8x24 column-major matrix
    M = L("(8,24):(1,8)")
    Z2 = Layout(((4, 8), (2, 3)), ((1, 8), (4, 64)))
    assert repr(Z2) == "((4,8),(2,3)):((1,8),(4,64))"
    for i in range(4):
        for j in range(8):
            for a in range(2):
                for b in range(3):
                    assert Z2(((i, j), (a, b))) == M((i + 4 * a, j + 8 * b))


def test_ch05x_p3_cta_tile_1_2_starts_at_132():
    M = L("(8,24):(1,8)")
    Z2 = Layout(((4, 8), (2, 3)), ((1, 8), (4, 64)))
    assert M((4, 16)) == 132
    assert Z2(((0, 0), (1, 2))) == 132
    assert 1 * 4 + 2 * 64 == 132


def test_ch05x_p3_thread5_offsets_by_hand():
    M = L("(8,24):(1,8)")
    Z2 = Layout(((4, 8), (2, 3)), ((1, 8), (4, 64)))
    assert idx2crd(5, (4, 8)) == (1, 1)
    offs = [M((1 + 4 * a, 1 + 8 * b)) for a in range(2) for b in range(3)]
    assert offs == [9, 73, 137, 13, 77, 141]
    assert [Z2(((1, 1), (a, b))) for a in range(2) for b in range(3)] == [9, 73, 137, 13, 77, 141]


def test_ch05x_p3_thread5_mn_cells():
    cells = [(1 + 4 * a, 1 + 8 * b) for a in range(2) for b in range(3)]
    assert cells == [(1, 1), (1, 9), (1, 17), (5, 1), (5, 9), (5, 17)]


def test_ch05x_p3_thread37_coordinate_row_vs_col_major():
    # stride-ordered coordinate: (4,5) for (32,8):(8,1); (5,1) for (32,8):(1,32)
    assert crd2idx((4, 5), (32, 8), (8, 1)) == 37
    assert crd2idx((5, 1), (32, 8), (1, 32)) == 37
    assert idx2crd(37, (32, 8)) == (5, 1)


def test_ch05x_p3_toy_tv_2x4_is_bijective():
    TV = Layout((4, 2), (2, 1))
    assert [TV((t, v)) for t in range(4) for v in range(2)] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert sorted(TV.image()) == list(range(8))


def test_ch05x_p3_toy_tv_rowmajor_addresses():
    RM = L("(2,4):(4,1)")
    assert [RM((v, t)) for t in range(4) for v in range(2)] == [0, 4, 1, 5, 2, 6, 3, 7]


def test_ch05x_p3_toy_tv_cells_are_column_owners():
    TV = Layout((4, 2), (2, 1))
    cells = [(TV((t, v)) % 2, TV((t, v)) // 2) for t in range(4) for v in range(2)]
    assert cells == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)]


def test_ch05x_p3_tv_1d_toys():
    cyc = L("(2,4):(1,2)")
    blk = L("(2,4):(4,1)")
    assert sorted(cyc.image()) == list(range(8))
    assert sorted(blk.image()) == list(range(8))
    assert [cyc((t, v)) for t in range(2) for v in range(4)] == [0, 2, 4, 6, 1, 3, 5, 7]
    assert [blk((t, v)) for t in range(2) for v in range(4)] == [0, 1, 2, 3, 4, 5, 6, 7]


def test_ch05x_p3_tv_8x4_offsets_and_owner_grid():
    TVk = L("((2,4),(2,2)):((8,1),(4,16))")
    assert TVk.size() == 32
    assert sorted(TVk.image()) == list(range(32))
    assert [TVk((0, v)) for v in range(4)] == [0, 4, 16, 20]
    assert [TVk((1, v)) for v in range(4)] == [8, 12, 24, 28]
    assert [TVk((2, v)) for v in range(4)] == [1, 5, 17, 21]
    grid = [[0] * 8 for _ in range(4)]
    for t in range(8):
        for v in range(4):
            o = TVk((t, v))
            grid[o % 4][o // 4] = t
    assert grid == [
        [0, 0, 1, 1, 0, 0, 1, 1],
        [2, 2, 3, 3, 2, 2, 3, 3],
        [4, 4, 5, 5, 4, 4, 5, 5],
        [6, 6, 7, 7, 6, 6, 7, 7],
    ]


def test_ch05x_p3_tv_compose_with_data_layouts():
    TVk = L("((2,4),(2,2)):((8,1),(4,16))")
    cm = composition(L("(4,8):(1,4)"), TVk)
    rm = composition(L("(4,8):(8,1)"), TVk)
    assert repr(cm) == "((2,4),(2,2)):((8,1),(4,16))"
    assert same_function(cm, TVk)
    assert repr(rm) == "((2,4),(2,2)):((2,8),(1,4))"


def test_ch05x_p3_cecka_8x8_compositions():
    T8 = L("((4,8),2):((16,1),8)")
    assert repr(composition(L("(8,8):(1,8)"), T8)) == "((4,8),2):((16,1),8)"
    assert repr(composition(L("(8,8):(8,1)"), T8)) == "((4,8),2):((2,8),1)"
    assert repr(composition(L("(8,8):(1,9)"), T8)) == "((4,8),2):((18,1),9)"


def test_ch05x_p3_volta_thrid_offsets():
    ThrID = Layout((4, 2), (1, 16))
    assert [ThrID(i) for i in range(8)] == [0, 1, 2, 3, 16, 17, 18, 19]


def test_ch05x_p3_sm80_c_tv_bijective_and_size():
    C = L("((4,8),(2,2)):((32,1),(16,8))")
    assert C.size() == 128
    assert C.cosize() == 128
    assert sorted(C.image()) == list(range(128))


def test_ch05x_p3_sm80_c_lane_offsets_and_cells():
    C = L("((4,8),(2,2)):((32,1),(16,8))")
    expect = {
        0: ([0, 16, 8, 24], [(0, 0), (0, 1), (8, 0), (8, 1)]),
        1: ([32, 48, 40, 56], [(0, 2), (0, 3), (8, 2), (8, 3)]),
        2: ([64, 80, 72, 88], [(0, 4), (0, 5), (8, 4), (8, 5)]),
        3: ([96, 112, 104, 120], [(0, 6), (0, 7), (8, 6), (8, 7)]),
        4: ([1, 17, 9, 25], [(1, 0), (1, 1), (9, 0), (9, 1)]),
        5: ([33, 49, 41, 57], [(1, 2), (1, 3), (9, 2), (9, 3)]),
        8: ([2, 18, 10, 26], [(2, 0), (2, 1), (10, 0), (10, 1)]),
        31: ([103, 119, 111, 127], [(7, 6), (7, 7), (15, 6), (15, 7)]),
    }
    for lane, (offs, cells) in expect.items():
        got = [C((lane, v)) for v in range(4)]
        assert got == offs, lane
        assert [(o % 16, o // 16) for o in got] == cells, lane


def test_ch05x_p3_sm80_c_base_formula():
    C = L("((4,8),(2,2)):((32,1),(16,8))")
    for lane in range(32):
        base = 32 * (lane % 4) + lane // 4
        assert C((lane, 0)) == base
        assert C((lane, 1)) == base + 16
        assert C((lane, 2)) == base + 8
        assert C((lane, 3)) == base + 24


def test_ch05x_p3_sm80_a_tv_lane0_and_bijective():
    A16 = L("((4,8),(2,2,2)):((32,1),(16,8,128))")
    assert A16.size() == 256
    assert sorted(A16.image()) == list(range(256))
    cells = [(A16((0, v)) % 16, A16((0, v)) // 16) for v in range(8)]
    assert cells == [(0, 0), (0, 1), (8, 0), (8, 1), (0, 8), (0, 9), (8, 8), (8, 9)]


def test_ch05x_p3_dsl_cosize_43_by_hand():
    A = L("(6,2):(8,2)")
    assert cosize(A) == 43
    assert 1 + 5 * 8 + 1 * 2 == 43
    assert A.size() == 12


def test_ch05x_p3_cpp_and_dsl_expected_strings():
    A, B = L("(6,2):(8,2)"), L("(4,3):(3,1)")
    assert repr(composition(A, B)) == "((2,2),3):((24,2),8)"
    assert repr(composition(L("20:2"), L("(5,4):(4,1)"))) == "(5,4):(8,2)"
    assert repr(coalesce(L("(2,(1,6)):(1,(6,2))"))) == "12:1"


def test_ch05x_p3_pitfall_transpose_views():
    A1 = L("(4,8):(8,1)")
    A2 = L("(8,4):(1,8)")
    assert A1((1, 0)) == 8
    assert A2((1, 0)) == 1
    assert A2((0, 1)) == 8
    assert all(A1((i, j)) == A2((j, i)) for i in range(4) for j in range(8))


def test_ch05x_p3_pitfall_same_function_different_form():
    a = L("(5,1):(16,4)")
    b = L("5:16")
    assert same_function(a, b)
    assert a != b
    assert [a((i, 0)) for i in range(5)] == [0, 16, 32, 48, 64]
    assert [b(i) for i in range(5)] == [0, 16, 32, 48, 64]


def test_ch05x_p3_pitfall_broadcast_collisions():
    B = L("(4,8):(0,1)")
    assert B.size() == 32
    assert len(set(B.image())) == 8


def test_ch05x_p3_pitfall_boundary_tiles():
    assert ceil_div(1000, 128) == 8
    assert 8 * 128 == 1024
    assert 8 * 128 - 1000 == 24
    last_tile = list(range(7 * 128, 8 * 128))
    valid = [r for r in last_tile if r < 1000]
    assert len(valid) == 104
    assert valid[0] == 896 and valid[-1] == 999


def test_ch05x_p3_pitfall_coalesce_drops_rank():
    lay = L("(2,(1,6)):(1,(6,2))")
    assert rank(lay.shape) == 2
    c = coalesce(lay)
    assert rank(c.shape) == 1
    assert repr(c) == "12:1"

# ---- part 4
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labs"))

import ch05_cute_layout_cpu as o  # noqa: E402

def test_ch05x_p4_drill1_colex_offsets():
    a = o.L("(2,4):(4,1)")
    assert [o.idx2crd(i, a.shape) for i in range(8)] == [
        (0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
    assert [a(i) for i in range(8)] == [0, 4, 1, 5, 2, 6, 3, 7]
    assert a((1, 2)) == 6
    assert o.size(a) == 8
    assert o.cosize(a) == 8
    assert o.coalesce(a) == o.L("(2,4):(4,1)")

def test_ch05x_p4_drill2_compose_doubles_strides():
    b = o.L("(2,4):(4,1)")
    a = o.L("8:2")
    r = o.composition(a, b)
    assert repr(r) == "(2,4):(8,2)"
    assert [r(i) for i in range(8)] == [0, 8, 2, 10, 4, 12, 6, 14]
    assert [a(b(i)) for i in range(8)] == [0, 8, 2, 10, 4, 12, 6, 14]
    assert o.cosize(r) == 15

def test_ch05x_p4_drill3_divide_fp32_row_by_vectors():
    d = o.logical_divide(o.L("128:1"), o.L("4:1"))
    assert repr(d) == "(4,32):(1,4)"
    assert o.size(d) == 128
    assert o.cosize(d) == 128
    assert [d(i) for i in range(12)] == list(range(12))
    assert d((0, 1)) == 4
    assert d((2, 5)) == 22
    assert d((3, 31)) == 127

def test_ch05x_p4_hand_task_a_bit_reversal():
    a = o.L("(2,(2,2)):(4,(2,1))")
    assert [a(i) for i in range(8)] == [0, 4, 2, 6, 1, 5, 3, 7]

def test_ch05x_p4_hand_task_b_self_composition():
    x = o.L("(4,8):(8,1)")
    assert repr(o.composition(x, x)) == "(4,(4,2)):(2,(8,1))"

def test_ch05x_p4_hand_task_c_divide_24_by_8():
    assert repr(o.logical_divide(o.L("24:3"), o.L("8:3"))) == "(8,3):(9,3)"

def test_ch05x_p4_quiz5_complement_covers_once():
    a = o.L("4:2")
    r = o.complement(a, 24)
    assert repr(r) == "(2,3):(1,8)"
    assert sorted(o.make_layout(a, r).image()) == list(range(24))

def test_ch05x_p4_quiz6_tv_lane5_v0():
    tv = o.L("((4,8),(2,2)):((32,1),(16,8))")
    assert tv(((1, 1), (0, 0))) == 33
    assert 33 % 16 == 1 and 33 // 16 == 2

# ---- part 5
"""ch05 extra practice tests (p5 part).

Every expected value is a literal written in the practice problem text.
The layouts come from the CPU oracle in the book labs folder.
Run from the book root: python3 -m pytest -q exercises/test_practice_ch05_extra.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labs"))

from ch05_cute_layout_cpu import (  # noqa: E402
    Layout, complement, composition, coalesce, cosize, crd2idx, idx2crd,
    logical_divide, size,
)


def image(layout):
    """Offsets for i = 0 .. size-1 in colex order."""
    return [layout(i) for i in range(size(layout))]


# ------------------------------------------------ practice-p1: 2x4 drill, holes
def test_ch05x_p5_drill1_size_cosize():
    d = Layout((2, 4), (1, 4))
    assert size(d) == 8
    assert cosize(d) == 14


def test_ch05x_p5_drill1_holes():
    d = Layout((2, 4), (1, 4))
    holes = sorted(set(range(cosize(d))) - set(image(d)))
    assert holes == [2, 3, 6, 7, 10, 11]


def test_ch05x_p5_drill1_offset_and_colex():
    d = Layout((2, 4), (1, 4))
    assert crd2idx((1, 2), (2, 4), (1, 4)) == 9
    assert idx2crd(5, (2, 4)) == (1, 2)
    assert d(5) == 9


# ------------------------------------------------ practice-p2: 2x4 drill, coalesce
def test_ch05x_p5_drill2_coalesce():
    d = Layout((2, 4), (1, 2))
    c = coalesce(d)
    assert (c.shape, c.stride) == (8, 1)
    assert cosize(d) == 8
    assert image(d) == list(range(8))


def test_ch05x_p5_drill2_index6():
    d = Layout((2, 4), (1, 2))
    assert idx2crd(6, (2, 4)) == (0, 3)
    assert d(6) == 6


# ------------------------------------------------ practice-p3: mixed operations
def test_ch05x_p5_mixed_coalesce():
    a = Layout((4, 2), (1, 4))
    c = coalesce(a)
    assert (c.shape, c.stride) == (8, 1)


def test_ch05x_p5_mixed_composition():
    a = Layout((4, 2), (1, 4))
    b = Layout(2, 4)
    r = composition(a, b)
    assert (r.shape, r.stride) == (2, 4)
    assert image(r) == [0, 4]
    assert [a(b(i)) for i in range(2)] == [0, 4]


def test_ch05x_p5_mixed_complement():
    c = complement(Layout(4, 1), 8)
    assert (c.shape, c.stride) == (2, 4)
    assert image(c) == [0, 4]


def test_ch05x_p5_mixed_divide():
    d = logical_divide(Layout(8, 1), Layout(4, 1))
    assert (d.shape, d.stride) == ((4, 2), (1, 4))
    assert image(d) == list(range(8))


# ------------------------------------------------ practice-p6: wrong stride tile
def test_ch05x_p5_bug_offsets_and_holes():
    bug = Layout((4, 8), (8, 1))
    assert size(bug) == 32
    assert cosize(bug) == 32
    assert [bug(i) for i in range(4)] == [0, 8, 16, 24]
    assert [bug(i) for i in range(4, 8)] == [1, 9, 17, 25]


def test_ch05x_p5_bug_coalesce_unchanged():
    bug = Layout((4, 8), (8, 1))
    c = coalesce(bug)
    assert (c.shape, c.stride) == ((4, 8), (8, 1))


def test_ch05x_p5_bug_fixed_layout():
    fix = Layout((4, 8), (1, 4))
    c = coalesce(fix)
    assert (c.shape, c.stride) == (32, 1)
    assert [fix(i) for i in range(4)] == [0, 1, 2, 3]
    assert [fix(i) for i in range(4, 8)] == [4, 5, 6, 7]


# ------------------------------------------------ practice-p8: TV layout reading
SM80_C_TV = Layout(((4, 8), (2, 2)), ((32, 1), (16, 8)))   # (lane, value) -> m + 16n


def test_ch05x_p5_tv_owner_of_cell():
    cell = 5 + 16 * 3                       # C[m=5][n=3]
    owners = [i for i in range(size(SM80_C_TV)) if SM80_C_TV(i) == cell]
    assert len(owners) == 1
    idx = owners[0]
    assert (idx % 32, idx // 32) == (21, 1)  # lane 21, value index 1


def test_ch05x_p5_tv_lane_offsets():
    assert [SM80_C_TV(0 + 32 * v) for v in range(4)] == [0, 16, 8, 24]
    assert [SM80_C_TV(1 + 32 * v) for v in range(4)] == [32, 48, 40, 56]


def test_ch05x_p5_tv_is_exact_cover():
    cells = [SM80_C_TV(i) for i in range(size(SM80_C_TV))]
    assert sorted(cells) == list(range(128))
    assert cosize(SM80_C_TV) == 128


def test_ch05x_p5_tv_lane21_coordinate():
    lane, value = 21, 1
    assert (lane % 4, lane // 4) == (1, 5)   # thread mode (4,8) read in colex
    assert SM80_C_TV(lane + 32 * value) == 53
    assert (53 % 16, 53 // 16) == (5, 3)


# ------------------------------------------------ practice-p13: design choice
def _chunk_group(ld, k):
    """16 B chunk index (mod 8) that thread k reads: column k, rows 0..7, 2 B per fp16 element."""
    lay = Layout((64, 32), (1, ld))
    byte_addr = 2 * lay((0, k))            # first element of column k, rows 0..7
    return (byte_addr // 16) % 8


def test_ch05x_p5_design_groups():
    assert [_chunk_group(64, k) for k in range(8)] == [0] * 8
    assert [_chunk_group(72, k) for k in range(8)] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert [_chunk_group(80, k) for k in range(8)] == [0, 2, 4, 6, 0, 2, 4, 6]


def test_ch05x_p5_design_storage():
    for ld, cs, bytes_, waste in ((64, 2048, 4096, 0), (72, 2296, 4592, 496), (80, 2544, 5088, 992)):
        lay = Layout((64, 32), (1, ld))
        assert cosize(lay) == cs
        assert 2 * cosize(lay) == bytes_
        assert 2 * cosize(lay) - 2 * size(lay) == waste
    assert 4 * 4592 == 18368
    assert round(100 * 496 / 4096, 4) == 12.1094


# ------------------------------------------------ cross-checks of the KO practice numbers
def test_ch05x_p5_ko1_padded_tile():
    tile = Layout((128, 32), (1, 136))
    assert (size(tile), cosize(tile)) == (4096, 4344)
    assert cosize(tile) * 2 == 8688
    assert tile((100, 5)) == 780
    assert idx2crd(700, (128, 32)) == (60, 5)
    assert tile(700) == 740
    assert coalesce(Layout((128, 32), (1, 128))).shape == 4096


def test_ch05x_p5_ko5_divide_out_of_range():
    d = logical_divide(Layout(1000, 1), Layout(128, 1))
    assert (d.shape, d.stride) == ((128, 8), (1, 128))
    assert size(d) == 1024
    assert sum(1 for o in image(d) if o >= 1000) == 24


def test_ch05x_p5_ko7_silent_scan():
    a = Layout((4, 6), (6, 1))
    domain = 24
    raised, ok, silent = [], [], []
    for d in (1, 2, 3, 4, 6):
        for s in range(1, domain + 1):
            if (s - 1) * d >= domain:
                break
            try:
                r = composition(a, Layout(s, d))
            except AssertionError:
                raised.append((s, d))
                continue
            good = all(r(i) == a(d * i) for i in range(s))
            (ok if good else silent).append((s, d))
    assert (len(raised), len(ok), len(silent)) == (27, 24, 3)
    assert silent == [(4, 3), (6, 3), (8, 3)]
    assert (3, 3) in raised


def test_ch05x_p5_tv_lane21_all_values():
    lane = 21
    offs = [SM80_C_TV(lane + 32 * v) for v in range(4)]
    assert offs == [37, 53, 45, 61]
    assert [(o % 16, o // 16) for o in offs] == [(5, 2), (5, 3), (13, 2), (13, 3)]


def test_ch05x_p5_design_four_stage_share():
    assert 4 * 4592 == 18368
    assert 228 * 1024 == 233472
    assert round(100 * 18368 / 233472, 2) == 7.87
