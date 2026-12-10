"""Tests for the chapter 6 practice problems 1, 2, 3 and 11 (the extra set). Run: `python -m pytest -q exercises/test_practice_ch06_extra.py` from the book root.

The expected values are the numbers written in the chapter's practice solutions, entered as literals.
The functions come from exercises/solutions/practice_ch06.py. The problem text is in exercises/problems/ex06_extra_practice.md.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch06 as p  # noqa: E402


# ---------------------------------------------------------------- Practice 1: bank from the address bits
def test_practice_ch06_extra_p1_banks_of_six_addresses():
    addrs = [0, 4, 36, 128, 300, 516]
    assert [p.bank_of(a) for a in addrs] == [0, 1, 9, 0, 11, 1]
    assert [a // 4 for a in addrs] == [0, 1, 9, 32, 75, 129]          # word numbers


def test_practice_ch06_extra_p1_conflict_degree_is_two():
    addrs = [0, 4, 36, 128, 300, 516]
    assert p.phase_ways(addrs) == 2                                    # bank 0 has words 0 and 32, bank 1 has words 1 and 129
    assert p.warp_wavefronts(addrs) == 2


def test_practice_ch06_extra_p1_bits_6_to_2_of_300():
    assert p.bank_bits(300) == 11 and p.bank_of(300) == 11
    assert (300 >> 6) & 1 == 0 and (300 >> 5) & 1 == 1 and (300 >> 4) & 1 == 0 and (300 >> 3) & 1 == 1 and (300 >> 2) & 1 == 1
    assert (300 & 3) == 0                                              # bits 1 and 0 give the byte inside one word


# ---------------------------------------------------------------- Practice 2: a 4-bank toy tile
def test_practice_ch06_extra_p2_banks_by_pitch():
    assert p.toy_banks(4) == [1, 1, 1, 1]                              # pitch 4: all lanes in bank 1
    assert p.toy_banks(5) == [1, 2, 3, 0]                              # pitch 5: four different banks
    assert p.toy_banks(6) == [1, 3, 1, 3]                              # pitch 6: banks 1 and 3 repeat


def test_practice_ch06_extra_p2_conflict_degree_and_gcd_rule():
    assert [p.toy_ways(pitch) for pitch in (4, 5, 6)] == [4, 1, 2]
    assert [math.gcd(pitch, 4) for pitch in (4, 5, 6)] == [4, 1, 2]     # the rule: degree = gcd(pitch, 4)


# ---------------------------------------------------------------- Practice 3: paper swizzle make_swizzle(1, 1, 2)
def test_practice_ch06_extra_p3_column_zero_before_and_after():
    assert p.toy_swizzle(8) == 10 and p.toy_swizzle(0) == 0
    before = [p.bank_group_of(o) for o in (0, 8)]
    after = [p.bank_group_of(p.toy_swizzle(o)) for o in (0, 8)]
    assert before == [0, 0] and after == [0, 1]                        # 2-way before, 1-way after


def test_practice_ch06_extra_p3_row_one_stays_conflict_free():
    row1 = [8, 10, 12, 14]
    assert [p.toy_swizzle(o) for o in row1] == [10, 8, 14, 12]
    groups = [p.bank_group_of(p.toy_swizzle(o)) for o in row1]
    assert groups == [1, 0, 3, 2] and len(set(groups)) == 4


def test_practice_ch06_extra_p3_column_one_and_others_are_one_way():
    for k in range(4):
        after = [p.bank_group_of(p.toy_swizzle(o)) for o in (2 * k, 8 + 2 * k)]
        assert len(set(after)) == 2, k                                  # the two rows use different groups for every k
    before_k1 = [p.bank_group_of(o) for o in (2, 10)]
    after_k1 = [p.bank_group_of(p.toy_swizzle(o)) for o in (2, 10)]
    assert before_k1 == [1, 1] and after_k1 == [1, 0]


# ---------------------------------------------------------------- Practice 11: row-major and column-major with one swizzle
COORDS = [(1, 0), (3, 2), (5, 18), (7, 63)]


def test_practice_ch06_extra_p11_row_major():
    before = [p.row_major_offset(r, c) for r, c in COORDS]
    after = [p.compose_swizzle(o) for o in before]
    assert before == [64, 194, 338, 511]
    assert after == [72, 218, 378, 455]
    assert [(o >> 6) & 7 for o in before] == [1, 3, 5, 7]              # the key is the row number mod 8


def test_practice_ch06_extra_p11_column_major():
    before = [p.col_major_offset(r, c) for r, c in COORDS]
    after = [p.compose_swizzle(o) for o in before]
    assert before == [1, 19, 149, 511]
    assert after == [1, 19, 133, 455]
    assert [(o >> 6) & 7 for o in before] == [0, 0, 2, 7]              # the key comes from the column bits here


def test_practice_ch06_extra_p11_layout_first_then_swizzle():
    # The swizzle takes an offset, so the layout gives the offset first. Then the swizzle runs on that offset.
    assert p.compose_swizzle(p.row_major_offset(3, 2)) == 218


# ---------------------------------------------------------------- Worked numbers of sections 2, 4 and 8 (pinned by arithmetic)
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def test_practice_ch06_extra_sec2_stride_gives_gcd_way_conflicts():
    # 4 B accesses at element stride s: 32 / gcd(s, 32) distinct banks, gcd(s, 32)-way conflict
    for s in (1, 2, 4, 8, 16, 32, 3, 6, 12, 24):
        g = _gcd(s, 32)
        banks = len({(t * s) % 32 for t in range(32)})
        assert banks == 32 // g
        assert g == 32 // banks


def test_practice_ch06_extra_sec4_lane13_of_ldmatrix_is_bank_0():
    # fp16 element offset of lane 13 in the 8 x 8 matrix block: 13 * 64 = 832 elements = 1,664 B
    offset_elems = 13 * 64
    assert offset_elems == 832 and offset_elems * 2 == 1664
    assert (offset_elems * 2 // 4) % 32 == 0                          # bank 0 (416 mod 32 = 0)


def test_practice_ch06_extra_sec8_swizzle_3_3_3_moves_338_to_378():
    # make_swizzle(3, 3, 3) on fp16 element offsets: bits 6..8 (yyy) are XORed into bits 3..5 (zzz)
    off = 338                                                          # row 5, column 18
    yyy = (off >> 6) & 0b111
    assert yyy == 5
    new = off ^ (yyy << 3)
    assert new == 378 and (new >> 3) & 0b111 == 7                     # row 5, column 58 after the XOR
    assert new // 64 == 5 and new % 64 == 58


def test_practice_ch06_extra_sec8_64b_mode_mask_and_hole_bit():
    mask = 0x00F | 0x030 | 0x180                                       # low 10 bits touched by the 64B mode
    assert mask == 0x1BF and bin(mask) == "0b110111111"
    assert (mask >> 6) & 1 == 0                                        # bit 6 is a hole: it is never read or written
    assert 1 << 6 == 0x40 and (mask & 0x40) == 0


def test_practice_ch06_extra_sec8_tma_span_and_chunks_by_mode():
    spans = {"32B": 32, "64B": 64, "128B": 128}
    chunks = {"32B": 2, "64B": 4, "128B": 8}
    for mode in spans:
        assert spans[mode] // 16 == chunks[mode]                       # 16 B chunks in each span
