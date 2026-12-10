"""Tests for the chapter 6 practice problems 4 to 10. Run: `python -m pytest -q exercises/test_practice_ch06.py` from the book root or from the exercises folder.

Practice 1 to 3 and 11 are tested in test_practice_ch06_extra.py.
The expected values are the numbers written in the chapter's practice solutions, entered as literals.
The bank and phase model is address arithmetic.
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch06 as p  # noqa: E402


# ---------------------------------------------------------------- Practice 4
def test_practice_ch06_p4_profile_numbers():
    # B300 plain unswizzled transpose counters (Chapter 6 Practice 4): ideal = actual - excess = 524,288 requests.
    assert 16_902_669 - 16_378_381 == 524_288 == 4096 * 4096 // 32
    assert p.avg_ways(524_288, 16_902_669) == pytest.approx(32.24, abs=0.01)
    assert p.excessive_wavefronts(16_902_669, 524_288) == 16_378_381
    assert round(100 * 16_378_381 / 16_902_669, 1) == 96.9
    assert 31 / 32 == pytest.approx(0.969, abs=0.001)            # second method: 31 extra of 32 wavefronts


def test_practice_ch06_p4_strides_with_8way():
    assert p.strides_with_ways(8) == [8, 24, 40, 56]
    assert p.strides_with_ways(32) == [32, 64]
    assert p.phase_ways([4 * 8 * t for t in range(32)]) == 8
    assert p.phase_ways([4 * 9 * t for t in range(32)]) == 1


def test_practice_ch06_p4_broadcast_and_mixed_example():
    words = [0, 0, 0, 0, 32, 64, 1, 33]
    assert p.phase_ways([4 * w for w in words]) == 3          # 3 different words in bank 0
    assert p.phase_ways([4 * w for w in [5] * 32]) == 1       # The same word is broadcast.


# ---------------------------------------------------------------- Practice 5
def test_practice_ch06_p5_ldmatrix_answers():
    assert [p.ldmatrix_answer(64, pad) for pad in (0, 1, 2, 8)] == [8, "invalid", "invalid", 1]
    assert p.min_pad_elems(64) == 8
    assert p.min_pad_elems(32) == 8 and p.min_pad_elems(128) == 8


def test_practice_ch06_p5_stage_budget():
    plain, padded = p.stage_bytes(2, 128, 64), p.stage_bytes(2, 128, 72)
    assert (plain, padded) == (32_768, 36_864)
    assert padded - plain == 4_096 and 4_096 / 32_768 == 0.125
    cap = 227 * 1024
    assert cap == 232_448
    assert (p.max_stages(cap, plain), p.max_stages(cap, padded)) == (7, 6)
    assert (7 * plain, 6 * padded, cap - 7 * plain, cap - 6 * padded) == (229_376, 221_184, 3_072, 11_264)


def test_practice_ch06_p5_pad_must_be_odd_chunks():
    # Counting the pitch in 16-byte chunks, the pitch must be odd for 1-way access: pad 8 gives 9 chunks, pad 16 gives 10 chunks, pad 24 gives 11 chunks.
    assert [p.ldmatrix_ways_padded(64, pad) for pad in (8, 16, 24)] == [1, 2, 1]
    assert [(r * 160 // 16) % 8 for r in range(8)] == [0, 2, 4, 6, 0, 2, 4, 6]


# ---------------------------------------------------------------- Practice 6
def test_practice_ch06_p6_hand_swizzle_example():
    assert 13 * 128 + 5 * 16 == 1744
    assert p.tma128_phys(0, 13, 5) == 1664              # chunk 5 XOR (13 mod 8 = 5) = 0
    assert p.tma128_phys(1024, 9, 0) == 2192            # 1024 + 1168
    assert p.tma128_phys(0, 9, 0) == 1168


def test_practice_ch06_p6_alignment_mismatch():
    assert [p.mismatch_count(b) for b in (0, 1024, 2048)] == [0, 0, 0]
    assert [p.mismatch_count(b) for b in (128, 256, 512)] == [64, 64, 64]
    assert (p.reader_phys(128, 0, 0), p.tma128_phys(128, 0, 0)) == (128, 144)


# ---------------------------------------------------------------- Practice 7
def test_practice_ch06_p7_tile_wavefronts():
    assert p.transpose_tile_wavefronts("plain") == dict(write=32, read=1024, total=1056)
    assert p.transpose_tile_wavefronts("padded") == dict(write=32, read=32, total=64)
    assert p.transpose_tile_wavefronts("swizzle") == dict(write=32, read=32, total=64)


def test_practice_ch06_p7_time_model_b300():
    tiles = (8192 // 32) ** 2
    assert tiles == 65_536
    assert 1056 * tiles == 69_206_016
    assert p.B300_SMS == 148 and p.B300_MAX_CLOCK_GHZ == 2.032
    assert p.smem_time_us(1056, tiles) == pytest.approx(230.12, abs=0.01)
    assert p.smem_time_us(64, tiles) == pytest.approx(13.95, abs=0.01)
    assert p.transpose_hbm_us(8192) == pytest.approx(79.88, abs=0.01)                       # measured 6720.7 GB/s
    assert p.transpose_hbm_us(8192, bw_tbs=p.B300_HBM_VENDOR_TBS) == pytest.approx(67.11, abs=0.01)
    assert p.smem_time_us(1056, tiles) / p.transpose_hbm_us(8192) == pytest.approx(2.88, abs=0.01)


# ---------------------------------------------------------------- Practice 8
def test_practice_ch06_p8_buggy_swizzles():
    ok = p.swizzle_report(p.swz_correct)
    assert ok == dict(in_range=True, bijection=True, involution=True)
    a = p.swizzle_report(p.swz_bug_shift_left)
    assert a == dict(in_range=False, bijection=False, involution=True)
    assert (p.swz_bug_shift_left(64), p.swz_bug_shift_left(448)) == (576, 4032)
    assert p.swizzle_report(p.swz_bug_mask) == dict(in_range=True, bijection=True, involution=True)
    assert p.swizzle_report(p.swz_bug_units, 1024) == dict(in_range=True, bijection=True, involution=True)


def test_practice_ch06_p8_conflicts_remain():
    assert p.fp16_ldmatrix_ways(p.swz_correct) == 1
    assert p.fp16_ldmatrix_ways(p.swz_bug_shift_left) == 8
    assert p.fp16_ldmatrix_ways(p.swz_bug_mask) == 8
    assert p.fp16_ldmatrix_ways(p.swz_bug_units, byte_units=True) == 2
    assert [p.fp16_ldmatrix_ways(p.swz_bug_units, True, k) for k in range(8)] == [2] * 8


def test_practice_ch06_p8_units_bug_breaks_16B_alignment():
    # make_swizzle(3, 3, 3) on a byte address: in chunks 4 to 7, bit 3 flips, so the row address starts at 8 bytes, not 16-byte aligned.
    assert [p.swz_bug_units(2 * (r * 64 + 4 * 8)) % 16 for r in range(8)] == [8] * 8
    assert [(p.swz_bug_units(128 * r) // 16) % 8 for r in range(8)] == [0, 1, 2, 3, 0, 1, 2, 3]


# ---------------------------------------------------------------- Practice 9
def test_practice_ch06_p9_derive_bms():
    assert p.derive_swizzle(2) == (3, 3, 3)
    assert p.derive_swizzle(4) == (3, 2, 3)
    assert p.derive_swizzle(1) == (3, 4, 3)


def test_practice_ch06_p9_derived_are_conflict_free():
    for eb in (1, 2, 4):
        B, M, S = p.derive_swizzle(eb)
        assert [p.vector_phase_ways(eb, B, M, S, k) for k in range(8)] == [1] * 8
        assert [p.vector_phase_ways(eb, 0, 0, 0, k) for k in range(8)] == [8] * 8


def test_practice_ch06_p9_int8_copy_bug():
    assert [p.vector_phase_ways(1, 3, 3, 3, k) for k in range(8)] == [2] * 8
    assert [p.vector_phase_ways(1, 3, 4, 3, k) for k in range(8)] == [1] * 8


# ---------------------------------------------------------------- Practice 10
def test_practice_ch06_p10_x4_lane_offsets():
    offs = p.ldsm_x4_offsets(0)
    assert offs[13] == 832                                  # lane 13: matrix 1, row 13, so 13 x 64
    assert p.ldsm_x4_offsets(16)[16] == 24                  # lane 16: matrix 2, row 0, column k0 + 8 = 24
    sw = lambda o: p.swizzle(o, 3, 3, 3)  # noqa: E731
    assert p.ldsm_x4_offsets(0, sw=sw)[8:16] == [512, 584, 656, 728, 800, 872, 944, 1016]


def test_practice_ch06_p10_x4_wavefronts():
    sw = lambda o: p.swizzle(o, 3, 3, 3)  # noqa: E731
    for k0 in (0, 16, 32, 48):
        assert p.x4_wavefronts(k0) == 32
        assert p.x4_wavefronts(k0, sw=sw) == 4
        assert p.x4_wavefronts(k0, 72) == 4


def test_practice_ch06_p10_cuda_swizzle_line_matches_model():
    # The one-line XOR formula (off ^= (off & 0x1C0) >> 3) equals CuTe Python make_swizzle(3, 3, 3).
    assert all((o ^ ((o & 0x1C0) >> 3)) == p.swizzle(o, 3, 3, 3) for o in range(4096))
    assert p.swizzle(832, 3, 3, 3) == 872


def test_practice_ch06_chapter_worked_numbers():
    # Hand-worked numbers added to the chapter text (sections 1, 7, 8 and 9).
    assert p.bank_of(300) == 11 and 300 // 128 == 2
    assert [p.swizzle(32 * r + 5, 5, 0, 5) % 32 for r in (1, 4)] == [4, 1]          # make_swizzle(5, 0, 5), the table in section 3
    assert [p.phase_ways([4 * p.swizzle(64 * r + c, 5, 0, 5) for r in range(32)]) for c in (0, 5, 40)] == [2, 2, 2]
    assert [p.phase_ways([4 * p.swizzle(64 * r + c, 5, 0, 6) for r in range(32)]) for c in (0, 5, 40)] == [1, 1, 1]
    assert p.swizzle(65, 5, 0, 6) == 64
    assert [(p.swizzle(128 * r, 3, 3, 3) // 8) % 8 for r in range(8)] == [0, 2, 4, 6, 0, 2, 4, 6]  # 256-byte rows
    assert (0xF | 0x70 | 0x380, 0xF | 0x30 | 0x180, (1152 // 128) % 8) == (0x3FF, 0x1BF, 1)
    assert (64 * 128 * 2, 64 * 128 * 2 // 1024) == (16_384, 16)                       # a 64 x 128 fp16 box is 16,384 bytes, which is 16 KiB.
    assert (3 + 1, 3 ^ 1) == (4, 2)                                                      # carry example


def test_practice_ch06_key_numbers_of_all_11_practices():
    # Consistency check: the key numbers of each chapter practice, entered as literals, against the module.
    # P1: banks of six byte addresses, conflict degree, and bits 6 to 2 of 300.
    assert [p.bank_of(a) for a in (0, 4, 36, 128, 300, 516)] == [0, 1, 9, 0, 11, 1]
    assert p.phase_ways([0, 4, 36, 128, 300, 516]) == 2
    assert p.bank_bits(300) == 11
    # P2: 4-bank toy tile, banks of the 4 lanes and conflict degree for pitch 4, 5, and 6.
    assert [p.toy_banks(4), p.toy_ways(4)] == [[1, 1, 1, 1], 4]
    assert [p.toy_banks(5), p.toy_ways(5)] == [[1, 2, 3, 0], 1]
    assert [p.toy_banks(6), p.toy_ways(6)] == [[1, 3, 1, 3], 2]
    assert [math.gcd(P, 4) for P in (4, 5, 6)] == [4, 1, 2]
    # P3: make_swizzle(1, 1, 2) on the 2 x 4 chunk tile.
    assert [p.toy_swizzle(o) for o in (0, 8)] == [0, 10]
    assert [p.bank_group_of(p.toy_swizzle(o)) for o in (8, 10, 12, 14)] == [1, 0, 3, 2]
    assert [p.bank_group_of(o) for o in (2, 10)] == [1, 1]
    assert [p.toy_swizzle(o) for o in (2, 10)] == [2, 8]
    # P4: profile numbers, stride rule, and the mixed phase.
    assert 16_902_669 - 16_378_381 == 524_288
    assert round(p.avg_ways(524_288, 16_902_669), 2) == 32.24
    assert p.excessive_wavefronts(16_902_669, 524_288) == 16_378_381
    assert round(100 * 16_378_381 / 16_902_669, 1) == 96.9
    assert p.strides_with_ways(8) == [8, 24, 40, 56]
    assert p.phase_ways([4 * w for w in (0, 0, 0, 0, 32, 64, 1, 33)]) == 3
    # P5: ldmatrix padding, stage bytes, and stage count in 227 KiB.
    assert [p.ldmatrix_answer(64, pad) for pad in (0, 1, 2, 8)] == [8, "invalid", "invalid", 1]
    assert p.min_pad_elems(64) == 8
    assert (p.stage_bytes(2, 128, 64), p.stage_bytes(2, 128, 72)) == (32_768, 36_864)
    assert (p.max_stages(227 * 1024, 32_768), p.max_stages(227 * 1024, 36_864)) == (7, 6)
    assert (227 * 1024 - 7 * 32_768, 227 * 1024 - 6 * 36_864) == (3_072, 11_264)
    # P6: TMA 128B swizzle addresses and the alignment mismatch.
    assert (p.tma128_phys(0, 13, 5), 13 * 128 + 5 * 16) == (1664, 1744)
    assert p.tma128_phys(1024, 9, 0) == 2192
    assert [p.mismatch_count(b) for b in (0, 1024, 2048, 128, 256, 512)] == [0, 0, 0, 64, 64, 64]
    assert (p.reader_phys(128, 0, 0), p.tma128_phys(128, 0, 0)) == (128, 144)
    # P7: wavefronts per tile, tile count, and the three times in us.
    assert [p.transpose_tile_wavefronts(m)["total"] for m in ("plain", "padded", "swizzle")] == [1056, 64, 64]
    assert (8192 // 32) ** 2 == 65_536 and 1056 * 65_536 == 69_206_016
    assert round(p.smem_time_us(1056, 65_536), 2) == 230.12
    assert round(p.smem_time_us(64, 65_536), 2) == 13.95
    assert round(p.transpose_hbm_us(8192), 2) == 79.88
    assert round(p.transpose_hbm_us(8192, bw_tbs=p.B300_HBM_VENDOR_TBS), 2) == 67.11
    assert round(p.smem_time_us(1056, 65_536) / p.transpose_hbm_us(8192), 2) == 2.88
    # P8: correct and buggy swizzles.
    assert (p.swz_bug_shift_left(64), p.swz_bug_shift_left(448)) == (576, 4032)
    assert [p.fp16_ldmatrix_ways(f, bu) for f, bu in ((p.swz_correct, False), (p.swz_bug_shift_left, False),
                                                      (p.swz_bug_mask, False), (p.swz_bug_units, True))] == [1, 8, 8, 2]
    # P9: derived (B, M, S) for fp16, fp32, and int8, and the copied fp16 formula on int8.
    assert [p.derive_swizzle(eb) for eb in (2, 4, 1)] == [(3, 3, 3), (3, 2, 3), (3, 4, 3)]
    assert [p.vector_phase_ways(1, 3, 3, 3, k) for k in range(8)] == [2] * 8
    # P10: ldmatrix.x4 lane offsets, swizzled offsets, and wavefront counts.
    assert (p.ldsm_x4_offsets(0)[13], p.ldsm_x4_offsets(16)[16]) == (832, 24)
    sw = lambda o: p.swizzle(o, 3, 3, 3)  # noqa: E731
    assert p.ldsm_x4_offsets(0, sw=sw)[8:16] == [512, 584, 656, 728, 800, 872, 944, 1016]
    assert [(p.x4_wavefronts(k), p.x4_wavefronts(k, sw=sw), p.x4_wavefronts(k, 72)) for k in (0, 16, 32, 48)] == [(32, 4, 4)] * 4
    # P11: row-major and column-major offsets, then the swizzle, for (1,0), (3,2), (5,18), and (7,63).
    coords = ((1, 0), (3, 2), (5, 18), (7, 63))
    assert [p.row_major_offset(r, c) for r, c in coords] == [64, 194, 338, 511]
    assert [p.compose_swizzle(p.row_major_offset(r, c)) for r, c in coords] == [72, 218, 378, 455]
    assert [p.col_major_offset(r, c) for r, c in coords] == [1, 19, 149, 511]
    assert [p.compose_swizzle(p.col_major_offset(r, c)) for r, c in coords] == [1, 19, 133, 455]
