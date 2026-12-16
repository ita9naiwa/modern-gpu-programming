"""Tests for the Chapter 3 (`ch02` semantic ID) practice problems. Run: `python -m pytest -q exercises/test_practice_ch02.py` from the book root or from the exercises folder.

The expected values are the hand-worked values written in the chapter's practice solutions, entered as literals.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch02 as p  # noqa: E402


# ---------------------------------------------------------------- Problem 1
def test_practice_ch02_column_vs_row():
    r = p.column_vs_row_read(4096)
    assert r["col_sectors"] == 32 and r["col_eff"] == pytest.approx(0.125)
    assert r["row_sectors"] == 4 and r["row_eff"] == pytest.approx(1.0)


def test_practice_ch02_channel_extract_traffic():
    r = p.channel_extract_traffic(4096, 4096, 64)
    assert (r["pixels"], r["warps"], r["rd_sectors"]) == (16_777_216, 524_288, 32)
    assert r["read_bytes"] == 536_870_912
    assert r["moved_bytes"] == 603_979_776 and r["fixed_bytes"] == 134_217_728
    assert r["time_us"] == pytest.approx(75.497, abs=1e-3)      # 603,979,776 B / 8e12 B/s
    assert r["fixed_us"] == pytest.approx(16.777, abs=1e-3)     # 134,217,728 B / 8e12 B/s
    assert r["speedup"] == pytest.approx(4.5)
    assert p.ideal_time_us(603979776, 6.2217) == pytest.approx(97.076, abs=1e-3)   # measured copy rate
    assert p.ideal_time_us(4096 * 4096 * 4) == pytest.approx(8.389, abs=1e-3)


# ---------------------------------------------------------------- Problem 2
def test_practice_ch02_pitch_unaligned_rows():
    r = p.row_start_sector_stats(1001, rows=1001)
    assert r["first_chunk_sectors"][:9] == [4, 5, 5, 5, 5, 5, 5, 5, 4]
    assert r["frac_5"] == pytest.approx(875 / 1001)              # rows 1 to 7 of each group of 8 give 5 sectors
    assert r["full_avg"] == pytest.approx(4.874, abs=1e-3)       # full requests only (period average is 39 / 8 = 4.875)
    assert (r["total_sectors"], r["requests"]) == (153251, 32032)
    assert r["avg_sectors"] == pytest.approx(4.784, abs=1e-3)    # tail requests included
    assert r["avg_eff"] == pytest.approx(0.8173, abs=1e-4)       # 4,008,004 useful B / 4,904,032 moved B


def test_practice_ch02_pitch_padded():
    pitch = p.round_up(1001 * 4, 128)
    assert pitch == 4096
    r = p.row_start_sector_stats(1001, pitch_bytes=pitch, rows=1001)
    assert set(r["first_chunk_sectors"]) == {4}
    assert r["full_avg"] == pytest.approx(4.0)                   # every full request uses 4 sectors: 100 % efficiency
    assert r["avg_eff"] == pytest.approx(0.9931, abs=1e-4)       # the 9-pixel tail still moves 2 sectors per row
    assert r["overhead"] == pytest.approx(0.02298, abs=1e-5)
    assert (pitch - 1001 * 4) * 1001 == 92092                    # extra bytes for 1001 rows, about 89.9 KiB
    # A row length of 1000 gives 4000 bytes, a multiple of 32, so every row start is 32-byte aligned. No padding is needed.
    c = p.row_start_sector_stats(1000, rows=1000)
    assert c["avg_sectors"] == pytest.approx(3.906, abs=1e-3) and c["avg_eff"] == pytest.approx(1.0)


# ---------------------------------------------------------------- Problem 3
def test_practice_ch02_tail_warp_report():
    r = p.tail_warp_report(1000)
    assert (r["blocks"], r["last_valid"], r["full_warps"]) == (4, 232, 7)
    assert (r["partial_warp_index"], r["partial_lanes"], r["idle_warps"]) == (7, 8, 0)
    r = p.tail_warp_report(1_000_000)
    assert (r["blocks"], r["last_valid"]) == (3907, 64)
    assert (r["full_warps"], r["partial_lanes"], r["idle_warps"]) == (2, 0, 6)


def test_practice_ch02_tail_warp_unwritten_slots():
    # n = 1000: all 8 warps have lane 0 alive, so warp_part is fully written. But the shuffle in warp 7 is undefined behavior.
    r = p.tail_warp_report(1000)
    assert r["unwritten_slots_read"] == 0 and not r["bug_free_by_luck"]
    # n = 1,000,000: warps 2 to 7 return entirely. Warp 0 reads warp_part[2..7], which are 6 slots that nobody wrote.
    r = p.tail_warp_report(1_000_000)
    assert r["unwritten_slots_read"] == 6 and not r["bug_free_by_luck"]
    # Even a multiple of 32 does not hide the bug (n = 1,000,032: the last block has 96 valid elements, which is 3 full warps, and 5 empty slots).
    r = p.tail_warp_report(1_000_032)
    assert (r["last_valid"], r["partial_lanes"], r["unwritten_slots_read"]) == (96, 0, 5)
    # Both bugs are hidden only when n % 256 == 0.
    r = p.tail_warp_report(1_048_576)
    assert r["bug_free_by_luck"] and r["unwritten_slots_read"] == 0 and r["partial_lanes"] == 0


def test_practice_ch02_zero_fill_block_sums():
    assert p.block_sums_zero_fill([1] * 1000) == [256, 256, 256, 232]
    assert sum(p.block_sums_zero_fill(list(range(1000)))) == 499500


# ---------------------------------------------------------------- Problem 4
def test_practice_ch02_vector_copy_plan():
    r = p.vector_copy_plan(3_000_000_003, in_ptr=256, out_ptr=512)
    assert r["aligned"] and r["n4"] == 750_000_000 and r["tail"] == 3
    assert r["blocks_one_per_thread"] == 2_929_688
    assert (r["grid_stride_blocks"], r["threads"], r["iters_per_thread"]) == (1184, 303_104, 2475)
    assert 2474 * 303_104 == 749_879_296 and 750_000_000 - 749_879_296 == 120_704   # threads 0 to 120,703 run one more
    assert r["moved_bytes"] == 24_000_000_024
    assert r["bound_ms"] == pytest.approx(3.000, abs=1e-3)
    assert r["est_ms"] == pytest.approx(3.750, abs=1e-3)
    assert r["int32_overflow_scalar"] is True


def test_practice_ch02_peel_plan():
    assert p.peel_plan(1_000_003, 260, 516) == {"head": 3, "n4": 250_000, "tail": 0}
    assert p.peel_plan(1_000_003, 256, 516)["head"] is None
    assert p.peel_plan(2, 260, 516) == {"head": 2, "n4": 0, "tail": 0}


def test_practice_ch02_vector_copy_misaligned_falls_back():
    r = p.vector_copy_plan(3_000_000_003, in_ptr=256, out_ptr=516)
    assert not r["aligned"] and r["n4"] == 0 and r["tail"] == 3_000_000_003
    assert p.vector_copy_plan(1_000_003, in_ptr=0, out_ptr=0)["tail"] == 3


# ---------------------------------------------------------------- Problem 5
def test_practice_ch02_aos_field_reads():
    r = p.field_read_stats(28, [0])
    assert r["instr_sectors"] == [28] and r["eff"] == pytest.approx(1 / 7)
    r = p.field_read_stats(28, [0, 4, 8])
    assert r["instr_sectors"] == [28, 28, 28] and r["union_sectors"] == 28
    assert r["useful"] == 384 and r["eff"] == pytest.approx(3 / 7)
    assert p.field_read_stats(28, range(0, 28, 4))["eff"] == pytest.approx(1.0)
    r32 = p.field_read_stats(32, [0, 4, 8])
    assert r32["union_sectors"] == 32 and r32["eff"] == pytest.approx(0.375)
    assert p.field_read_stats(16, [0])["instr_sectors"] == [16]


def test_practice_ch02_aos_kernel_pair():
    ka = p.field_read_stats(28, [0, 4, 8, 12, 16, 20])
    assert ka["union_sectors"] == 28 and ka["eff"] == pytest.approx(6 / 7)
    kb = p.field_read_stats(28, [24])
    assert kb["union_sectors"] == 28 and kb["eff"] == pytest.approx(1 / 7)
    assert p.field_read_stats(32, [0])["eff"] == pytest.approx(0.125)   # padding to 32 bytes makes it worse
    assert p.soa_read_stats(6)["union_sectors"] == 24 and p.soa_read_stats(1)["union_sectors"] == 4
    n = 2**24
    assert p.pass_traffic_bytes(n, 24) == 402_653_184
    assert p.pass_traffic_mib(n, 24) == pytest.approx(384.0)
    assert p.pass_traffic_mib(n, 4) == pytest.approx(64.0)


def test_practice_ch02_soa_and_pass_traffic():
    s = p.soa_read_stats(3)
    assert s["union_sectors"] == 12 and s["eff"] == 1.0
    n = 2**24
    assert p.pass_traffic_bytes(n, 28) == 469_762_048
    assert p.pass_traffic_mib(n, 28) == pytest.approx(448.0)
    assert p.pass_traffic_mib(n, 12) == pytest.approx(192.0)
    assert p.pass_traffic_mib(n, 28) / p.pass_traffic_mib(n, 12) == pytest.approx(7 / 3)
    assert p.ideal_time_us(p.pass_traffic_bytes(n, 28)) == pytest.approx(58.72, abs=1e-2)   # AoS, one kernel
    assert p.ideal_time_us(p.pass_traffic_bytes(n, 24)) == pytest.approx(50.33, abs=1e-2)   # SoA integrate
    assert p.ideal_time_us(p.pass_traffic_bytes(n, 4)) == pytest.approx(8.39, abs=1e-2)     # SoA mass_hist


# ---------------------------------------------------------------- Problem 6
def test_practice_ch02_warp_compact_ranks():
    pred = [0] * 32
    for lane in (1, 4, 5, 9):
        pred[lane] = 1
    r = p.warp_compact_ranks(pred)
    assert r["mask"] == 562 and r["count"] == 4 and r["leader"] == 1
    assert [r["ranks"][i] for i in (1, 4, 5, 9)] == [0, 1, 2, 3]
    assert p.warp_compact_ranks([0] * 32)["leader"] is None
    assert p.warp_compact_ranks([1] * 32)["ranks"] == list(range(32))


def test_practice_ch02_compaction_atomic_counts():
    r = p.compaction_atomic_counts(2**20, 0.25)
    assert r["warps"] == 32768 and r["per_thread"] == 262_144
    assert r["p_warp_any"] == pytest.approx(0.99990, abs=1e-5)
    assert r["per_warp"] == pytest.approx(32764.7, abs=0.1)
    assert r["ratio"] == pytest.approx(8.0, abs=0.01)


# ---------------------------------------------------------------- Problem 7
def test_practice_ch02_float_sum_order():
    x = np.full(2**24, 0.1, dtype=np.float32)
    exact = p.exact_sum(x)
    assert exact == pytest.approx(1677721.625)
    seq = p.sequential_sum_f32(x)
    assert seq == 1935089.0
    assert (seq - exact) / exact == pytest.approx(0.1534, abs=1e-4)
    assert p.tree_sum_f32(x) == exact


def test_practice_ch02_float_steps_above_2p19():
    x = np.full(2**24, 0.1, dtype=np.float32)
    # Count the totals after each addition, including the first crossing of 2^19.
    assert p.steps_at_or_above_f32(x, 2.0**19) == 11_286_409
    assert 11_286_409 / 2**24 == pytest.approx(0.6727, abs=1e-4)


def test_practice_ch02_short_step_at_2p20():
    # The spacing doubles at the boundary, so this step lands exactly on 2^20.
    x = np.float32(0.1)
    before = np.float32(2**20 - 0.0625)
    assert before + x == 2**20
    assert (before + x) - before == 0.0625
    assert 524_287.9375 + 11_286_408 * 0.125 + 0.0625 == 1_935_089.0


def test_practice_ch02_float_not_associative():
    a, b, c = np.float32(1e8), np.float32(-1e8), np.float32(1)
    assert float((a + b) + c) == 1.0
    assert float(a + (b + c)) == 0.0
    assert p.stall_point_f32(0.1) == 2097152.0


def test_practice_ch02_tail_warp_not_modelled():
    # Sizes that are not multiples of 32 are rejected, because the model does not cover a tail warp.
    with pytest.raises(ValueError, match="tail warp not modelled"):
        p.channel_extract_traffic(1001, 1, 64)
    with pytest.raises(ValueError, match="tail warp not modelled"):
        p.compaction_atomic_counts(1000 + 1, 0.25)


# ---------------------------------------------------------------- Consistency with the chapter practice section
def test_practice_ch02_shared_helpers():
    assert p.per_request_efficiency(4.784) == pytest.approx(0.836, abs=1e-3)   # 128 B / (4.784 x 32 B)
    assert p.dram_share(603979776, 97.0) == pytest.approx(0.778, abs=1e-3)     # 75.5 us / 97 us
    assert p.bytes_to_gib(12_000_000_012) == pytest.approx(11.18, abs=0.01)
    assert p.bytes_to_gib(603_979_776) == pytest.approx(0.5625)      # 576 MiB


def test_chapter_practice_key_numbers_match_module():
    """Key numbers quoted in the Chapter 3 (`ch02` semantic ID) practice section (literals) against the module output."""
    # Problem 1: 4096 x 4096 pixels, C = 64, 32 sectors per load request, 12.5 % efficiency
    r = p.channel_extract_traffic(4096, 4096, 64)
    assert r["warps"] == 524_288 and r["rd_sectors"] == 32
    assert r["read_bytes"] == 536_870_912 and r["fixed_bytes"] == 134_217_728
    assert r["moved_bytes"] == 603_979_776
    assert r["time_us"] == pytest.approx(75.5, abs=0.05)
    assert r["fixed_us"] == pytest.approx(16.78, abs=0.01)
    assert r["speedup"] == pytest.approx(4.5)
    assert p.column_vs_row_read(4096)["col_eff"] == pytest.approx(0.125)
    assert p.ideal_time_us(603979776, 6.2217) == pytest.approx(97.1, abs=0.05)
    assert p.ideal_time_us(134217728, 6.2217) == pytest.approx(21.6, abs=0.05)
    # Problem 2: W = 1001, average 4.78 sectors per request, padded pitch 4096 B, 92,092 extra B
    s = p.row_start_sector_stats(1001, rows=1001)
    assert round(s["avg_sectors"], 2) == 4.78
    assert (s["total_sectors"], s["requests"]) == (153251, 32032)
    assert round(s["avg_eff"] * 100, 1) == 81.7          # whole image with tail requests (chapter prints 83.6 %)
    assert round(p.per_request_efficiency(s["avg_sectors"]) * 100, 1) == 83.6
    assert p.round_up(1001 * 4, 128) == 4096
    assert round(p.round_up(1001 * 4, 128) / (1001 * 4) - 1, 4) == 0.0230
    assert (4096 - 4004) * 1001 == 92092
    assert round(92092 / 1024, 1) == 89.9                # KiB
    assert round(p.row_start_sector_stats(1000, rows=1000)["avg_sectors"], 3) == 3.906
    # Problem 3: n = 1000 and n = 1,000,000 with 256 threads per block
    assert p.tail_warp_report(1000)["last_valid"] == 232
    assert p.tail_warp_report(1_000_000)["blocks"] == 3907
    assert p.tail_warp_report(1_000_000)["unwritten_slots_read"] == 6
    assert p.block_sums_zero_fill([1] * 1000) == [256, 256, 256, 232]
    # Problem 4: N = 3,000,000,003 floats, 1184 blocks, 2475 iterations at most
    v = p.vector_copy_plan(3_000_000_003, sms=148, blocks_per_sm=8, in_ptr=256, out_ptr=512)
    assert (v["n4"], v["tail"], v["grid_stride_blocks"], v["iters_per_thread"]) == (750_000_000, 3, 1184, 2475)
    assert v["blocks_one_per_thread"] == 2_929_688
    assert v["moved_bytes"] == 24_000_000_024
    assert round(v["bound_ms"], 3) == 3.000 and round(v["est_ms"], 3) == 3.750
    assert round(p.vector_copy_plan(3_000_000_003, in_ptr=256, out_ptr=512, bw_tbs=6.2217, eff=1.0)["bound_ms"], 3) == 3.857
    assert p.peel_plan(1_000_003, 260, 516) == {"head": 3, "n4": 250_000, "tail": 0}
    # Problem 5: AoS 28 B struct, 2^24 particles, 448 MiB per kernel, SoA 384 MiB and 64 MiB
    n = 2**24
    assert p.field_read_stats(28, [0, 4, 8, 12, 16, 20])["eff"] == pytest.approx(6 / 7)
    assert p.field_read_stats(28, [24])["eff"] == pytest.approx(1 / 7)
    assert p.pass_traffic_mib(n, 28) == pytest.approx(448.0)
    assert p.pass_traffic_mib(n, 24) == pytest.approx(384.0)
    assert p.pass_traffic_mib(n, 4) == pytest.approx(64.0)
    assert round(p.ideal_time_us(p.pass_traffic_bytes(n, 28)), 1) == 58.7
    assert round(p.ideal_time_us(p.pass_traffic_bytes(n, 24)), 1) == 50.3
    assert round(p.ideal_time_us(p.pass_traffic_bytes(n, 4)), 1) == 8.4
    assert round(p.ideal_time_us(p.pass_traffic_bytes(n, 28), 6.2217), 1) == 75.5
    assert p.field_read_stats(32, [0])["eff"] == pytest.approx(0.125)
    # Problem 6: N = 2^20, 25 % pass, 32,768 warps, ratio 8.0, mask 562, counter 100 -> 104
    a = p.compaction_atomic_counts(2**20, 0.25)
    assert a["per_thread"] == 262_144 and a["warps"] == 32_768
    assert round(a["p_warp_any"], 4) == 0.9999 and round(a["per_warp"], 1) == 32764.7
    assert round(a["ratio"], 1) == 8.0
    pred = [0] * 32
    for lane in (1, 4, 5, 9):
        pred[lane] = 1
    w = p.warp_compact_ranks(pred)
    assert (w["mask"], w["count"], w["leader"]) == (562, 4, 1)
    assert [w["ranks"][i] for i in (1, 4, 5, 9)] == [0, 1, 2, 3]
    # Problem 7: 2^24 values of 0.1f, sequential sum 1935089.0 (+15.34 %), exact 1677721.625
    x = np.full(2**24, 0.1, dtype=np.float32)
    exact = p.exact_sum(x)
    assert exact == 1677721.625
    assert p.sequential_sum_f32(x) == 1935089.0
    assert round((p.sequential_sum_f32(x) - exact) / exact * 100, 2) == 15.34
    assert p.tree_sum_f32(x) == 1677721.625
    assert p.steps_at_or_above_f32(x, 2.0**19) == 11_286_409
    assert 16_777_216 - 11_286_409 == 5_490_807
    assert p.stall_point_f32(0.1) == 2_097_152.0
