"""Tests for the chapter 11 practice problems. Run from the book root: `python -m pytest -q exercises/test_practice_ch11.py`

The expected values are the hand-worked values written in the practice solutions, entered as *literals*
(the values are not copied from the output of the answer module).
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch11 as p  # noqa: E402


# ============================================================== Problem 1: HBM time versus compute time
def test_practice_ch11_p1_hbm_vs_compute():
    r = p.attention_hbm_report(16384, 128)
    assert r["s_bytes"] == 536870912 and r["traffic"] == 2147483648     # 512 MiB; 4 x 512 MiB = 2 GiB
    assert r["flops"] == 137438953472                                   # 4 N^2 d
    assert r["t_mem_us"] == pytest.approx(319.53, abs=0.01)             # 2,147,483,648 B / 6.7207e12 B/s
    assert r["t_cmp_us"] == pytest.approx(77.62, abs=0.01)              # 1.3744e11 FLOP / 1.7706e15 FLOP/s
    assert r["ratio"] == pytest.approx(4.1165, abs=0.001)               # 319.53 / 77.62 = 4.12


def test_practice_ch11_p1_arithmetic_intensity():
    r = p.attention_hbm_report(16384, 128)
    assert r["qkvo"] == 16777216
    assert r["ai_standard"] == pytest.approx(63.5, abs=0.05)
    assert r["ai_fused"] == 8192.0                                      # N / 2 (ideal upper bound)
    assert r["ai_streaming"] == pytest.approx(127.0, abs=0.1)           # Model that rereads K and V for each Q tile (Br = 128; same formula as the lab's hbm_bytes)
    assert p.attention_hbm_report(8192, 128)["ai_streaming"] == pytest.approx(126.0, abs=0.1)   # N = 8192 from chapter section 1


# ============================================================== Problem 2: accumulator precision
def test_practice_ch11_p2_running_sum_stalls():
    assert p.running_sum(4096, "fp32") == 4096.0
    assert p.running_sum(4096, "fp16") == 2048.0                        # 2048 + 1 = 2048 (spacing is 2, so it rounds to even)
    assert p.running_sum(4096, "bf16") == 256.0                         # bf16 stops at 256.
    assert p.stall_point("fp16") == 2048.0 and p.stall_point("bf16") == 256.0


def test_practice_ch11_p2_to_bf16_rounding():
    assert float(p.to_bf16(257.0)) == 256.0                             # 257 is halfway between 256 and 258, so it rounds to the even value 256.
    assert float(p.to_bf16(259.0)) == 260.0                             # 259 is halfway between 258 and 260, so it rounds to 260.
    assert float(p.to_bf16(1.0)) == 1.0


# ============================================================== Problem 3: number of tiles in a block mask
def test_practice_ch11_p3_tile_counts():
    causal = p.block_mask_tiles(32768, 128)
    assert (causal["t"], causal["tiles"], causal["dense"]) == (256, 32896, 65536)
    win = p.block_mask_tiles(32768, 128, window_tiles=32, sink_tiles=1)
    assert win["tiles"] == 7920
    assert win["pct_dense"] == pytest.approx(12.085, abs=0.001)
    assert 100.0 * win["tiles"] / causal["tiles"] == pytest.approx(24.08, abs=0.01)
    assert p.block_mask_tiles(1024, 128, window_tiles=2, sink_tiles=1)["tiles"] == 21   # sink + local window from chapter section 7.1


# ============================================================== Problem 4: merging split-KV partitions
def test_practice_ch11_p4_partition_merge():
    oA, sA = p.partition_stats([1, 3], [2, -1])
    oB, sB = p.partition_stats([2, 5], [4, 0.5])
    assert oA == pytest.approx(-0.64239, abs=1e-5) and sA == pytest.approx(3.12693, abs=1e-5)
    assert oB == pytest.approx(0.66599, abs=1e-5) and sB == pytest.approx(5.04859, abs=1e-5)
    assert p.merge_partitions(oA, sA, oB, sB) == pytest.approx(0.498941, abs=1e-6)   # matches the value in chapter section 2.4


def test_practice_ch11_p4_lse_base_bug_and_empty():
    oA, sA = p.partition_stats([1, 3], [2, -1])
    oB, sB = p.partition_stats([2, 5], [4, 0.5])
    sA2, sB2 = sA / math.log(2), sB / math.log(2)
    wrong = p.merge_partitions(oA, sA2, oB, sB2)                         # combines a base-2 LSE as if it were natural log (base e)
    assert wrong == pytest.approx(0.58901, abs=1e-5)
    assert p.merge_partitions(oA, sA2, oB, sB2, merge_base=2.0) == pytest.approx(0.498941, abs=1e-6)
    assert p.merge_partitions(oA, -math.inf, oB, sB) == oB               # an empty partition is skipped


# ============================================================== Problem 5: bottleneck calculator
def test_practice_ch11_p5_exp_share():
    assert p.EXP_TFLOPS == pytest.approx(4.812, abs=0.001)               # 16 x 148 x 2.032 GHz
    assert p.exp_share(64) == pytest.approx(1.8266, abs=1e-4)            # exp takes longer than matmul
    assert p.exp_share(128) == pytest.approx(0.9133, abs=1e-4)
    assert p.exp_share(256) == pytest.approx(0.4566, abs=1e-4)


def test_practice_ch11_p5_fa4_cycles():
    c64 = p.fa4_forward_cycles(128, 128, 64)
    assert c64["mma"] == pytest.approx(560.6, abs=0.1) and c64["smem"] == 384 and c64["exp"] == 1024
    assert c64["bottleneck"] == "EXP"
    c128 = p.fa4_forward_cycles(128, 128, 128)
    assert c128["mma"] == pytest.approx(1121.2, abs=0.1) and c128["smem"] == 768 and c128["exp"] == 1024
    assert c128["bottleneck"] == "MMA"
    assert p.fa4_forward_cycles(128, 128, 256)["mma"] == pytest.approx(2242.3, abs=0.1)
    assert p.fa4_forward_cycles(128, 128, 256)["bottleneck"] == "MMA"
    paper = [p.fa4_forward_cycles(128, 128, d, mma_per_clk=8192, exp_per_clk=32) for d in (64, 128, 256)]
    assert [c["mma"] for c in paper] == [512, 1024, 2048] and [c["exp"] for c in paper] == [512, 512, 512]   # paper rates: d = 64 ties
    emu = p.fa4_forward_cycles(128, 128, 64, exp_fraction_emulated=0.25)
    assert emu["exp"] == 768 and emu["bottleneck"] == "EXP"              # 768 > 561: with 25 % emulation, d = 64 still has exp as the bottleneck.


# ============================================================== Problem 6: rows of -inf
def test_practice_ch11_p6_masked_rows():
    assert p.masked_rows(5, 2) == [0, 1, 2]
    assert p.masked_rows(2, 5) == []
    m = p.bottom_right_causal_mask(5, 2)
    assert m.sum(axis=1).tolist() == [0, 0, 0, 1, 2]


def test_practice_ch11_p6_nan_vs_safe():
    rng = np.random.default_rng(0)
    S = np.where(p.bottom_right_causal_mask(5, 2), rng.standard_normal((5, 2)), -np.inf)
    V = rng.standard_normal((2, 3))
    safe = p.streaming_masked(S, V, 1, safe=True)
    bad = p.streaming_masked(S, V, 1, safe=False)
    assert not np.isnan(safe).any() and (safe[:3] == 0).all()
    assert np.isnan(bad).any(axis=1).tolist() == [True, True, True, False, False]
    w = np.exp(S[4] - S[4].max()); w /= w.sum()
    assert np.abs(safe[4] - w @ V).max() < 1e-12


# ============================================================== Problem 7: attention budget in a training step
def test_practice_ch11_p7_training_budget():
    b = p.attention_training_budget(32768, 128, 32, 2, layers=32)
    assert b["qkvo"] == 2147483648                                       # 2 GiB
    assert b["p_naive"] == 137438953472                                  # 128 GiB
    assert b["lse"] == 8388608
    assert b["flash_total"] == 2155872256 and b["naive_total"] == 139586437120
    assert b["fwd_flops"] == 17592186044416.0 and b["bwd_flops"] == 43980465111040.0
    assert b["ms_per_layer"] == pytest.approx(54.73, abs=0.01)           # 6.1573e13 FLOP / (2250 TFLOP/s x 0.5)
    assert b["s_per_step"] == pytest.approx(1.7514, abs=0.001)           # 54.731 ms x 32 layers


# ============================================================== Key numbers of the chapter practice section
def test_practice_ch11_chapter_key_numbers():
    # Practice 1: N = 16384, d = 128, FP16, measured 6720.7 GB/s and 1770.6 TFLOP/s, then vendor 8 TB/s and 2250 TFLOP/s
    r = p.attention_hbm_report(16384, 128)
    assert r["s_bytes"] / 2 ** 20 == 512.0                              # one S is 512 MiB
    assert r["traffic"] / 2 ** 30 == 2.0                                # four moves of 512 MiB are 2 GiB
    assert r["t_mem_us"] == pytest.approx(319.5, abs=0.1)
    assert r["t_cmp_us"] == pytest.approx(77.62, abs=0.01)
    assert r["ratio"] == pytest.approx(4.12, abs=0.01)
    assert r["math_share"] == pytest.approx(0.243, abs=0.001)           # 77.62 / 319.5 = 24.3 %
    v = p.attention_hbm_report(16384, 128, hbm_tbs=8.0, peak_tflops=2250.0)
    assert v["t_mem_us"] == pytest.approx(268.4, abs=0.1) and v["t_cmp_us"] == pytest.approx(61.08, abs=0.01)
    assert v["ratio"] == pytest.approx(4.39, abs=0.01)
    assert r["ai_standard"] == pytest.approx(63.5, abs=0.05)
    assert r["ai_fused"] == 8192.0
    assert r["ai_streaming"] == pytest.approx(127.0, abs=0.05)
    # Practice 2: uniform row, N = 4096
    assert [p.running_sum(4096, d) for d in ("fp32", "fp16", "bf16")] == [4096.0, 2048.0, 256.0]
    assert p.output_error_factor(4096, "fp16") == 2.0
    assert p.output_error_factor(4096, "bf16") == 16.0
    # Practice 3: N = 32768, tile 128, window of 32 tiles, one sink tile
    c = p.window_speedup(32768, 128, 32, 1)
    assert (c["causal_tiles"], c["dense_tiles"], c["window_tiles"]) == (32896, 65536, 7920)
    assert 100.0 * c["causal_tiles"] / c["dense_tiles"] == pytest.approx(50.2, abs=0.05)
    assert c["pct_dense"] == pytest.approx(12.08, abs=0.01)
    assert c["pct_causal"] == pytest.approx(24.08, abs=0.01)
    assert c["speedup_vs_causal"] == pytest.approx(4.15, abs=0.01)
    assert p.window_speedup(1024, 128, 2, 1)["window_tiles"] == 21
    # Practice 4: split-KV merge
    oA, sA = p.partition_stats([1, 3], [2, -1])
    oB, sB = p.partition_stats([2, 5], [4, 0.5])
    assert oA == pytest.approx(-0.642391, abs=1e-6) and sA == pytest.approx(3.126928, abs=1e-6)
    assert oB == pytest.approx(0.665991, abs=1e-6) and sB == pytest.approx(5.048587, abs=1e-6)
    assert p.merge_partitions(oA, sA, oB, sB) == pytest.approx(0.498941, abs=1e-6)
    wrong = p.merge_partitions(oA, sA / math.log(2), oB, sB / math.log(2))
    assert wrong == pytest.approx(0.589011, abs=1e-6)
    assert (wrong - 0.498941) / 0.498941 == pytest.approx(0.1805, abs=1e-4)      # about 18 %
    # Practice 5: exp and matmul on B300 (16 exp per clock, 7482 FLOP per clock, 2.032 GHz)
    assert p.exp_share(64) == pytest.approx(1.83, abs=0.01)
    assert p.exp_share(128) == pytest.approx(0.91, abs=0.01)
    assert p.exp_share(256) == pytest.approx(0.46, abs=0.01)
    c64, c128, c256 = (p.fa4_forward_cycles(128, 128, d) for d in (64, 128, 256))
    assert (round(c64["mma"]), c64["smem"], c64["exp"]) == (561, 384, 1024)
    assert (round(c128["mma"]), c128["smem"]) == (1121, 768)
    assert (round(c256["mma"]), c256["smem"]) == (2242, 1536)
    assert round(c128["mma"]) - c128["exp"] == 97                       # slack without emulation
    assert round(c128["mma"]) - 0.75 * c128["exp"] == pytest.approx(353)  # slack with 25 % emulation
    assert p.min_emulation_fraction(64) == pytest.approx(0.452, abs=0.001)
    # Practice 6: 5 queries and 2 keys, bottom-right causal
    assert p.masked_rows(5, 2) == [0, 1, 2]
    # Practice 7: 32 layers, N = 32768, batch 2, 32 heads, d = 128, BF16
    b = p.attention_training_budget(32768, 128, 32, 2, layers=32)
    assert b["qkvo_gib"] == 2.0 and b["p_naive_gib"] == 128.0
    assert b["naive_gib"] == 130.0 and b["naive_gib_model"] == 4160.0
    assert b["naive_gib_model"] / 268.6 == pytest.approx(15.5, abs=0.05)
    assert b["flash_gib"] == pytest.approx(2.008, abs=0.001)
    assert b["flash_gib_model"] == pytest.approx(64.25, abs=0.01)
    assert b["mem_ratio"] == pytest.approx(64.7, abs=0.05)
    assert b["ms_per_layer"] == pytest.approx(54.73, abs=0.01)
    assert b["s_per_step"] == pytest.approx(1.7514, abs=0.001)
"""Bottom-right rectangular causal attention regression."""
import importlib.util
from pathlib import Path


def test_rectangular_causal_attention():
    path = Path(__file__).resolve().parents[1] / "labs" / "ch11_flash_attention_triton.py"
    spec = importlib.util.spec_from_file_location("flash_attention_lab", path)
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    lab.demo_rectangular_causal()
