# -*- coding: utf-8 -*-
"""Verification suite for Carbon Pass D1 B300 deepening benchmarks and chapter integration (Items 1-7).

Checks:
1. Every Pass D1 lab source file and versioned B300 evidence log exists, contains zero Hangul,
   zero outside-tree / task-id paths, and ends cleanly (`ALL CHECKS PASSED` and `[exit_code=0]`).
2. Rank 1 (`ch09_sfu_exp2_b300`): SM103 `MUFU.EX2` = 32.00 ops/clk/SM vs `MUFU.LG2` = 15.99 ops/clk/SM,
   XU pipe utilization (~99.9% vs ~50.0%), and emulation slowdown in real FA4.
3. Rank 2 (`ch08_lowprec_peak_sweep_b300`): FP64, FP32 SIMT, TF32, BF16, FP16, FP8, MXFP8, MXFP4, NVFP4,
   and CuTe DSL SM103 (`K=96`, `K_tile=768`) > SM100 (`K=64`) scaling + measured roofline ridges in `ch01`.
4. Rank 3 (`ch09_fa4_fwd_bwd_b300`): single-head wave starvation vs multi-head saturation (`>1,600 TFLOP/s`),
   FA4 2-CTA vs 1-CTA backward speedup, bitwise determinism (`0.00e+00`), and `ncu` DRAM vs L2 byte reuse.
5. Rank 4 (`ch01_b300_hw_constants_b300`): 926.81 MiB (0.905 GiB) ECC/firmware gap, L2 >20 TB/s, SMEM 38.22 TB/s
   (127.70 B/clk/SM), PCIe Gen6 x16 pinned vs pageable BW, and sustained 1.166 GHz BF16 GEMM clock at 1,086 W.
6. Rank 5 (`ch04_tensor_core_ladder_b300`): BF16 ladder progression (`9a < 9b < 9c1 < 9c2 < 9d2`),
   `GROUP_SIZE_M=8` cutting `dram__bytes_read.sum` from 2.03 to 1.44 Gbyte (-29.1%), and `ex04` B300 ridge alignment.
7. Rank 6 (`ch12_inference_and_overlap_b300` & `ch12_sm_contention_b300`): B300 CUDA Graph replay speedup and
   break-even steps, FlashInfer GQA PagedAttention HBM saturation, and 0-SM Copy Engine vs `K=8..32` SM contention.
8. Rank 7 (`ch08_tmem512_cluster_mcast_b300`): 512-col (256.0 KiB) TMEM bit-exact verification, hardware CTA/SM
   occupancy cliff (`16, 8, 4, 2, 1` vs runtime API `1`), DSMEM 205.5-cycle latency, and `1x1..4x4` multicast L2 drop.
"""
from __future__ import annotations

import py_compile
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABS = ROOT / "labs"
CHAPS = ROOT / "chapters"

NEW_LAB_SOURCES = [
    "ch01_b300_hw_constants_b300.cu",
    "ch01_run_hw_constants_b300.sh",
    "ch04_tensor_core_ladder_b300.cu",
    "ch08_lowprec_peak_sweep_b300.py",
    "ch08_tmem512_cluster_mcast_b300.cu",
    "ch09_sfu_exp2_b300.cu",
    "ch09_fa4_fwd_bwd_b300.py",
    "ch12_inference_and_overlap_b300.py",
    "ch12_sm_contention_b300.cu",
]

RAW_LOGS = [
    "ch01_evidence/raw/ch01_run_hw_constants_b300.log",
    "ch04_evidence/raw/ch04_tensor_core_ladder_b300.log",
    "ch08_evidence/raw/ch08_lowprec_peak_sweep_b300.log",
    "ch08_evidence/raw/ch08_tmem512_cluster_mcast_b300.log",
    "ch09_evidence/raw/ch09_sfu_exp2_b300.log",
    "ch09_evidence/raw/ch09_fa4_fwd_bwd_b300.log",
    "ch12_evidence/raw/ch12_inference_and_overlap_b300.log",
    "ch12_evidence/raw/ch12_sm_contention_b300.log",
]


def _read(rel: str, base: Path = LABS) -> str:
    return (base / rel).read_text(encoding="utf-8")


def _read_chapter(sem_id: str) -> str:
    """Locate chapter .tex by semantic \\label{chXX} regardless of filename permutation."""
    pat = re.compile(rf"\\chapter(?:\[[^\]]*\])?\{{.*?\}}\s*\\label\{{{re.escape(sem_id)}\}}", re.S)
    for p in sorted(CHAPS.glob("ch*.tex")):
        txt = p.read_text(encoding="utf-8")
        if pat.search(txt[:4096]):
            return txt
    raise FileNotFoundError(f"no chapter with semantic \\label{{{sem_id}}} in {CHAPS}")


def test_all_d1_lab_sources_clean_and_compile():
    hangul_re = re.compile(r"[\uac00-\ud7a3]")
    for name in NEW_LAB_SOURCES:
        path = LABS / name
        assert path.is_file(), f"missing lab file {name}"
        txt = path.read_text(encoding="utf-8")
        assert not hangul_re.search(txt), f"Hangul found in {name}"
        assert "tasks/172" not in txt and "/mnt/home/" not in txt, f"non-portable path in {name}"
        if path.suffix == ".py":
            py_compile.compile(str(path), doraise=True)


def test_all_d1_raw_logs_pass_with_version_headers():
    for rel in RAW_LOGS:
        txt = _read(rel)
        assert "NVIDIA B300 SXM6 PC" in txt and "580.178.04" in txt, f"missing B300 header in {rel}"
        assert "ALL CHECKS PASSED" in txt, f"ALL CHECKS PASSED missing in {rel}"
        assert "[exit_code=0]" in txt, f"non-zero exit code in {rel}"


# ---------------------------------------------------------------- Rank 1: SM103 SFU EX2 vs LG2
def test_rank1_sm103_sfu_ex2_doubled_vs_lg2():
    log = _read("ch09_evidence/raw/ch09_sfu_exp2_b300.log")
    m_ex2 = re.search(r"1\. MUFU\.EX2 pure.*?\s+([\d.]+)\s+\|\s+0\.00\s+\|\s+([\d.]+) T/s", log)
    m_lg2 = re.search(r"2\. MUFU\.LG2 pure.*?\s+([\d.]+)\s+\|\s+0\.00\s+\|\s+([\d.]+) T/s", log)
    assert m_ex2 and m_lg2
    ex2_rate, lg2_rate = float(m_ex2.group(1)), float(m_lg2.group(1))
    assert 31.8 <= ex2_rate <= 32.1
    assert 15.8 <= lg2_rate <= 16.1
    assert abs(ex2_rate / lg2_rate - 2.0) < 0.02

    ncu_ex2 = _read("ch09_evidence/ncu/ncu_sfu_mufu_ex2.txt")
    ncu_lg2 = _read("ch09_evidence/ncu/ncu_sfu_mufu_lg2.txt")
    assert "99.91" in ncu_ex2 and "49.96" in ncu_lg2


def test_rank1_chapter_cross_references_updated():
    ch08 = _read_chapter("ch08")
    ch09 = _read_chapter("ch09")
    assert "This book has no B300 measurement of this rate" not in ch08
    assert "32.00" in ch08 and "15.99" in ch08
    assert "32.00" in ch09 and "9.588" in ch09 and "1,429 ULP" in ch09


# ---------------------------------------------------------------- Rank 2: Multi-precision sweep & SM103 FP4
def test_rank2_lowprec_roofline_sweep_and_sm103_vs_sm100():
    log = _read("ch08_evidence/raw/ch08_lowprec_peak_sweep_b300.log")
    peaks = {}
    for line in log.splitlines():
        m = re.match(
            r"^(FP64|FP32_SIMT|TF32|BF16|FP8_TensorWise|MXFP8_1x32|MXFP4_1x32_torch|NVFP4_1x16|"
            r"CuTe_SM100_MXFP4_2CTA|CuTe_SM100_NVFP4_2CTA|CuTe_SM103_MXFP4_2CTA_K768|CuTe_SM103_NVFP4_2CTA_K768)"
            r"\s+\|\s+\S+\s+\|\s+([\d.]+)\s+\|\s+[\d.]+\s+\|\s+[\d.]+%\s+\|\s+([\d.]+)",
            line.strip(),
        )
        if m:
            peaks[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    assert len(peaks) == 12
    assert peaks["FP64"][0] > 1.0 and peaks["FP32_SIMT"][0] > 65.0
    assert peaks["TF32"][0] > 900.0 and peaks["FP8_TensorWise"][0] > 3400.0
    # Large shapes reverse the small-shape artifact: NVFP4 exceeds MXFP8 by >2x
    assert peaks["NVFP4_1x16"][0] > 2.0 * peaks["MXFP8_1x32"][0]
    # SM103 Ultra (K_inst=96) beats SM100 (K_inst=64) in both MXFP4 and NVFP4 2-CTA
    assert peaks["CuTe_SM103_MXFP4_2CTA_K768"][0] > 1.15 * peaks["CuTe_SM100_MXFP4_2CTA"][0]
    assert peaks["CuTe_SM103_NVFP4_2CTA_K768"][0] > 1.20 * peaks["CuTe_SM100_NVFP4_2CTA"][0]
    # Ridge check against Chapter 1 measured HBM BW (6,720.7 GB/s)
    for peak_tf, ridge in peaks.values():
        assert abs(peak_tf * 1000.0 / 6720.7 - ridge) < 0.05


def test_rank2_ch01_roofline_ridges_populated():
    ch01 = _read_chapter("ch01")
    assert "TF32 Tensor ridge (FLOP/B)" in ch01
    assert "520.6" in ch01 and "1085.3" in ch01 and "138.3" in ch01


# ---------------------------------------------------------------- Rank 3: FA4 forward, backward & L2 reuse
def test_rank3_fa4_multihead_fwd_bwd_and_determinism():
    log = _read("ch09_evidence/raw/ch09_fa4_fwd_bwd_b300.log")
    assert "0.627 ( 1752.8)" in log
    assert "1.344 ( 1635.6)" in log
    # Backward 2-CTA beats 1-CTA and det=True is bitwise identical with >90% speed at N>=8192
    assert "run2run|dQ1-dQ2|=0.00e+00 -> PASS" in log
    assert "94.4% of nondet" in log and "96.0% of nondet" in log

    ncu_mh = _read("ch09_evidence/ncu/ncu_fa4_vs_triton_multi_head_8k.txt")
    assert "807.52" in ncu_mh and "9.78" in ncu_mh and "29.73" in ncu_mh
    ch09 = _read_chapter("ch09")
    assert "This chapter has no B300 measurement of the FlashAttention-4 kernel" not in ch09


# ---------------------------------------------------------------- Rank 4: Hardware constants, HBM gap & clocks
def test_rank4_b300_hw_constants_and_hbm_gap():
    log = _read("ch01_evidence/raw/ch01_run_hw_constants_b300.log")
    assert "926.81 MiB =   0.905 GiB" in log
    assert "21055.7 GB/s = 21.056 TB/s" in log
    assert "127.70 B/clk/SM" in log and "38.216 TB/s" in log
    assert "PCIe Gen6 x16" in log and "95.88 GB/s" in log
    assert "1166 MHz (1.166 GHz)" in log and "1086.1 W" in log

    ch01 = _read_chapter("ch01")
    ch06 = _read_chapter("ch06")
    assert "The logs do not explain the 0.9 GiB gap" not in ch01
    assert "No B300 measurement of smem latency exists in this book" not in ch06


# ---------------------------------------------------------------- Rank 5: Ch04 BF16 ladder, L2 swizzle & ex04
def test_rank5_ch04_bf16_ladder_and_l2_swizzle():
    log = _read("ch04_evidence/raw/ch04_tensor_core_ladder_b300.log")
    assert "144.5 TFLOP/s" in log and "371.6 TFLOP/s" in log
    assert "1606.2 TFLOP/s" in log and "1637.2 TFLOP/s" in log and "2243.1 TFLOP/s" in log

    ncu1 = _read("ch04_evidence/ncu/ncu_swizzle1_8192.txt")
    ncu8 = _read("ch04_evidence/ncu/ncu_swizzle8_8192.txt")
    assert "2.03" in ncu1 and "67.73" in ncu1
    assert "1.44" in ncu8 and "73.84" in ncu8

    ex04_md = (ROOT / "exercises" / "problems" / "ex04_gemm_tiling.md").read_text(encoding="utf-8")
    assert "9.375" in ex04_md and "`64×64`" in ex04_md
    assert "≈ 20 FLOP/B" not in ex04_md


# ---------------------------------------------------------------- Rank 6: Ch12 CUDA Graphs, PagedAttention & SM contention
def test_rank6_ch12_inference_graphs_paged_and_contention():
    inf_log = _read("ch12_evidence/raw/ch12_inference_and_overlap_b300.log")
    assert "1292.6 us/step" in inf_log and "(6.37x vs async)" in inf_log
    assert "467.3 us/step" in inf_log and "(1.93x vs async)" in inf_log
    assert "6786.9 101.0%" in inf_log and "7058.5 105.0%" in inf_log

    sm_log = _read("ch12_evidence/raw/ch12_sm_contention_b300.log")
    assert "+6.84%" in sm_log and "+23.05%" in sm_log and "+43.19%" in sm_log


# ---------------------------------------------------------------- Rank 7: TMEM 512-col cliff & cluster multicast
def test_rank7_tmem512_occupancy_cliff_and_cluster_multicast():
    log = _read("ch08_evidence/raw/ch08_tmem512_cluster_mcast_b300.log")
    for cols, hw_ctas in ((32, 16), (64, 8), (128, 4), (256, 2), (512, 1)):
        pat = rf"threads=128 \| nCols=\s*{cols}\b.*?API max_cta/SM=\s*1 \| HW TMEM co-resident CTA/SM=\s*{hw_ctas}\b.*?bad=0 PASS"
        assert re.search(pat, log), f"missing TMEM occupancy row for nCols={cols}"
    assert "cluster 4x4 (16 CTAs) | portable max_clusters=   0 (   0 CTAs) | non-portable max_clusters=  66 (1056 CTAs)" in log
    assert "205.5 cycles" in log and "4.94 TB/s" in log
    assert "masks A=0x1111 B=0x0005 C=0x333f" in log

    l2_1x1 = _read("ch08_evidence/ncu/ncu_mcast_1x1_8192.txt")
    l2_4x4 = _read("ch08_evidence/ncu/ncu_mcast_4x4_2sm_8192.txt")
    assert "12.90" in l2_1x1 and "4.61" in l2_4x4
