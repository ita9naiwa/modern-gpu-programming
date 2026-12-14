"""Tests for the Chapter 4 (`ch03` semantic ID) practice problems. Run: `python -m pytest -q exercises/test_practice_ch03.py` from the book root or from the exercises folder.

The expected values are the hand-worked values written in the chapter's practice solutions, entered as literals.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions"))

import practice_ch03 as p  # noqa: E402

GPUS = {"T4": (7, 5), "A100": (8, 0), "RTX4090": (8, 9), "H100": (9, 0), "B200": (10, 0), "B300": (10, 3)}


def _run(images):
    return {g: p.resolve_kernel_image(cc, *images)[0] for g, cc in GPUS.items()}


# ---------------------------------------------------------------- Problem 1
def test_practice_ch03_fatbin_multi_gencode():
    build = ([(8, 0, False), (9, 0, False)], [(9, 0, False)])
    assert _run(build) == {"T4": "error", "A100": "cubin", "RTX4090": "cubin", "H100": "cubin", "B200": "jit", "B300": "jit"}
    assert p.resolve_kernel_image((8, 9), *build) == ("cubin", (8, 0, False))   # the 8.0 cubin runs on 8.9
    assert p.resolve_kernel_image((10, 0), *build) == ("jit", (9, 0, False))


def test_practice_ch03_arch_flag_images():
    assert p.arch_flag_images("sm_90") == ([(9, 0, False)], [(9, 0, False)])
    images = p.arch_flag_images("sm_90a")
    assert images == ([(9, 0, True)], [(9, 0, False), (9, 0, True)])
    assert _run(images) == {"T4": "error", "A100": "error", "RTX4090": "error", "H100": "cubin", "B200": "jit", "B300": "jit"}
    assert p.resolve_kernel_image((10, 3), *images) == ("jit", (9, 0, False))
    # Restrict the fatbin to architecture-specific images with explicit -gencode.
    restricted = ([(9, 0, True)], [(9, 0, True)])
    assert p.resolve_kernel_image((10, 3), *restricted) == ("error", None)
    assert p.resolve_kernel_image((9, 0), *restricted) == ("cubin", (9, 0, True))
    assert _run(p.arch_flag_images("sm_90")) == {"T4": "error", "A100": "error", "RTX4090": "error", "H100": "cubin", "B200": "jit", "B300": "jit"}


# ---------------------------------------------------------------- Problem 2
def test_practice_ch03_analyze_saxpy4_ptx():
    r = p.analyze_ptx(p.SAXPY4_PTX)
    assert r["instr"] == 21
    assert r["counts"] == {"ld": 6, "mov": 3, "mad": 1, "setp": 1, "bra": 1, "mul": 1, "add": 2, "fma": 4, "st": 1, "ret": 1}
    assert (r["global_bytes"], r["flops"]) == (48, 8)
    assert r["ai"] == pytest.approx(1 / 6)
    assert r["reg_slots"] == 36                     # f32: 14 slots, b32: 6 slots, b64: 8 registers x 2 slots = 16 slots. Total 36.


def test_practice_ch03_thread_index_walk():
    assert p.thread_index_walk(3, 256, 5, 1000, 0x1000) == {"i": 773, "exit": False, "offset": 3092, "addr": 7188}
    w = p.thread_index_walk(3, 256, 237, 1000, 0x1000)
    assert w["i"] == 1005 and w["exit"] is True
    assert p.thread_index_walk(3, 256, 5, 1000, 0, elem=16)["offset"] == 12368     # float4: 773 x 16 bytes


# ---------------------------------------------------------------- Problem 3
def test_practice_ch03_asm_constraints():
    assert [p.constraint_for(t) for t in ("u32", "u64", "f32", "b16")] == ["r", "l", "f", "h"]
    assert p.constraint_for("u32", is_immediate=True) == "n"
    assert p.asm_operand_map(1, 2) == {"%0": "output0", "%1": "input0", "%2": "input1"}
    assert p.asm_operand_map(0, 3)["%0"] == "input0"       # with no outputs, the inputs start at %0


# ---------------------------------------------------------------- Problem 4
def test_practice_ch03_async_pipeline_correct():
    t = p.async_pipeline_trace(8, 4)
    assert all(x["ok"] for x in t)
    assert [x["commits"] for x in t] == [3, 4, 5, 6, 7, 8, 9, 10]
    assert [x["done"] for x in t] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert all(x["in_flight"] == 2 for x in t)


def test_practice_ch03_async_pipeline_bugs():
    w3 = p.async_pipeline_trace(8, 4, wait_n=3)
    assert not any(x["ok"] for x in w3) and w3[0]["done"] == 0
    w0 = p.async_pipeline_trace(8, 4, wait_n=0)
    assert all(x["ok"] for x in w0) and all(x["in_flight"] == 0 for x in w0)    # safe, but nothing overlaps
    skip = p.async_pipeline_trace(8, 4, commit_empty=False)
    assert [x["ok"] for x in skip] == [True] * 6 + [False, False]
    assert (skip[6]["commits"], skip[6]["done"], skip[6]["need"]) == (8, 6, 7)


# ---------------------------------------------------------------- Problem 5
def test_practice_ch03_cp_async_tail_chunks():
    assert p.num_k_tiles(1000, 32) == 32
    assert p.cp_async_chunks(1000, 32, 2, 31) == [16, 0, 0, 0]
    assert p.cp_async_chunks(1000, 32, 2, 30) == [16, 16, 16, 16]
    assert p.cp_async_chunks(1004, 32, 2, 31, cp_size=8) == [8, 8, 8, 0, 0, 0, 0, 0]


def test_practice_ch03_max_cp_size():
    assert [p.max_cp_size(k, 2) for k in (1000, 1004, 1002, 1001)] == [16, 8, 4, None]


def test_practice_ch03_row_alignment_and_padding():
    assert p.row_misalign(1000, 2, 1) == 0 and p.row_misalign(1000, 2, 7) == 0
    assert p.row_misalign(1004, 2, 1) == 8 and p.row_misalign(1004, 2, 2) == 0
    assert p.padded_ld(1004, 2) == 1008 and p.padded_ld(1000, 2) == 1000
    assert p.max_cp_size(p.padded_ld(1004, 2), 2) == 16


# ---------------------------------------------------------------- Problem 6
def test_practice_ch03_tma_box_bytes():
    assert p.tma_box_bytes(128, 64, 2) == 16384
    assert p.tma_box_bytes(104, 64, 2) == 13312
    assert 1000 - 7 * 128 == 104


def test_practice_ch03_mbarrier_trace():
    right = p.mbarrier_trace(1, [("arrive_expect_tx", 32768), ("complete_tx", 16384), ("complete_tx", 16384)])
    assert [(s[1], s[2], s[3]) for s in right] == [(0, 32768, 0), (0, 16384, 0), (1, 0, 1)]
    early = p.mbarrier_trace(1, [("arrive_expect_tx", 16384), ("complete_tx", 16384), ("complete_tx", 16384)])
    assert [(s[2], s[3]) for s in early] == [(16384, 0), (0, 1), (-16384, 1)]      # the phase opens early, and the next phase is corrupted
    edge = p.mbarrier_trace(1, [("arrive_expect_tx", 13312 + 16384), ("complete_tx", 16384), ("complete_tx", 16384)])

    assert edge[-1][2] == -3072 and edge[-1][3] == 0                                  # the barrier never opens (hang)


# ---------------------------------------------------------------- Problem 7
def test_practice_ch03_epilogue_wait_n():
    assert p.epilogue_wait_n(2) == 1 and p.epilogue_wait_n(3) == 2
    t = p.epilogue_trace(6, 2)
    assert all(x["ok"] for x in t) and [x["in_flight"] for x in t] == [0, 1, 1, 1, 1, 1]
    assert all(x["ok"] for x in p.epilogue_trace(6, 2, wait_n=0))
    bad = p.epilogue_trace(6, 2, wait_n=2)
    assert [x["ok"] for x in bad] == [True, True, False, False, False, False]


def test_practice_ch03_epilogue_proxy_sequence():
    good = p.epilogue_buffer_tokens(2)
    assert good == ["G_ST", "FENCE_PA", "SYNC", "A_LD", "WAIT_READ", "SYNC", "G_ST", "FENCE_PA", "SYNC", "A_LD"]
    assert p.find_races(good) == []
    assert p.find_races(p.epilogue_buffer_tokens(2, wait_read=False)) == [(3, 4, ["SYNC", "WAIT_READ"])]
    only_wait_removed = [x for i, x in enumerate(good) if i != 4]          # remove only WAIT_READ and keep SYNC
    assert p.find_races(only_wait_removed) == [(3, 5, ["WAIT_READ"])]
    assert p.find_races(p.epilogue_buffer_tokens(2, fence=False)) == [(0, 2, ["FENCE_PA"]), (5, 7, ["FENCE_PA"])]
    assert p.find_races(p.epilogue_buffer_tokens(2, sync_before_issue=False)) == [(0, 2, ["SYNC"]), (5, 7, ["SYNC"])]


def test_practice_ch03_smem_budget():
    b = p.smem_budget(4, 49152, 2, 16384)
    assert b == {"total": 229376, "limit": 232448, "spare": 3072, "fits": True}
    assert not p.smem_budget(5, 49152, 2, 16384)["fits"]
    assert p.smem_budget(4, 49152, 3, 16384)["spare"] == -13312
