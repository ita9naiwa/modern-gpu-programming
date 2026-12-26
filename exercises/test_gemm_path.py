"""CPU proofs for the GEMM path. No CUDA or CuTe imports."""
import sys
from itertools import product

import pytest

from labs.ch02.model import L, complement, mma_lane_layouts
from labs.ch06.model import Swizzle
from kernels.matmul import trace
from kernels.matmul.trace import (
    COL, ROW, copy_row, double_buffer, probe, shared_offset, simt_owner,
    updates, warp_operands,
)


def test_mma_lane_map_recovers_the_tile_and_all_registers():
    logical, owners, tile = mma_lane_layouts()
    assert tile == L("(8,2):(4,0)")
    assert complement(tile, 64) == L("(4,2):(1,32)")
    assert logical == owners == L("((8,2),(2,4)):((4,0),(0,1))")
    for lane, reg in product(range(32), range(4)):
        row = lane // 4 + 8 * (reg // 2)
        col = 2 * (lane % 4) + reg % 2
        assert owners((row, col)) == lane
        assert logical(((row % 8, col % 2), (row // 8, col // 2))) == lane
        assert warp_operands(row, col, 0)[2:] == (lane, reg)
    logical, owners, recovered = mma_lane_layouts(3)
    assert logical.shape == ((8, 2), (3, 4))
    assert owners.shape == ((8, 3), (2, 4))
    assert recovered == tile
    for row, col in product(range(24), range(8)):
        assert owners((row, col)) == 4 * (row % 8) + col // 2


def test_simt_owners_cover_the_first_cta():
    # side, threads, accumulator rows and columns per thread
    shapes = [(32, 1024, 1, 1)] * 3 + [(64, 512, 8, 1), (128, 256, 8, 8),
                                       (128, 256, 8, 8), (128, 128, 8, 16),
                                       (128, 256, 8, 8)]
    for step, (side, threads, h, w) in enumerate(shapes, 1):
        owners = {simt_owner(step, r, c) for r, c in product(range(side), repeat=2)}
        assert owners == set(product(range(threads), range(h), range(w)))
    assert [simt_owner(s, ROW, COL)[0] for s in range(1, 9)] == [
        81, 546, 546, 130, 32, 32, 8, 32
    ]


def test_warp_tile_matches_the_step_7_store():
    for tid, i, j in product(range(128), range(8), range(16)):
        warp, lane = divmod(tid, 32)
        row = (warp // 2) * 64 + (lane // 4) * 8 + i
        col = (warp % 2) * 64 + (lane % 4) * 4 + 16 * (j // 4) + j % 4
        assert simt_owner(7, row, col) == (tid, i, j)


@pytest.mark.parametrize("element_bytes,m", [(1, 4), (2, 3), (4, 2)])
def test_chunks_stay_aligned_and_visit_all_banks(element_bytes, m):
    pack = 16 // element_bytes
    elements = Swizzle(3, m, 3)
    byte_map = Swizzle(3, 4, 3)
    for chunk in range(8):
        banks = []
        for row in range(8):
            base = row * 8 * pack + chunk * pack
            start = shared_offset(row, chunk * pack, element_bytes)
            assert start % pack == 0
            for i in range(pack):
                physical = shared_offset(row, chunk * pack + i, element_bytes)
                assert physical == start + i == elements(base + i)
                assert physical * element_bytes == byte_map((base + i) * element_bytes)
            first = start * element_bytes // 4 % 32
            banks.extend(range(first, first + 4))
        assert sorted(banks) == list(range(32))


def test_swizzled_copy_and_ldmatrix_agree_across_all_strips():
    assert shared_offset(5, 18) == 378
    assert [shared_offset(r, 3) for r in (ROW, COL)] == [1099, 147]
    for row in range(128):
        values = list(range(row * 64, (row + 1) * 64))
        assert copy_row(row, values) == values
    # A plain read from element 338 would retrieve column 58 of row 5.
    assert shared_offset(5, 58) == 338


def test_warp_mma_inputs_and_output():
    for k in (3, 67):
        assert warp_operands(ROW, COL, k) == (5, 9, 5, 0)
    assert warp_operands(ROW, COL, 4) == (6, 10, 5, 0)
    cells = product(range(16), range(8))
    assert {warp_operands(r, c, 0)[2:] for r, c in cells} == set(product(range(32), range(4)))


def test_gemm_trace_distinguishes_copy_and_mma_threads(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["trace.py"])
    trace.main()
    out = capsys.readouterr().out
    assert out.splitlines()[:3] == [
        "C[17,2] = 6*5 + 2*7 = 44 at k=3 and 67",
        "step 1: thread  81, warp  2, lane 17, local (0,0)",
        "step 2: thread 546, warp 17, lane  2, local (0,0)",
    ]
    assert "C[17,2] = 30 + 14 = 44" in out
    assert "(17,3): thread 136, 1091 -> 1099, byte 2198, bank 5" in out
    assert "(2,3): thread 16, 131 -> 147, byte 294, bank 9" in out
    assert "k=3: warp 1, A thread 37, B thread 41, C thread 37 c0" in out
    assert out.endswith("Final sum 44. Resetting at each tile gives 0.\n")


def test_move_one_or_both_factors_in_the_workbook():
    a, b = probe(128, 68)
    assert warp_operands(ROW, COL, 68) == (6, 10, 5, 0)
    assert list(updates(a, b))[-1][-2:] == (44, 14)
    # With only A shifted, neither term at position 67 or 68 has a partner.
    _, original_b = probe(128, 67)
    assert list(updates(a, original_b))[-1][-2:] == (30, 0)


@pytest.mark.parametrize("count", [1, 2, 3, 8, 64])
def test_a_slot_is_released_before_the_next_copy(count):
    live = {0: 0}
    for tile, slot, prefetch, wait in double_buffer(count):
        if prefetch is not None:
            assert prefetch == tile + 1 < count
            assert prefetch % 2 not in live
            live[prefetch % 2] = prefetch
        assert live.pop(slot) == tile
        assert wait == len(live)
    assert not live and tile == count - 1


@pytest.mark.parametrize("length,second,bad", [
    (64, 63, 44), (128, 63, 0), (128, 64, 14), (128, 67, 14),
    (512, 67, 0), (512, 511, 14),
])
def test_accumulate_across_k_tiles(length, second, bad):
    a, b = probe(length, second)
    events = list(updates(a, b))
    assert len(events) == length // 16
    for tile, kb, _, _, _, partial, total, reset in events:
        stop = tile * 64 + (kb + 1) * 16
        terms = [x * y for x, y in zip(a[:stop], b[:stop])]
        assert partial == sum(terms[-16:])
        assert total == sum(terms)
        assert reset == sum(terms[tile * 64:])
    assert (total, reset) == (44, bad)
