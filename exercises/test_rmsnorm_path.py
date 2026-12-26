"""CPU checks for the RMSNorm readings in Chapters 1–5, 10 and 13."""
import math
from pathlib import Path
import subprocess
import sys

import pytest

from labs.ch01.one_head import one_head, project
from labs.ch01.one_row import rmsnorm
from labs.ch10.lab import fused_row
from kernels.rmsnorm.trace import EPS, LAYOUTS, bf16, fused_bf16, split_bf16, trace, visits
from labs.ch13.lab import TARGET, WIDTH, column_for, first_sectors


def test_two_tokens_stand_alone():
    script = Path(__file__).resolve().parents[1] / "labs/ch01/one_head.py"
    output = subprocess.check_output([sys.executable, "-I", "-S", str(script)], text=True)
    assert output.splitlines() == [
        "last = +5    output = [3.13049, 2.68328]",
        "last = -5    output = [3.13049, 0.44721]",
    ]


def test_one_head_against_matrix_product_and_causal_softmax():
    rows = [[3, 0, 0, 0, 4], [0, 0, 0, 0, 5], [-1, 2, 3, 4, 5], [0] * 5]
    z = [rmsnorm(row) for row in rows]
    matrix = [[1, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 1]]
    qkv = [[sum(x * w for x, w in zip(row, col)) for row in z]
           for col in zip(*matrix)]
    assert tuple(qkv) == project(z)
    q, k, v = qkv
    expected = []
    for i, query in enumerate(q):
        weights = [math.exp(query * key) if j <= i else 0 for j, key in enumerate(k)]
        expected.append(sum(a * b for a, b in zip(weights, v)) / sum(weights))
        assert one_head(rows[:i + 1]) == pytest.approx(expected)
    assert one_head(rows) == pytest.approx(expected)


def test_first_example_stands_alone():
    script = Path(__file__).resolve().parents[1] / "labs/ch01/one_row.py"
    output = subprocess.check_output([sys.executable, "-I", "-S", str(script)], text=True)
    assert output.splitlines() == [
        "[3, 0, 0, 0, 0]  ->  y[0] = 2.23607",
        "[3, 0, 0, 0, 4]  ->  y[0] = 1.34164",
    ]
    for row in ([3, 0, 0, 0, 4], [0] * 5, [-2, 1, 4]):
        _, _, scale = trace(row, "naive")
        assert rmsnorm(row) == pytest.approx([x * scale for x in row])


def test_naive_trace_follows_the_requested_column():
    script = Path(__file__).resolve().parents[1] / "kernels/rmsnorm/trace.py"
    output = subprocess.check_output(
        [sys.executable, str(script), "--stage", "naive", "--width", "33",
         "--first", "12", "--other", "0"], text=True)
    assert "25 / 33" in output and "y[12]" in output and "3.453125" in output
    assert "warp" not in output and "lane" not in output


def test_warp_trace_reports_the_exact_stored_value():
    script = Path(__file__).resolve().parents[1] / "kernels/rmsnorm/trace.py"
    output = subprocess.check_output(
        [sys.executable, str(script), "--stage", "warp", "--width", "33"], text=True)
    assert "BF16 3.453125" in output
    assert output.index("y[0]") < output.index("step 1, thread 0")
    assert "j=" not in output


@pytest.mark.parametrize("width", [1, 5, 8, 31, 32, 33, 255, 256, 257, 2047, 2048,
                                    2049, 2051, 4096, 5000, 8192])
@pytest.mark.parametrize("stage", LAYOUTS)
def test_one_writer_per_real_column(width, stage):
    threads, pack = LAYOUTS[stage]
    cols = []
    for col, step, thread, j in visits(width, stage):
        group, item = divmod(col, pack)
        assert (step, thread) == divmod(group, threads)
        assert item == j
        cols.append(col)
    assert sorted(cols) == list(range(width))


@pytest.mark.parametrize("stage", LAYOUTS)
def test_scale_and_zero_row(stage):
    row = [3, 0, 0, 0, 4]
    _, _, scale = trace(row, stage)
    assert scale == 1 / math.sqrt(5 + EPS)
    assert bf16(3 * scale) == 1.34375
    assert trace([0] * 33, stage)[2] == 1000
    h, y, _, _ = fused_row([1, 0, 0, 0, 4], [2, 0, 0, 0, 0])
    assert h == row
    assert y == pytest.approx([x * scale for x in row])


def test_move_one_contribution_to_another_warp():
    row = [0] * 4096
    row[257], row[32] = 3, 4
    owners, slots, scale = trace(row, "block")
    assert owners[257] == (1, 1, 0)
    assert slots == [9, 16, 0, 0, 0, 0, 0, 0]
    owners, slots, vector_scale = trace(row, "vector")
    assert owners[257] == (0, 32, 1)
    assert slots == [16, 9, 0, 0, 0, 0, 0, 0]
    assert vector_scale == scale


def test_short_pack_belongs_to_thread_zero():
    owners, slots, scale = trace([3] + [0] * 2049 + [4], "vector")
    assert owners[2050] == (1, 0, 2)
    assert slots == [25] + [0] * 7
    assert scale == 1 / math.sqrt(25 / 2051 + EPS)


@pytest.mark.parametrize("width,expected", [
    (5, 1.34375), (33, 3.453125), (2051, 27.125), (4096, 38.5), (5000, 42.5),
])
def test_first_output_in_the_measurement_table(width, expected):
    row = [3] + [0] * (width - 2) + [4]
    for stage in LAYOUTS:
        _, _, scale = trace(row, stage)
        assert bf16(3 * scale) == expected
    zeros, ones = [0] * width, [1] * width
    for model in (split_bf16, fused_bf16):
        h, _, y = model(row, zeros, ones)
        assert h == row and y[0] == expected


def test_bf16_residual_rounding_at_a_tie():
    assert bf16(1 + 1 / 256) == 1
    assert bf16(1 + 3 / 256) == 1 + 2 / 128
    assert bf16(-1 - 1 / 256) == -1


@pytest.mark.parametrize("model", [split_bf16, fused_bf16])
def test_normalize_the_residual_that_was_stored(model):
    x, r = [1, 0, 0, 0, 1], [1 / 256, 0, 0, 0, 0]
    h, scale, y = model(x, r, [1] * 5)
    assert h == x
    assert scale == 1 / math.sqrt(2 / 5 + EPS)
    assert y == [1.578125, 0, 0, 0, 1.578125]
    raw = x[0] + r[0]
    wrong = bf16(raw / math.sqrt((raw * raw + 1) / 5 + EPS))
    assert wrong == 1.5859375 and wrong != y[0]


@pytest.mark.parametrize("width", [1, 5, 33, 2048, 2051, 4096, 5000, 8192])
def test_retaining_a_pack_across_the_reduction(width):
    # Signed inputs, a tie, and different weights on successive tiles.
    x = [j % 7 - 3 for j in range(width)]
    r = [1 / 256 if j % 3 == 0 else 1 / 2 for j in range(width)]
    w = [j % 5 - 2 for j in range(width)]
    h = [bf16(a + b) for a, b in zip(x, r)]
    scale = 1 / math.sqrt(sum(v * v for v in h) / width + EPS)
    y = [bf16(v * scale * weight) for v, weight in zip(h, w)]
    assert split_bf16(x, r, w) == fused_bf16(x, r, w) == (h, scale, y)


@pytest.mark.parametrize("stage,layout", [("block", "interleaved"), ("vector", "vector")])
def test_two_views_of_column_ownership(stage, layout):
    _, pack = LAYOUTS[stage]
    for col, step, thread, j in visits(WIDTH, stage):
        assert column_for(thread, step * pack + j, layout) == col


def test_audit_scalar_and_vector_sectors():
    assert first_sectors("interleaved") == {0, 1}
    assert first_sectors("contiguous") == set(range(32))
    assert first_sectors("vector") == set(range(16))
    assert column_for(32, 1, "vector") == TARGET
    assert column_for(32, 9, "vector") == TARGET + 2048
    row = [0] * WIDTH
    row[TARGET], row[TARGET + 2048] = 3, 4
    _, slots, scale = trace(row, "vector")
    assert slots == [0, 25, 0, 0, 0, 0, 0, 0]
    assert bf16(3 * scale) == 38.5


@pytest.mark.parametrize("layout,first_tid,other_tid", [
    ("interleaved", 1, 32), ("contiguous", 16, 34), ("vector", 32, 68),
])
def test_column_544_exposes_a_missing_warp_in_all_layouts(layout, first_tid, other_tid):
    owners = {column_for(t, step, layout): t for t in range(256) for step in range(16)}
    assert set(owners) == set(range(WIDTH))
    assert (owners[TARGET], owners[544]) == (first_tid, other_tid)
    assert first_tid // 32 != other_tid // 32
