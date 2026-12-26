"""CPU checks for the FlashAttention-4 walkthrough. No CUDA or PyTorch required."""

import sys

import numpy as np
import pytest

from kernels.fa4 import fa4, reference, trace


@pytest.mark.parametrize("score,expected", [(5, "0.498941"), (9, "0.499977")])
def test_first_line_predicts_the_output(score, expected, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["reference.py", "--score", str(score)])
    reference.main()
    lines = capsys.readouterr().out.splitlines()
    assert f"Reference O[0]={expected}" in lines[0]
    assert "key 130" in lines[-1]
    assert "dK=0.000000" in lines[-1] and "dV=0.000000" in lines[-1]


def test_gpu_probe_matches_the_chapter_row():
    # The driver's tensor indexing also works on NumPy arrays.
    q, k, v, dout = (np.empty((1, 131, 4, 128)) for _ in range(4))
    scale = fa4.set_probe(q, k, v, dout)
    query, keys, values = reference.probe()
    assert scale == 1 / 8
    assert q[0, 129, 0, 0] == query[0, 0] and np.count_nonzero(q) == 1
    assert dout[0, 129, 0, 0] == 1 and np.count_nonzero(dout) == 1
    np.testing.assert_array_equal(k[0, :, 0, :1], keys)
    np.testing.assert_array_equal(v[0, :, 0, :1], values)
    assert not k[:, :, 1:].any() and not v[:, :, 1:].any()
    assert not k[..., 1:].any() and not v[..., 1:].any()


def test_causal_boundary_and_key_order():
    q, k, _ = reference.probe()
    first, second = reference.tiles(q, k, 129, 1 / 8, 128)
    assert first[0] == slice(128, 131)
    np.testing.assert_array_equal(first[1], [[1, 3, -np.inf]])
    assert second[0] == slice(0, 128)
    np.testing.assert_array_equal(second[1][0, :2], [2, 5])
    # At row 127 the entire tile starting at 128 is in the future.
    only, = reference.tiles(q, k, 127, 1 / 8, 128)
    assert only[0] == slice(0, 128)


@pytest.mark.parametrize("width", [1, 7, 128, 256])
@pytest.mark.parametrize("threshold", [0, 8])
def test_probe_with_a_future_score_of_32(width, threshold):
    q, k, v = reference.probe()
    out, lse = reference.forward(q, k, v, 129, 1 / 8, width, threshold)
    assert out.item() == pytest.approx(0.4989407, abs=1e-7)
    assert lse == pytest.approx(5.18518245, abs=1e-7)
    dq, dk, dv = reference.backward(q, k, v, 129, 1 / 8, width, out, lse, np.ones_like(out))
    assert dq.item() == pytest.approx(-0.0235964, abs=1e-7)
    assert dk[128, 0] == pytest.approx(0.0228453, abs=1e-7)
    assert dv[128, 0] == pytest.approx(0.0152194, abs=1e-7)
    assert dk[130, 0] == dv[130, 0] == 0
    assert dk.sum() == pytest.approx(0, abs=1e-12)
    assert dv.sum() == pytest.approx(1)


@pytest.mark.parametrize("peak,expected", [(5, "ref=3 alpha=1.000000"), (9, "ref=9 alpha=0.002479")])
def test_threshold_uses_base_two_units(peak, expected, capsys):
    out, lse = reference.forward(*reference.probe(peak), 129, 1 / 8, 128, 8, verbose=True)
    assert expected in capsys.readouterr().out.splitlines()[-1]
    direct, log_sum = reference.forward(*reference.probe(peak), 129, 1 / 8, 128, 0)
    np.testing.assert_allclose(out, direct, rtol=1e-12)
    assert lse == pytest.approx(log_sum, abs=1e-12)


def test_compare_with_the_saved_reference_across_several_small_rises(capsys):
    # Scanning backward sees gaps from the first reference of 3, 6 and 9 bits.
    q = np.ones((1, 1))
    k = np.array([[9.], [6.], [3.], [0.]])
    out, lse = reference.forward(q, k, k, 3, np.log(2), 1, 8, verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert "ref=0 alpha=1.000000" in lines[2]
    assert "alpha=0.001953" in lines[3]  # 2**-9
    weights = np.exp2(k)
    assert out.item() == pytest.approx((weights * k).sum() / weights.sum())
    assert lse == pytest.approx(np.log(weights.sum()))


def test_each_key_tile_contributes_to_dq():
    q, k, v = reference.probe()
    out, lse = reference.forward(q, k, v, 129, 1 / 8, 128, 8)
    dq, dk, _ = reference.backward(q, k, v, 129, 1 / 8, 128, out, lse, np.ones_like(out))
    # In this probe dK = dS because scale * Q = 1.
    right = (dk[128:].T @ k[128:]).item() / 8
    left = (dk[:128].T @ k[:128]).item() / 8
    assert right == pytest.approx(-0.060357, abs=5e-7)
    assert left == pytest.approx(0.036760, abs=5e-7)
    assert dq.item() == pytest.approx(right + left, abs=1e-12)


def test_backward_against_finite_differences():
    # Different feature and value widths catch a transposed contraction.
    rng = np.random.default_rng(11)
    q, k, v, dout = (rng.normal(size=s) for s in [(1, 3), (6, 3), (6, 2), (1, 2)])
    scale = 1 / np.sqrt(3)
    out, lse = reference.forward(q, k, v, 4, scale, 3, 8)
    gradients = reference.backward(q, k, v, 4, scale, 3, out, lse, dout)

    def loss():
        weights = np.exp((q @ k[:5].T) * scale)
        return ((weights @ v[:5]) * dout).sum() / weights.sum()

    h = 1e-5
    for tensor, grad in zip((q, k, v), gradients):
        for index in np.ndindex(tensor.shape):
            old = tensor[index]
            tensor[index] = old + h
            plus = loss()
            tensor[index] = old - h
            minus = loss()
            tensor[index] = old
            assert grad[index] == pytest.approx((plus - minus) / (2 * h), abs=1e-8)


@pytest.mark.parametrize("score", [5, 9])
@pytest.mark.parametrize("width", [128, 256])
@pytest.mark.parametrize("threshold", [0, 8])
def test_plain_python_matches_array_reference(score, width, threshold):
    q, k, v = reference.probe(score)
    out, lse = reference.forward(q, k, v, 129, 1 / 8, width, threshold)
    assert trace.attend(score, width=width, threshold=threshold) == pytest.approx((out.item(), lse))


def test_full_tile_and_two_query_gradients():
    reference.check_tile()
    reference.check_gradients()
