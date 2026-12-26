"""Verify masking, delayed rescaling and the rounding point using standard Python."""
from math import exp, isclose, log
from trace import attend, rescale


def check():
    for score, expected in [(5, 0.499056), (9, 0.499976)]:
        # A single reduction over all 130 visible keys gives an independent answer.
        mass = exp(1) + exp(3) + exp(2) + exp(score) + 126 * exp(-64)
        total = 2 * exp(1) - exp(3) + 4 * exp(2) + 0.5 * exp(score)
        out, lse = attend(score)
        assert isclose(out, total / mass, rel_tol=1e-12)
        assert isclose(lse, log(mass), rel_tol=1e-12)
        assert attend(score, future=1000) == (out, lse)
        immediate, immediate_lse = attend(score, threshold=0)
        assert isclose(immediate, out) and isclose(immediate_lse, lse)
        full, full_lse = attend(score, future=1000, width=256)
        assert isclose(full, out) and isclose(full_lse, lse)
        rounded, same_lse = attend(score, round_weights=True)
        assert round(rounded, 6) == expected and same_lse == lse
        print(f"score {score}: reference {out:.6f}, FP16 weights {rounded:.6f}, LSE {lse:.6f}")

    two, stale = rescale(2)
    one, no_change = rescale(4)
    assert isclose(two, one) and one == no_change
    assert round(stale, 6) == -0.013812
    print(f"two tiles: {two:.6f} with rescaling, {stale:.6f} without it")


if __name__ == "__main__":
    check()
