"""Can an FP32 vector add finish in 90 microseconds?

Run python3 labs/ch01/lab.py --time-us 90 to test a proposed time on the CPU.
The model assumes two reads and one write per output. Try --cached-pct 20.
Compare with the SAXPY bandwidth calculation in labs/ch01/cute.py.
"""

import argparse
import math


N = 2**26  # One FP32 addition per output element.
FP32_PEAK = 75e12  # FLOP/s on B300, counting a fused multiply-add as two.
HBM_PEAK = 8e12  # Bytes per second for the whole GPU.


def main():
    parser = argparse.ArgumentParser(
        description="Check a proposed time for c[i] = a[i] + b[i] on B300."
    )
    parser.add_argument("--time-us", type=float, default=130,
                        help="proposed runtime in microseconds (default 130)")
    parser.add_argument("--cached-pct", type=float, default=0,
                        help="percent of input bytes served by cache (default 0)")
    args = parser.parse_args()
    if not math.isfinite(args.time_us) or args.time_us <= 0:
        parser.error("--time-us must be positive and finite")
    if not 0 <= args.cached_pct <= 100:
        parser.error("--cached-pct must be between 0 and 100")

    # Two input arrays and one output. Always count the output write to HBM.
    reads = 2 * N * 4
    writes = N * 4
    useful = reads + writes
    hbm_bytes = reads * (1 - args.cached_pct / 100) + writes
    assert useful == 805_306_368
    assert writes <= hbm_bytes <= useful

    # Even perfect overlap must leave time for both arithmetic and traffic.
    compute_us = N / FP32_PEAK * 1e6
    transfer_us = hbm_bytes / HBM_PEAK * 1e6
    floor_us = max(compute_us, transfer_us)
    intensity = N / hbm_bytes
    roof = min(FP32_PEAK, intensity * HBM_PEAK)
    assert math.isclose(N / roof * 1e6, floor_us)
    if args.cached_pct == 0:
        assert round(floor_us, 2) == 100.66
        assert math.isclose(intensity, 1 / 12)

    # A trillion per second is a million per microsecond.
    t = args.time_us
    tflops = N / 1e6 / t
    effective_tb = useful / 1e6 / t
    hbm_tb = hbm_bytes / 1e6 / t
    print(f"{N:,} additions in {t:g} us assuming {args.cached_pct:g}% cached reads")
    print(f"Arithmetic         {tflops:.3f} TFLOP/s ({100 * compute_us / t:.2f}% of peak)")
    print(f"Effective bandwidth {effective_tb:.2f} TB/s for all three arrays")
    print(f"HBM bandwidth       {hbm_tb:.2f} TB/s ({100 * transfer_us / t:.1f}% of peak)")
    print(f"Compute bound {compute_us:.3f} us, transfer bound {transfer_us:.2f} us")
    print(f"Minimum time with perfect overlap {floor_us:.2f} us")

    if t >= floor_us:
        print("The proposed time fits both bounds. Actual hardware may take longer.")
    elif t < compute_us:
        print("Even arithmetic alone exceeds this time. Check the units and element count.")
    elif t < writes / HBM_PEAK * 1e6:
        print("Writing the output alone takes longer, even with both inputs cached.")
    else:
        # How many input bytes must avoid HBM after paying for the output?
        budget = HBM_PEAK * t / 1e6
        saved = useful - budget
        print(f"HBM would exceed 8 TB/s. At least {saved / 1e6:.2f} MB of reads")
        print("must come from cache to fit. Check the timer and traffic assumptions.")


if __name__ == "__main__":
    main()
