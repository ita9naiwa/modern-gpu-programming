"""How much work does Stream-K give worker 11?

Read https://ita9naiwa.github.io/gpu-bible/chapters/ch16.html#ch16:stream-k
Run on any CPU with Python 3.9 or later. This model counts equal-cost K steps.
For GPU scheduling measurements, see labs/ch16/exp1_triton_cute_clc_b300.py.
"""

import argparse


WORKERS = 148  # One resident CTA per SM in this example.
STEPS = 128    # A dot product of length 8,192 in groups of 64.


def main():
    parser = argparse.ArgumentParser(description="Split the last wave of a GEMM.")
    parser.add_argument("--tiles", type=int, default=160,
                        help="positive number of output tiles (default 160)")
    parser.add_argument("--worker", type=int, default=11,
                        help="worker to trace, from 0 through 147 (default 11)")
    args = parser.parse_args()
    if args.tiles < 1:
        parser.error("--tiles must be positive")
    if not 0 <= args.worker < WORKERS:
        parser.error("--worker must be between 0 and 147")

    full, tail = divmod(args.tiles, WORKERS)
    waves = full + int(tail > 0)
    whole = waves * STEPS
    utilization = args.tiles / (waves * WORKERS)
    print(f"Full waves: {full}, leftover tiles: {tail}")
    print(f"Whole tiles: {utilization:.2%} utilization, longest job {whole} steps")

    # Number only the remaining steps, starting at zero after the full waves.
    base, extra = divmod(tail * STEPS, WORKERS)
    cover = [0] * (tail * STEPS)
    jobs = []
    pieces = []
    for worker in range(WORKERS):
        start = worker * base + min(worker, extra)
        stop = start + base + int(worker < extra)
        jobs.append(full * STEPS + stop - start)
        for step in range(start, stop):
            cover[step] += 1

        # An interval can cross a tile boundary. Show each partial sum separately.
        if worker == args.worker:
            while start < stop:
                tile, k = divmod(start, STEPS)
                length = min(stop - start, STEPS - k)
                pieces.append((full * WORKERS + tile, k, k + length))
                start += length

    assert all(visits == 1 for visits in cover)
    assert sum(jobs) == args.tiles * STEPS
    assert max(jobs) == (args.tiles * STEPS + WORKERS - 1) // WORKERS
    assert sum(end - begin for _, begin, end in pieces) == jobs[args.worker] - full * STEPS
    if args.tiles == 160:
        assert (whole, max(jobs), base, extra) == (256, 139, 10, 56)
        if args.worker == 11:
            assert pieces == [(148, 121, 128), (149, 0, 4)]

    print(f"Stream-K: longest job {max(jobs)} steps, ideal speedup {whole / max(jobs):.2f}x")
    if extra:
        print(f"Giving everyone {base} extra steps would leave {extra} steps undone.")
        print(f"Workers 0 through {extra - 1} take one more step each.")
    for tile, begin, end in pieces:
        print(f"Worker {args.worker}, tile {tile}, K steps {begin} through {end - 1}")
    if not tail:
        print("Every wave is full. Splitting the last wave saves no steps.")
    elif not pieces:
        print(f"Worker {args.worker} has no work after the full waves.")
    if len(pieces) == 2:
        print("Keep two partial sums. The steps contribute to different output tiles.")
    print("The ideal speedup excludes communication and reduction costs.")


if __name__ == "__main__":
    main()
