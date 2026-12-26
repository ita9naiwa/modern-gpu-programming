"""Follow a pair of values through the RMSNorm kernels with standard Python.

python3 kernels/rmsnorm/trace.py
python3 kernels/rmsnorm/trace.py --width 33
python3 kernels/rmsnorm/trace.py --width 2051 --stage vector
python3 kernels/rmsnorm/trace.py --width 4096 --first 257 --other 32
"""
import argparse
import math
import struct


EPS = 1e-6
# Threads cooperating on a row, consecutive values per thread per step.
LAYOUTS = {"naive": (1, 1), "warp": (32, 1), "block": (256, 1), "vector": (256, 8)}


def bf16(value):
    """Round a finite FP32 value to the nearest BF16, resolving ties to even."""
    bits, = struct.unpack(">I", struct.pack(">f", value))
    high, low = divmod(bits, 65536)
    if low > 32768 or (low == 32768 and high % 2):
        high += 1
    return struct.unpack(">f", struct.pack(">I", high << 16))[0]


def visits(width, stage):
    """Yield (column, step, thread within the row, position within a pack)."""
    threads, pack = LAYOUTS[stage]
    span = threads * pack
    for step in range((width + span - 1) // span):
        for thread in range(threads):
            base = step * span + thread * pack
            for j in range(pack):
                if base + j < width:
                    yield base + j, step, thread, j


def trace(row, stage):
    """Model ownership and the two reduction levels. Sums here use Python floats."""
    threads, _ = LAYOUTS[stage]
    owners = {}
    local = [0.0] * threads
    for col, step, thread, j in visits(len(row), stage):
        assert col not in owners
        owners[col] = (step, thread, j)
        local[thread] += row[col] ** 2
    assert len(owners) == len(row)
    slots = [sum(local[i:i + 32]) for i in range(0, threads, 32)]
    scale = 1 / math.sqrt(sum(slots) / len(row) + EPS)
    return owners, slots, scale


def split_bf16(x, r, w):
    """Model the two calls. The second reads the BF16 result of the first."""
    h = [bf16(a + b) for a, b in zip(x, r)]
    _, _, scale = trace(h, "vector")
    y = [bf16(value * scale * weight) for value, weight in zip(h, w)]
    return h, scale, y


def fused_bf16(x, r, w):
    """Keep a private copy of each rounded sum across the reduction."""
    width = len(x)
    threads, _ = LAYOUTS["vector"]
    saved = [{} for _ in range(threads)]
    local = [0.0] * threads
    h, y = [None] * width, [None] * width
    for col, tile, tid, j in visits(width, "vector"):
        hq = bf16(x[col] + r[col])
        h[col] = hq
        saved[tid][tile, j] = hq
        local[tid] += hq * hq

    slots = [sum(local[i:i + 32]) for i in range(0, threads, 32)]
    scale = 1 / math.sqrt(sum(slots) / width + EPS)
    for col, tile, tid, j in visits(width, "vector"):
        y[col] = bf16(saved[tid][tile, j] * scale * w[col])
    return h, scale, y


def rounding_probe(width, first, other, stage):
    """Two exactly representable BF16 inputs whose sum lies halfway between values."""
    x, r, w = [0] * width, [0] * width, [1] * width
    x[first], r[first], x[other] = 1, 1 / 256, 1
    model = split_bf16 if stage == "split" else fused_bf16
    h, scale, y = model(x, r, w)
    print(f"{stage}: D={width} x[{first}]+r[{first}]=1.00390625 h[{first}]={h[first]:g}")
    print(f"  scale={scale:.8f} y[{first}]={y[first]}")

    # Deliberate bug: store the rounded sum but normalize the unrounded one.
    raw = x[first] + r[first]
    wrong_scale = 1 / math.sqrt((raw * raw + 1) / width + EPS)
    print(f"  unrounded: scale={wrong_scale:.8f} y[{first}]={bf16(raw * wrong_scale)}")


def main():
    parser = argparse.ArgumentParser(description="Follow two columns through RMSNorm")
    parser.add_argument("--width", type=int, default=5)
    parser.add_argument("--stage", choices=[*LAYOUTS, "split", "fused"],
                        help="default: four plain kernels. split and fused test BF16 rounding.")
    parser.add_argument("--first", type=int, default=0, help="first nonzero column")
    parser.add_argument("--other", type=int, help="other nonzero column (default: last)")
    args = parser.parse_args()
    width, first = args.width, args.first
    other = width - 1 if args.other is None else args.other
    if first == other or min(first, other) < 0 or max(first, other) >= width:
        parser.error("choose two distinct columns inside the row")
    if args.stage in ("split", "fused"):
        rounding_probe(width, first, other, args.stage)
        return
    row = [0] * width
    row[first], row[other] = 3, 4
    if args.stage == "naive":
        _, slots, scale = trace(row, "naive")
        total = sum(slots)
        result = row[first] * scale
        inputs = (str(row) if width <= 8 else
                  f"{width} values, x[{first}] = 3, x[{other}] = 4, rest zero")
        print(f"Input: {inputs}  (all weights = 1)")
        print(f"Sum of squares = {total:g}")
        print(f"Mean square    = {total:g} / {width} = {total / width:.8g}")
        print(f"Scale          = 1 / sqrt({total / width:.8g} + {EPS:g}) = {scale:.8f}")
        print(f"y[{first}] = {row[first]} * scale = {result:.8f}  (BF16: {bf16(result)})")
        return
    print(f"RMSNorm over {width} columns, all weights = 1")
    print(f"x[{first}] = 3, x[{other}] = 4, all other inputs = 0")
    for stage in ([args.stage] if args.stage else LAYOUTS):
        owners, slots, scale = trace(row, stage)
        assert sum(slots) == 25
        result = row[first] * scale
        threads, pack = LAYOUTS[stage]
        print(f"\n{stage} | y[{first}]={result:.8f} -> BF16 {bf16(result)}")
        for col in (first, other):
            step, thread, j = owners[col]
            warp, lane = divmod(thread, 32)
            group = f" (warp {warp}, lane {lane})" if threads > 1 else ""
            index = f", pack index j={j}" if pack > 1 else ""
            print(f"  col {col}: step {step}, thread {thread}{group}{index}")
        if threads > 1:
            print(f"  Sum of squares by warp: {slots}")
        print(f"  Total = {sum(slots):g} over {width} columns, scale={scale:.8f}")


if __name__ == "__main__":
    main()
