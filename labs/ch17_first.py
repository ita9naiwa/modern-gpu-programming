"""Which thread owns element 9?

Read https://ita9naiwa.github.io/gpu-bible/chapters/ch17.html#ch17:tt-divisibility
Run on any CPU with Python 3.9 or later. Model the two layouts in Experiment 4B.
For the compiler and GPU test, see labs/ch17/exp4_llvm_addrspace_align_vectorize_b300.py.
"""

import argparse


THREADS = 128
ELEMENTS = 1024
BF16_BYTES = 2
VECTOR_BYTES = 16


def owned_elements(thread, width):
    """Take width neighbors per thread, then advance by one CTA's worth."""
    indices = []
    for start in range(thread * width, ELEMENTS, THREADS * width):
        indices.extend(range(start, start + width))
    return indices


def main():
    parser = argparse.ArgumentParser(description="Trace one BF16 load through a layout.")
    parser.add_argument("--div", type=int, choices=[1, 16], default=16,
                        help="tt.divisibility on pointers and length (default 16)")
    parser.add_argument("--element", type=int, default=9,
                        help="element to locate, from 0 through 1023 (default 9)")
    args = parser.parse_args()
    if not 0 <= args.element < ELEMENTS:
        parser.error("--element must be between 0 and 1023")

    # Both builds use the same aligned array. Only the compiler guarantees change.
    # A pointer guarantee counts bytes. A length guarantee counts BF16 elements.
    vector = VECTOR_BYTES // BF16_BYTES
    aligned = args.div % VECTOR_BYTES == 0
    whole_groups = args.div % vector == 0
    # These two layouts match the archived builds. Other compilers can choose differently.
    width = vector if aligned and whole_groups else 1
    layouts = [owned_elements(t, width) for t in range(THREADS)]
    assert sorted(i for group in layouts for i in group) == list(range(ELEMENTS))

    # Invert the mapping and check it against the enumerated elements.
    group, within = divmod(args.element, width)
    iteration, thread = divmod(group, THREADS)
    owned = layouts[thread]
    assert owned[iteration * width + within] == args.element
    loads = len(owned) // width
    bits = width * BF16_BYTES * 8
    assert loads * bits == 128
    if args.element == 9:
        assert (thread, loads, bits) == ((1, 1, 128) if args.div == 16 else (9, 8, 16))

    print(f"tt.divisibility = {args.div}, sizePerThread = [{width}]")
    print(f"Element {args.element} is at byte {args.element * BF16_BYTES}")
    print(f"Thread {thread} in warp {thread // 32} owns {owned}")
    print(f"Loads per thread: {loads}, bits per load: {bits}")

    # Test a tempting shortcut: round the byte offset down to a vector boundary.
    first = args.element // vector * vector
    neighbors = list(range(first, first + vector))
    print(f"The aligned group spans elements {first} through {neighbors[-1]}.")
    if owned == neighbors:
        print(f"One wide load can start at byte {first * BF16_BYTES}.")
    else:
        print("The compiler lacks the alignment and length guarantees for this group.")
        print("The aligned group spans eight threads. Each owns only one of its values.")
        assert len({i % THREADS for i in neighbors}) == vector

    # Coalescing depends on all 32 lanes issuing one instruction together.
    # Assume the actual array starts on a 32-byte sector boundary in both runs.
    warp = layouts[:32]
    first_load = [i for lane in warp for i in lane[:width]]
    sectors = {i * BF16_BYTES // 32 for i in first_load}
    useful = len(first_load) * BF16_BYTES
    assert useful == len(sectors) * 32
    print(f"Warp 0, first load: {useful} bytes in {len(sectors)} full sectors")
    print("These accesses coalesce even when each lane loads a single BF16 value.")


if __name__ == "__main__":
    main()
