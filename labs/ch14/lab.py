"""Trace a ring all-reduce on the CPU with Python 3.9 or later.

https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:collectives
For a single-GPU model of communication overhead, see labs/ch14/cute.py.

python3 labs/ch14/lab.py
python3 labs/ch14/lab.py --ranks 8
"""

import argparse


BUFFER_BYTES = 2_000_000_000


def ring(inputs, add_during_gather=False):
    """Each integer traces one element of an equally sized chunk."""
    n = len(inputs)
    data = [row.copy() for row in inputs]
    sent = [0] * n
    chunk_bytes = BUFFER_BYTES // n
    trace = []
    for phase in ("reduce-scatter", "all-gather"):
        # Rank r starts by reducing chunk r. After n-1 hops, it owns
        # the sum of chunk (r+1) % n and starts the gather with that sum.
        first = 0 if phase == "reduce-scatter" else 1
        for step in range(n - 1):
            # Take every outgoing snapshot before updating any receiver.
            messages = []
            for rank in range(n):
                chunk = (rank + first - step) % n
                value = data[rank][chunk]
                messages.append((chunk, value))
                sent[rank] += chunk_bytes
                if rank == 0:
                    trace.append((phase, chunk, value))

            for sender, (chunk, value) in enumerate(messages):
                receiver = (sender + 1) % n
                if phase == "reduce-scatter" or add_during_gather:
                    data[receiver][chunk] += value
                else:
                    data[receiver][chunk] = value
    return data, sent, trace


def main():
    parser = argparse.ArgumentParser(description="Follow rank 0 around a ring.")
    parser.add_argument("--ranks", type=int, choices=(2, 4, 8), default=4,
                        help="split a 2 GB buffer into this many chunks")
    n = parser.parse_args().ranks
    # One decimal place per rank makes each contribution visible.
    inputs = [[(j + 1) * 10**rank for j in range(n)] for rank in range(n)]
    expected = [sum(column) for column in zip(*inputs)]
    data, sent, trace = ring(inputs)
    assert all(row == expected for row in data)
    expected_bytes = 2 * (n - 1) * (BUFFER_BYTES // n)
    assert all(count == expected_bytes for count in sent)

    for phase, chunk, value in trace:
        print(f"{phase:14} rank 0 sends chunk {chunk} with value {value}")
    print("Final values on every rank:", data[0])
    print(f"Each rank sends {len(trace)} chunks of {BUFFER_BYTES // n // 10**6} MB"
          f" = {sent[0] / 10**9:g} GB.")

    # Break the second phase deliberately. Rank 1 still has its own
    # original contribution to chunk 1 when rank 0 sends the complete sum.
    wrong, _, _ = ring(inputs, add_during_gather=True)
    assert wrong[1][1] == expected[1] + inputs[1][1]
    print(f"Adding during all-gather gives rank 1 {wrong[1][1]} for chunk 1.")
    print(f"Its original {inputs[1][1]} was already in the sum {expected[1]}.")


if __name__ == "__main__":
    main()
