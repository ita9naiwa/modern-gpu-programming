"""Trace one mbarrier phase for two BF16 TMA loads on the CPU.

Read https://ita9naiwa.github.io/gpu-bible/chapters/ch08.html#ch07:mbarrier
Then try the TMA loads in labs/ch08_tma_pipeline_cute_b300.py on a GPU.
"""

import argparse
from dataclasses import dataclass


TILE_BYTES = 64 * 64 * 2


@dataclass
class Barrier:
    # init(1) expects one arrival from a thread in each phase.
    pending: int = 1
    tx: int = 0
    parity: int = 0

    def arrive_and_expect(self, size):
        self.tx += size
        self.pending -= 1
        self.check_phase()

    def complete_tx(self, size):
        self.tx -= size
        self.check_phase()

    def check_phase(self):
        if self.pending == 0 and self.tx == 0:
            self.parity ^= 1
            self.pending = 1

    def ready(self, old_parity):
        return self.parity != old_parity


def trace(expect, a_first):
    bar = Barrier()
    # Track actual deliveries independently of the number promised to the barrier.
    delivered = 0
    events = ["A", "producer", "B"] if a_first else ["producer", "A", "B"]
    print(f"Two 64 x 64 BF16 tiles, {TILE_BYTES} B each. Promised {expect} B.")
    print("Event       pending  tx (B)  parity  delivered (B)  wait(0)")
    for event in ["init"] + events:
        if event == "producer":
            bar.arrive_and_expect(expect)
        elif event in ("A", "B"):
            delivered += TILE_BYTES
            bar.complete_tx(TILE_BYTES)

        ready = bar.ready(0)
        print(f"{event:10} {bar.pending:8} {bar.tx:7} {bar.parity:7} "
              f"{delivered:14}  {ready}")
        if event == "A" and a_first:
            assert (bar.pending, bar.tx, ready) == (1, -TILE_BYTES, False)
            print("  A arrived before the byte count. The producer still owes an arrival.")
        if ready:
            assert bar.pending == 1 and bar.tx == 0 and delivered == expect
            if delivered < 2 * TILE_BYTES:
                print("Too early. The promise is met, but B is missing. Stop before reading.")
                return "early"
            print("Safe to read. Both tiles arrived and the barrier reset for reuse.")
            return "ready"

    assert delivered == 2 * TILE_BYTES and bar.pending == 0
    assert bar.tx == expect - delivered
    print(f"Stalled. Both tiles arrived but the barrier still expects {bar.tx} B.")
    return "stalled"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", type=int, default=2 * TILE_BYTES,
                        choices=(TILE_BYTES, 2 * TILE_BYTES, 4 * TILE_BYTES),
                        help="bytes promised by the producer for this phase")
    parser.add_argument("--a-first", action="store_true",
                        help="deliver A before the producer registers its byte count")
    args = parser.parse_args()
    result = trace(args.expect, args.a_first)
    expected = {TILE_BYTES: "early", 2 * TILE_BYTES: "ready", 4 * TILE_BYTES: "stalled"}
    assert result == expected[args.expect]


if __name__ == "__main__":
    main()
