"""Chapter 4. Which tile can a thread safely read after wait_group?

https://ita9naiwa.github.io/gpu-bible/chapters/ch04.html#ch03:p04
Next GPU labs: labs/ch04_vec_add_cute_b300.py and labs/ch04_ptx_inline_fence.cu

Run on a CPU with Python 3.9 or later:
    python3 ch04_first.py
    python3 ch04_first.py --skip-empty
    python3 ch04_first.py --wait 3
    python3 ch04_first.py --skip-empty --wait 0
"""

import argparse

TILES = 8
STAGES = 4


def trace(wait, skip_empty):
    """Model one issuing thread. Every iteration waits before the next issue."""
    # The prologue commits one group per tile for tiles 0, 1 and 2.
    groups = list(range(STAGES - 1))
    for tile in range(TILES):
        # Only the newest 'wait' groups may still be pending.
        boundary = max(0, len(groups) - wait)
        ready = [t for t in groups[:boundary] if t is not None]
        pending = [t for t in groups[boundary:] if t is not None]
        safe = tile in ready

        # Independently check how many groups follow the required tile.
        newer = len(groups) - groups.index(tile) - 1
        assert safe == (newer >= wait)
        assert len(ready) + len(pending) == min(TILES, len(groups))
        yield tile, len(groups), len(ready), len(pending), safe

        # The block synchronizes after each wait. Assume all threads follow
        # this same schedule. An empty commit advances the group count.
        nxt = tile + STAGES - 1
        if nxt < TILES:
            groups.append(nxt)
        elif not skip_empty:
            groups.append(None)


def first_unsafe(rows):
    return next((tile for tile, _, _, _, safe in rows if not safe), None)


def main():
    parser = argparse.ArgumentParser(description="Trace a four-stage cp.async pipeline.")
    parser.add_argument("--wait", type=int, choices=range(4), default=2,
                        help="Number of recent groups allowed to remain unfinished")
    parser.add_argument("--skip-empty", action="store_true",
                        help="Stop committing once all real copies have been issued")
    args = parser.parse_args()

    assert first_unsafe(trace(2, False)) is None
    assert first_unsafe(trace(2, True)) == 6
    assert first_unsafe(trace(3, False)) == 0
    assert first_unsafe(trace(0, True)) is None
    assert [row[3] for row in trace(2, False)] == [2, 2, 2, 2, 2, 2, 1, 0]

    rows = list(trace(args.wait, args.skip_empty))
    print(f"wait_group {args.wait}, empty commits: {not args.skip_empty}")
    print("tile  commits  real tiles ready  possibly pending  safe to read?")
    for tile, commits, ready, pending, safe in rows:
        verdict = "yes" if safe else "not guaranteed"
        print(f"{tile:4}  {commits:7}  {ready:16}  {pending:16}  {verdict}")

    bad = first_unsafe(rows)
    if bad is None:
        print("Every tile is guaranteed ready at its wait.")
        if args.wait == 0:
            print("Each wait drains all earlier groups, limiting overlap.")
    else:
        _, commits, ready, _, _ = rows[bad]
        print(f"First unsafe tile: {bad}. Need {bad + 1} ready, guaranteed {ready}.")
        print(f"Newer groups at this wait: {commits - bad - 1}. Need at least {args.wait}.")
        if bad == 0:
            print("The prologue commits three groups. Waiting with N=3 can leave all three pending.")
        else:
            print("Commits stopped at eight. Repeating the wait gives no stronger guarantee.")


if __name__ == "__main__":
    main()
