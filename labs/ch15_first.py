"""Where does token 3 go after expert padding?

Read https://ita9naiwa.github.io/gpu-bible/chapters/ch15.html#ch15:histogram-scan
Run on any CPU with Python 3.9 or later. The scatter follows assignment order.
For GPU measurements, continue with labs/ch15/exp2_router_permute_align_b300.py.
"""

import argparse


# Each pair lists the two experts selected for one token.
ROUTES = [(1, 4), (1, 2), (4, 2), (1, 4)]
EXPERTS = 5
WEIGHTS = [0.75, 0.25]       # Routing weights for token 3.
OUTPUTS = {1: 4, 4: 12}      # First output column for token 3, by expert.


def main():
    parser = argparse.ArgumentParser(description="Trace two routes through a padded MoE.")
    parser.add_argument("--tile", type=int, choices=[1, 2, 4, 8, 16, 128], default=4,
                        help="rows per expert tile (default 4, use 1 for no padding)")
    tile = parser.parse_args().tile

    # The index in this list is the assignment ID. Its value is an expert ID.
    experts = [e for pair in ROUTES for e in pair]
    count = [0] * EXPERTS
    for e in experts:
        count[e] += 1
    assert count == [0, 3, 2, 0, 3]

    # Exclusive scan of the rounded counts. Empty experts consume no tiles.
    starts = []
    total = 0
    for rows in count:
        starts.append(total)
        total += ((rows + tile - 1) // tile) * tile

    # Use the first invalid assignment ID as the padding sentinel.
    sentinel = len(experts)
    slots = [sentinel] * total
    cursor = starts.copy()
    for assignment, e in enumerate(experts):
        slots[cursor[e]] = assignment
        cursor[e] += 1
    real = [a for a in slots if a != sentinel]
    assert sorted(real) == list(range(len(experts)))
    print(f"Expert counts {count}, padded starts {starts}")
    print(f"{len(real)} assignments in {total} slots, {total - len(real)} padding rows")

    # Recover the token and its routing slot from the assignment ID.
    found = []
    result = 0
    prefix_result = 0
    for row, assignment in enumerate(slots):
        if assignment == sentinel:
            continue
        token, route = divmod(assignment, len(ROUTES[0]))
        if token != 3:
            continue
        e = experts[assignment]
        value = WEIGHTS[route] * OUTPUTS[e]
        found.append(row)
        result += value
        if row < len(experts):  # Deliberately wrong if padding separates groups.
            prefix_result += value
        print(f"Slot {row} holds assignment {assignment}, expert {e}, contribution {value:g}")

    reference = sum(w * OUTPUTS[e] for w, e in zip(WEIGHTS, ROUTES[3]))
    assert result == reference == 6
    if tile == 4:
        assert found == [2, 10] and prefix_result == 3
    if tile == 1:
        assert found == [2, 7] and prefix_result == 6
    print(f"Token 3 with the sentinel check: {result:g}")
    print(f"Token 3 using only the first {len(experts)} slots: {prefix_result:g}")
    missed = [row for row in found if row >= len(experts)]
    if missed:
        print(f"Padding occurs between experts. The prefix check drops real rows {missed}.")
    else:
        print("Both contributions fit in the prefix this time. Try --tile 4.")


if __name__ == "__main__":
    main()
