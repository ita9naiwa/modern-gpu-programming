"""Run python3 one_row.py to see how the last input changes the first output."""
from math import sqrt


def rmsnorm(row):
    total = 0
    for value in row:
        total += value * value

    scale = 1 / sqrt(total / len(row) + 1e-6)
    return [value * scale for value in row]  # All weights are 1.


if __name__ == "__main__":
    for last in (0, 4):
        row = [3, 0, 0, 0, last]
        y = rmsnorm(row)
        print(f"{row}  ->  y[0] = {y[0]:.5f}")
