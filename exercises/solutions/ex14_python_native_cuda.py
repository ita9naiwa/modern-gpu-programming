# -*- coding: utf-8 -*-
"""ex14: Python-native CUDA tools — Chapter 13 (`ch14` semantic ID) solution module (pure Python).

Matches `exercises/problems/ex14_python_native_cuda.md` and Chapter 13 (`chapters/ch13.tex`).
GPU execution counterparts live in `labs/ch14_python_native_cuda.py` and `labs/ch14_cute_twins_b300.py`.
"""
import math


# ---------------------------------------------------------------------------------------
# Problem 1. HBM bytes and FLOP/B per element of fused add + RMSNorm
# ---------------------------------------------------------------------------------------
def b1_fused_traffic():
    """Bytes per element: read x (2 B), read r (2 B), write h (2 B), write y (2 B). Total 8 B.
    FLOP per element: 6. Both counts come from the code model of the fused kernel in Chapter 13."""
    bytes_per_elem = 2 + 2 + 2 + 2
    flop_per_elem = 6
    return {"bytes_per_elem": bytes_per_elem, "flop_per_elem": flop_per_elem,
            "flop_per_byte": flop_per_elem / bytes_per_elem}


# ---------------------------------------------------------------------------------------
# Problem 2. Bytes of the A and B tiles in the GEMM stages (bf16, 3 stages)
# ---------------------------------------------------------------------------------------
def b2_stage_bytes(bm=128, bn=256, bk=64, elem_bytes=2, stages=3):
    """One stage holds one A tile (bm x bk) and one B tile (bk x bn). Multiply by the number of stages."""
    per_stage = (bm * bk + bk * bn) * elem_bytes      # 8,192 + 16,384 elements, 2 B each
    total = per_stage * stages
    return {"per_stage_bytes": per_stage, "total_bytes": total, "total_kib": total / 1024}


# ---------------------------------------------------------------------------------------
# Problem 3. Elements that a load without a mask reads outside D (D = 4000, BLOCK = 4096)
# ---------------------------------------------------------------------------------------
def b3_out_of_range(m=4096, d=4000, block=4096, elem_bytes=2):
    """Each row reads block - d columns outside D. For m rows, the count is m x (block - d) elements."""
    per_row = block - d
    elements = m * per_row
    return {"per_row": per_row, "elements": elements, "bytes": elements * elem_bytes}


# ---------------------------------------------------------------------------------------
# Problem 4. Number of blocks for a 1-D vector add (coding: ceiling division)
# ---------------------------------------------------------------------------------------
def b4_blocks(n=50000, block=256):
    """Number of blocks = ceil(n / block). The integer form (n + block - 1) // block gives the same value."""
    return (n + block - 1) // block


# ---------------------------------------------------------------------------------------
# Problem 5. cuTile tile sizes must be powers of 2 (round D up)
# ---------------------------------------------------------------------------------------
def b5_next_pow2(d):
    """The smallest power of 2 that is greater than or equal to d."""
    return 1 << (d - 1).bit_length()


def b5_padding(d):
    """Tile columns that are not real columns of the row: next_pow2(d) - d."""
    return b5_next_pow2(d) - d


# ---------------------------------------------------------------------------------------
# Problem 6. Arithmetic intensity of one tile (per k step)
# ---------------------------------------------------------------------------------------
def b6_tile_ai(bm=128, bn=256):
    """One k step: FLOP = 2 x bm x bn x bk, bytes read = (bm + bn) x bk x 2.
    The factor bk cancels, so the value is bm x bn / (bm + bn)."""
    return bm * bn / (bm + bn)


if __name__ == "__main__":
    print(b1_fused_traffic())
    print(b2_stage_bytes())
    print(b3_out_of_range())
    print(b4_blocks(), b5_next_pow2(4000), b5_next_pow2(5000), b5_padding(5000), round(b6_tile_ai(), 3))
    print("math check:", math.isclose(b6_tile_ai(), 128 * 256 / 384))
