"""ex06: Shared-memory banks, conflict degree, and padding vs cute.make_swizzle(B, M, S) (solution module).

Problem file: ../problems/ex06_swizzle_banks.md
The swizzle definition matches `cute.make_swizzle(B, M, S)` in `cutlass.cute` (composable via `make_composed_layout`):
offset ^ ((offset & yyy_msk) >> S), where
  bit_msk = (1 << B) - 1 and yyy_msk = bit_msk << (M + max(0, S)). If S < 0, the shift goes left.
Bank model: 32 banks × 4 B each. If several lanes read the same 4 B word, the hardware broadcasts it, which is not a conflict.
Different words in the same bank are serialized, one after another.
This file does address arithmetic only. It does not measure a GPU.
"""
from __future__ import annotations

NUM_BANKS, BANK_BYTES = 32, 4


# ---------------------------------------------------------------- Problem 1
def bank_of(byte_addr: int) -> int:
    """bank = (byte_addr // 4) % 32.

    Examples: address 0 gives bank 0. Address 128 gives bank 0. Address 132 gives bank 1. Address 4 × 33 gives bank 1.
    """
    return (byte_addr // BANK_BYTES) % NUM_BANKS


# ---------------------------------------------------------------- Problem 2
def conflict_degree(byte_addrs: list, access_bytes: int = 4) -> int:
    """For one SMEM request, the largest number of different words that land in the same bank.

    This value is the number of wavefronts needed (at least 1).
    If access_bytes is 16, one lane uses 4 banks. Real hardware handles 16 B accesses in quarter-warp groups.
    This function takes as input only the addresses that arrive in one phase.
    Example: a column read of a Float32 32 × 32 `SmemAllocator` tile, `tile[r, c]`, with r = lane (`arch.thread_idx()`). The address is 4 × (32r + c).
    All lanes land in bank c, so the degree is 32-way.
    """
    words = {}
    for a in byte_addrs:
        for w in range(a // BANK_BYTES, (a + access_bytes - 1) // BANK_BYTES + 1):
            words.setdefault(w % NUM_BANKS, set()).add(w)
    return max(len(v) for v in words.values())


def column_read_addrs(rows: int, row_elems: int, elem_bytes: int, col: int = 0, pad: int = 0) -> list:
    return [(r * (row_elems + pad) + col) * elem_bytes for r in range(rows)]


# ---------------------------------------------------------------- Problem 3
def padded_row_stride(rows: int, row_elems: int, elem_bytes: int = 4, max_pad: int = 32) -> int:
    """Find the smallest pad that makes a column read conflict-free (degree 1). Return the padded row stride in elements.

    float 32 × 32: pad 0 gives 32-way. Pad 1 gives row stride 33, so bank = (33r + c) % 32 = (r + c) % 32.
    All lanes land in different banks, so the read is 1-way.
    Cost: each row uses 4 B more (32 × 33 × 4 = 4224 B, which is 3.1% more).
    Also, the 16 B alignment breaks, so `128-bit CopyUniversalOp` and PTX `ldmatrix` cannot use this layout.
    """
    for pad in range(max_pad + 1):
        if conflict_degree(column_read_addrs(rows, row_elems, elem_bytes, 0, pad), elem_bytes) == 1:
            return row_elems + pad
    raise ValueError("no pad found")


# ---------------------------------------------------------------- Problem 4
def swizzle_offset(B: int, M: int, S: int, offset: int) -> int:
    """CuTe Python `cute.make_swizzle(B, M, S)` XOR rule: XOR the YYY bits of the offset into the ZZZ bits.

    Bit layout (S > 0): 0b....YYY....ZZZ.... ZZZ is at bits [M, M+B). YYY is at bits [M+S, M+S+B).
    make_swizzle(3, 3, 3) (fp16, 128 B rows, 16 B chunks): yyy_msk = 7 << 6 = 0x1C0.
       Offset 64 (row 1, chunk 0) gives 64 ^ (64 >> 3) = 72.
       Offset 192 (row 3) gives 192 ^ 24 = 216.
       Offset 448 (row 7) gives 448 ^ 56 = 504.
    make_swizzle(5, 0, 5) (fp32 32 × 32): yyy_msk = 31 << 5. The offset 32r + c becomes 32r + (c ^ r).
    """
    assert abs(S) >= B and M >= 0 and B >= 0
    yyy = ((1 << B) - 1) << (M + max(0, S))
    return offset ^ ((offset & yyy) >> S) if S >= 0 else offset ^ ((offset & yyy) << -S)


# ---------------------------------------------------------------- Problem 5
def swizzled_column_addrs(B: int, M: int, S: int, rows: int, row_elems: int, elem_bytes: int, col_elem: int) -> list:
    """Byte addresses of the physical positions after `make_swizzle(B, M, S)`, for the logical position (row r, element col_elem). r = 0..rows-1."""
    return [swizzle_offset(B, M, S, r * row_elems + col_elem) * elem_bytes for r in range(rows)]


def swizzle_conflict_degree(B: int, M: int, S: int, rows: int, row_elems: int, elem_bytes: int, col_elem: int,
                            access_bytes: int) -> int:
    return conflict_degree(swizzled_column_addrs(B, M, S, rows, row_elems, elem_bytes, col_elem), access_bytes)


# ---------------------------------------------------------------- Problem 6
def swizzle_is_bijection(B: int, M: int, S: int, n: int) -> bool:
    """Is `make_swizzle(B, M, S)` a permutation of [0, n)? The XOR value depends only on YYY, and YYY does not change.
    So the swizzle is always an involution: applying it twice gives the original offset.

    The result is true when n is a multiple of 2^(M+|S|+B). When S ≥ 0, a multiple of 2^(M+B) is enough.
    """
    return sorted(swizzle_offset(B, M, S, o) for o in range(n)) == list(range(n))


def is_involution(B: int, M: int, S: int, n: int) -> bool:
    return all(swizzle_offset(B, M, S, swizzle_offset(B, M, S, o)) == o for o in range(n))


# ---------------------------------------------------------------- Problem 7
def ldmatrix_phase_degree(B: int, M: int, S: int, row_elems: int, chunk: int, rows: int = 8, elem_bytes: int = 2) -> int:
    """One PTX `ldmatrix` phase (hardware warp-matrix load): it reads 8 rows of 16 B chunks (8 fp16 values each) at the same time. The logical chunk of row r is `chunk`.

    make_swizzle(3, 3, 3) with row_elems = 64 (128 B rows): any chunk gives 1-way.
    No swizzle (B = 0): 8-way.
    [Bug scenario] If you use the same make_swizzle(3, 3, 3) on a tile with row_elems = 128 (256 B rows), the row bits start at bit 7 of the element offset.
    yyy_msk (bits 6 to 8) then catches only 2 row bits (r0 and r1). So row r and row r + 4 use the same chunk, which gives 2-way.
    """
    addrs = [swizzle_offset(B, M, S, r * row_elems + chunk * 8) * elem_bytes for r in range(rows)]
    return conflict_degree(addrs, 16)
