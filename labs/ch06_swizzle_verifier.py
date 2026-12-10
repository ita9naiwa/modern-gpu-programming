#!/usr/bin/env python3
"""
===============================================================================
[Chapter 06 Lab] Shared memory 32-bank model and CuTe `Swizzle<B,M,S>` bit checker
===============================================================================

Shared memory (SMEM) is split into 32 banks. In one wavefront, each bank gives out one 4-byte word.
When threads of one warp ask for different words in the same bank, the reads run one after another.
This is a bank conflict. This file counts bank conflicts on the CPU. It also shows how the XOR
`Swizzle<B,M,S>` of CuTe removes them.

Learning objectives
1. Implement the bit rule of `Swizzle<B,M,S>` the same way as the CUTLASS header (cute/swizzle.hpp).
     yyy_mask = ((1<<B)-1) << (M + max(0,S))
     zzz_mask = ((1<<B)-1) << (M - min(0,S))
     apply(x) = x ^ ((x & yyy_mask) >> S)      (S >= 0; if S < 0, shift left)
   In short, the swizzle moves B YYY bits by S places and XORs them into B ZZZ bits.
   It keeps the low M bits unchanged, so 16 B vector units stay whole.
2. Prove by enumeration that the swizzle is a one-to-one mapping inside its period, and that
   applying it twice restores the input (it is self-inverse). This is why one function can build
   both the write address and the read address.
3. Count the bank conflict ways of row, column and ldmatrix accesses with the 32-bank model
   (bank = (byte_addr / 4) % 32). Compare no swizzle, padding (+4 B and +16 B), Swizzle<1,3,3>,
   <2,3,3> and <3,3,3> (on fp16 element offsets, these give the 16 B unit pattern of the TMA
   32 B, 64 B and 128 B swizzles), and Swizzle<5,2,5> for 4 B column access.
4. Print the results as a conflict matrix. Pin the exact values with assert.

How to run
    python3 ch06_swizzle_verifier.py
  - Uses only the standard library. The torch, triton and cutlass imports are wrapped in try/except.
    If they are missing, the script prints only the GPU path message. If the last line
    `ALL CHECKS PASSED` appears, the exit code is 0.

What the output means
  - A number in the conflict matrix is the "ways": how many different words the busiest bank
    serves in one wavefront. 1 = no conflict. 8 = 8-way (throughput is 1/8).
    The ldmatrix column uses 8 rows x 16 B in one phase (= 128 B, ideally one wavefront).
    The script tries every 16 B chunk position j = 0..7 and prints the worst value.
  - "swizzled chunk grid": where each logical (row, 16 B chunk) lands physically. Each row
    permutes its chunks. In each column, all 8 values must also differ. Then ldmatrix reads
    8 rows without conflict.
===============================================================================
"""

from __future__ import annotations

import sys
from collections import defaultdict
from typing import Callable, Dict, List, Sequence, Tuple

# This CPU checker does not need GPU libraries. If they are installed, the script only reports them.
try:  # pragma: no cover
    import torch  # type: ignore
except Exception:
    torch = None  # type: ignore
try:  # pragma: no cover
    import triton  # type: ignore
except Exception:
    triton = None  # type: ignore
try:  # pragma: no cover
    import cutlass  # type: ignore
except Exception:
    cutlass = None  # type: ignore


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# -----------------------------------------------------------------------------
# 1. Exact bit model of Swizzle<B,M,S> (cute/swizzle.hpp)
# -----------------------------------------------------------------------------
class Swizzle:
    """Swizzle<BBits, MBase, SShift>.

        0bxxxxxxxxxxxxxxxYYYxxxxxxxZZZxxxx
                                      ^--^  MBase  : number of low bits that stay unchanged
                         ^-^       ^-^      BBits  : width of each mask
                           ^---------^      SShift : distance that YYY moves right

    Why XOR? XOR can be undone. With one side (YYY) fixed, it is one-to-one on the other side (ZZZ).
    So chunks in the same row (same YYY) only swap places. No information is lost.
    """

    def __init__(self, bbits: int, mbase: int, sshift: int):
        assert mbase >= 0 and bbits >= 0, "MBase, BBits must be non-negative"
        assert abs(sshift) >= bbits, "abs(SShift) must be >= BBits (YYY and ZZZ must not overlap)"
        self.B, self.M, self.S = bbits, mbase, sshift
        bit_msk = (1 << bbits) - 1
        # yyy: bits that are read (usually the row number bits). zzz: bits that get mixed (usually the column chunk bits).
        self.yyy_mask = bit_msk << (mbase + max(0, sshift))
        self.zzz_mask = bit_msk << (mbase - min(0, sshift))

    def apply(self, x: int) -> int:
        y = x & self.yyy_mask
        # If S >= 0, move YYY right by S places. If S < 0, move it left by |S| places (CuTe uses shiftr).
        shifted = (y >> self.S) if self.S >= 0 else (y << -self.S)
        return x ^ shifted

    __call__ = apply

    @property
    def period(self) -> int:
        """Pattern period 2^(M+B+|S|), which includes YYY. Checking this range covers every YYY value."""
        return 1 << (self.M + self.B + abs(self.S))

    def __repr__(self) -> str:
        return f"Swizzle<{self.B},{self.M},{self.S}>"


def prove_swizzle_properties() -> None:
    print("\n=== [1] Prove the Swizzle<B,M,S> bit model ===")
    # Check directly against the sample mask values in the CUTLASS header
    s333 = Swizzle(3, 3, 3)
    check(s333.yyy_mask == 0b111000000 and s333.zzz_mask == 0b000111000, "Swizzle<3,3,3> masks")
    s243 = Swizzle(2, 4, 3)
    check(s243.yyy_mask == 0b11 << 7 and s243.zzz_mask == 0b11 << 4, "Swizzle<2,4,3> masks")
    s_neg = Swizzle(2, 1, -3)  # Negative shift: the YYY bits sit below the ZZZ bits
    check(s_neg.yyy_mask == 0b11 << 1 and s_neg.zzz_mask == 0b11 << 4, "negative shift masks")

    configs = [(b, m, s) for b in range(0, 4) for m in range(0, 5)
               for s in range(-5, 6) if abs(s) >= b]
    n = 0
    for (b, m, s) in configs:
        sw = Swizzle(b, m, s)
        per = sw.period
        img = [sw(x) for x in range(per)]
        # (a) One-to-one: inside one period, the outputs are a permutation.
        check(sorted(img) == list(range(per)), f"{sw} is not a bijection on [0,{per})")
        # (b) Self-inverse: apply(apply(x)) == x. The YYY bits do not change under apply, so the same value is XORed again.
        check(all(sw(sw(x)) == x for x in range(per)), f"{sw} is not an involution")
        # (c) High bits kept: offsets that differ by a multiple of the period follow the same pattern.
        check(all(sw(x + 3 * per) == sw(x) + 3 * per for x in range(0, per, max(1, per // 16))),
              f"{sw} changes bits above its period")
        # (d) Low M bits kept: 16 B vector units are not split.
        check(all((sw(x) & ((1 << m) - 1)) == (x & ((1 << m) - 1)) for x in range(per)), f"{sw} touches low M bits")
        n += 1
    print(f"  {n} (B,M,S) combinations: one-to-one inside the period, self-inverse, high and low bits kept  OK")

    # Meaning check: on fp16 element offsets, Swizzle<3,3,3> gives "16 B chunk index ^= row%8" (one row = 64 elements = 128 B)
    for row in range(16):
        for chunk in range(8):
            off = row * 64 + chunk * 8 + 5          # +5: the element position inside the chunk must stay the same
            want = row * 64 + (chunk ^ (row & 7)) * 8 + 5
            check(s333(off) == want, "Swizzle<3,3,3> == chunk ^= row%8")
    print("  Swizzle<3,3,3>(fp16 offset, row pitch 64 elem) == 16B-chunk ^= (row & 7)  OK")


# -----------------------------------------------------------------------------
# 2. 32-bank model
# -----------------------------------------------------------------------------
NUM_BANKS = 32
WORD = 4  # bank width (bytes)


def bank_of(byte_addr: int) -> int:
    return (byte_addr // WORD) % NUM_BANKS


def wavefronts(thread_addrs: Sequence[int], width: int) -> int:
    """Take the byte addresses that the threads of one SMEM instruction access. Each access is
    width consecutive bytes. Count the wavefronts that they need.

    Counting model (the phase model of section 2; this is an assumption, not an official NVIDIA
    rule. Check the real wavefront count with Nsight Compute):
      - If each access is 4 B, one phase has 32 threads. If 8 B, 16 threads. If 16 B, 8 threads
        (= 128 B per phase).
      - Inside a phase, the same word in the same bank is merged by broadcast. Only different
        words in the same bank run one after another.
      - Wavefronts of a phase = max over banks (number of different words that bank gets).
    Total wavefronts = sum over all phases. The ideal value with no conflict = number of phases.
    """
    per_phase = max(1, 128 // width)
    total = 0
    for p in range(0, len(thread_addrs), per_phase):
        words_per_bank: Dict[int, set] = defaultdict(set)
        for a in thread_addrs[p:p + per_phase]:
            for w in range(0, width, WORD):
                words_per_bank[bank_of(a + w)].add((a + w) // WORD)
        total += max(len(v) for v in words_per_bank.values())
    return total


def ways(thread_addrs: Sequence[int], width: int) -> float:
    """Conflict ways = actual wavefronts / ideal wavefronts. 1.0 means no conflict."""
    # Ideal value: assume that 128 B fits in one wavefront (this equals the phase count).
    ideal = max(1, -(-len(thread_addrs) // max(1, 128 // width)))
    return wavefronts(thread_addrs, width) / ideal


# -----------------------------------------------------------------------------
# 3. Storage scheme = (row pitch, swizzle) and the access patterns
# -----------------------------------------------------------------------------
class Scheme:
    """Logical (row, byte_col) to physical byte address.
    pitch_bytes : distance between rows in bytes (padding is written as a larger pitch)
    swz         : Swizzle to apply (None if there is none)
    unit_bytes  : unit of the offset that swz sees. 2 for fp16 element offsets, 1 for byte offsets.
                  (The CuTe Swizzle<3,3,3> pattern is defined on fp16 element offsets.)
    """

    def __init__(self, name: str, pitch_bytes: int, swz: Swizzle = None, unit_bytes: int = 2):
        self.name, self.pitch, self.swz, self.unit = name, pitch_bytes, swz, unit_bytes

    def addr(self, row: int, byte_col: int) -> int:
        lin = row * self.pitch + byte_col
        if self.swz is None:
            return lin
        # Linear byte address -> offset in units -> swizzle -> bytes again (the position inside a unit is kept)
        u, r = divmod(lin, self.unit)
        return self.swz(u) * self.unit + r


# Every scheme stores a logical tile of 32 rows x 128 B (= 64 fp16 values).
SCHEMES: List[Scheme] = [
    Scheme("no swizzle (pitch 128B)", 128),
    Scheme("padding +4B  (pitch 132B)", 132),
    Scheme("padding +16B (pitch 144B)", 144),
    Scheme("Swizzle<1,3,3> (32B pat.)", 128, Swizzle(1, 3, 3)),
    Scheme("Swizzle<2,3,3> (64B pat.)", 128, Swizzle(2, 3, 3)),
    Scheme("Swizzle<3,3,3> (128B pat.)", 128, Swizzle(3, 3, 3)),
    Scheme("Swizzle<5,2,5> (4B gran.)", 128, Swizzle(5, 2, 5), unit_bytes=1),
]


def row_access(s: Scheme, row: int = 0) -> float:
    """Row access: the 32 threads of a warp read 32 consecutive 4 B words of one row (same shape as a coalesced access)."""
    return ways([s.addr(row, 4 * t) for t in range(32)], 4)


def column_access(s: Scheme, col_byte: int = 0) -> float:
    """Column access: thread t reads 4 B of column col_byte in row t (transposed or vertical reads).
    Without a swizzle, the pitch of 128 B is 32 banks, so all 32 threads hit the same bank."""
    return ways([s.addr(t, col_byte) for t in range(32)], 4)


def ldmatrix_access(s: Scheme, chunk: int, row0: int = 0) -> float:
    """One ldmatrix matrix (8x8 fp16): thread i (0..7) gives the start address of 16 B chunk `chunk`
    in row row0+i. 8 threads x 16 B = 128 B = one phase. In the ideal case this is one wavefront."""
    return ways([s.addr(row0 + i, chunk * 16) for i in range(8)], 16)


def ldmatrix_worst(s: Scheme) -> float:
    """Worst ways over all chunk positions j = 0..7 and all four groups of 8 rows (0..3)."""
    return max(ldmatrix_access(s, j, g * 8) for j in range(8) for g in range(4))


def conflict_matrix(schemes: Sequence[Scheme]) -> List[Tuple[str, float, float, float]]:
    return [(s.name, row_access(s), column_access(s), ldmatrix_worst(s)) for s in schemes]


def print_conflict_matrix(title: str, rows: List[Tuple[str, float, float, float]]) -> None:
    print(f"\n[{title}]  value = bank conflict ways (1 = no conflict)")
    print(f"  {'scheme':<30} | {'row 4B':>7} | {'col 4B':>7} | {'ldmatrix 8x16B':>14}")
    print("  " + "-" * 68)
    for name, r, c, l in rows:
        print(f"  {name:<30} | {r:7.0f} | {c:7.0f} | {l:14.0f}")


def swizzled_chunk_grid(s: Scheme, rows: int = 8) -> List[List[int]]:
    """Physical chunk number inside the 128 B line where the logical (row, chunk) lands."""
    return [[(s.addr(r, c * 16) % 128) // 16 for c in range(8)] for r in range(rows)]


def print_chunk_grid(s: Scheme) -> None:
    print(f"\n  swizzled chunk grid, {s.name}: rows = row, columns = logical chunk, values = physical chunk (0..7)")
    for r, line in enumerate(swizzled_chunk_grid(s)):
        print(f"    row {r}: " + " ".join(str(v) for v in line))


def print_bit_trace(rows: int = 8, chunk: int = 0) -> List[Tuple[int, int]]:
    """Bit trace of Swizzle<3,3,3> on fp16 element offsets (row pitch 64 elements = 128 B).
    One ldmatrix phase reads 16 B chunk `chunk` of rows 0..7. For each row, print the offset bits, the YYY field
    (bits 6-8, the row), the field shifted into the ZZZ place (bits 3-5), the XOR result, and the banks of the 16 B."""
    s = Swizzle(3, 3, 3)
    print(f"\n[trace] Swizzle<3,3,3> on fp16 element offsets, one ldmatrix phase (rows 0..{rows - 1}, chunk {chunk})")
    print(f"  {'row':>3} {'offset (12 bits)':>17} {'YYY 6-8':>8} {'YYY>>3 into 3-5':>16} {'XOR result':>11} "
          f"{'banks before':>13} {'banks after':>12}")
    spans: List[Tuple[int, int]] = []
    for r in range(rows):
        off = r * 64 + chunk * 8                       # element offset of (row r, chunk)
        yyy = (off & s.yyy_mask) >> 6                  # bits 6..8
        shifted = ((off & s.yyy_mask) >> s.S) >> 3     # the same bits moved to bits 3..5
        phys = s.apply(off)
        before = (bank_of(2 * off), bank_of(2 * off) + 3)
        after = (bank_of(2 * phys), bank_of(2 * phys) + 3)
        spans.append(after)
        print(f"  {r:3d} {off:012b} {yyy:03b} {shifted:03b} {phys:012b} {before[0]:>6}-{before[1]:<3} {after[0]:>5}-{after[1]:<3}")
    return spans


# -----------------------------------------------------------------------------
# 4. TMA atom view: ldmatrix inside 8-row atoms with a pitch of 128, 64 or 32 B
# -----------------------------------------------------------------------------
def tma_atom_schemes() -> List[Scheme]:
    """TMA and WGMMA SW128, SW64 and SW32 make 8-row atoms with a row pitch of 128, 64 and 32 B.
    A narrower atom puts more rows into one 128 B line. So fewer XOR bits (row>>k) are enough.
      SW128 : pitch 128 B, Swizzle<3,3,3>  (YYY = 3 bits of the row)
      SW64  : pitch  64 B, Swizzle<2,3,3>  (YYY = 2 bits of row>>1)
      SW32  : pitch  32 B, Swizzle<1,3,3>  (YYY = 1 bit of row>>2)
    """
    return [
        Scheme("SW128 atom 8x128B none", 128),
        Scheme("SW128 atom 8x128B <3,3,3>", 128, Swizzle(3, 3, 3)),
        Scheme("SW64  atom 8x64B  none", 64),
        Scheme("SW64  atom 8x64B  <2,3,3>", 64, Swizzle(2, 3, 3)),
        Scheme("SW32  atom 8x32B  none", 32),
        Scheme("SW32  atom 8x32B  <1,3,3>", 32, Swizzle(1, 3, 3)),
    ]


def atom_ldmatrix_worst(s: Scheme) -> float:
    """Worst ways when one column chunk of the atom is read across 8 rows (chunk count = pitch / 16)."""
    nchunks = s.pitch // 16
    return max(ldmatrix_access(s, j, 0) for j in range(nchunks))


# -----------------------------------------------------------------------------
# 5. Demo and checks
# -----------------------------------------------------------------------------
def demo_conflict_matrices() -> None:
    print("\n=== [2] 32-bank conflict matrix (logical tile: 32 rows x 128 B) ===")
    rows = conflict_matrix(SCHEMES)
    print_conflict_matrix("Access of each scheme on a 128 B-pitch tile", rows)
    table: Dict[str, Tuple[float, float, float]] = {n: (r, c, l) for n, r, c, l in rows}

    # --- Pin the values that were derived by hand ---
    # No swizzle: rows are contiguous, so 1-way. Columns: pitch = 128 B = a multiple of 32 banks,
    #             so all 32 threads hit bank 0 (32-way).
    #             ldmatrix: the same 16 B chunk of 8 rows hits the same 4 banks (8-way).
    check(table["no swizzle (pitch 128B)"] == (1, 32, 8), table["no swizzle (pitch 128B)"])
    # Padding +4 B: row r starts at bank (r*33)%32 = r. The columns spread over all 32 banks (1-way).
    #               But a 16 B ldmatrix chunk (4 banks) shifts by only 1 bank per row, so neighbor rows overlap (4-way).
    #               (Also, pitch 132 B breaks 16 B alignment. ldmatrix and vector accesses are illegal, so real code cannot use it.)
    check(table["padding +4B  (pitch 132B)"] == (1, 1, 4), table["padding +4B  (pitch 132B)"])
    # Padding +16 B: each row shifts by 4 banks, so 8 rows cover all 32 banks exactly. ldmatrix is 1-way.
    #                But a 4 B column access spreads over only 8 banks, because each row shifts by 4 banks. 32 rows / 8 banks = 4-way.
    check(table["padding +16B (pitch 144B)"][2] == 1, "pad16 ldmatrix conflict-free")
    check(table["padding +16B (pitch 144B)"][1] == 4, "pad16 column is 4-way")
    # Swizzle<3,3,3>: the 8 rows hit different chunks, so ldmatrix is 1-way. Unlike padding, it wastes no SMEM.
    check(table["Swizzle<3,3,3> (128B pat.)"][2] == 1, "SW128 ldmatrix conflict-free")
    # Partial swizzle: with 1 XOR bit, 4 of the 8 rows share each chunk. With 2 XOR bits, 2 rows share each chunk. These give 4-way and 2-way.
    check(table["Swizzle<1,3,3> (32B pat.)"][2] == 4, "Swizzle<1,3,3> leaves 4-way")
    check(table["Swizzle<2,3,3> (64B pat.)"][2] == 2, "Swizzle<2,3,3> leaves 2-way")
    # A 16 B swizzle does not move the position of a 4 B word, so it fixes only part of the 4 B column access:
    #   <3,3,3>: the chunk repeats every 8 rows, so only 8 different start banks exist. 32/8 = 4-way
    #   <2,3,3>: only 4 chunks are mixed, so 8-way. <1,3,3>: 2 chunks, so 16-way
    check(table["Swizzle<3,3,3> (128B pat.)"][1] == 4, table["Swizzle<3,3,3> (128B pat.)"])
    check(table["Swizzle<2,3,3> (64B pat.)"][1] == 8 and table["Swizzle<1,3,3> (32B pat.)"][1] == 16, "partial col")
    # Swizzle<5,2,5> for 4 B units: word index (bits 2..6) ^= row (bits 7..11). The 32 rows of a column spread over 32 banks.
    check(table["Swizzle<5,2,5> (4B gran.)"][1] == 1 and table["Swizzle<5,2,5> (4B gran.)"][0] == 1,
          "Swizzle<5,2,5> fixes 4B column")
    # No scheme changes the row access. It only permutes data inside one row.
    check(all(v[0] == 1 for v in table.values()), "row access is always conflict-free")
    # Lesson: one scheme does not fix every access. Swizzle<5,2,5> fixes the 4 B column, but it splits
    # each 16 B chunk into 4 B pieces. That makes ldmatrix (16 B units) 4-way. So the M of a swizzle must match the access width.
    check(table["Swizzle<5,2,5> (4B gran.)"][2] == 4, "4B-granule swizzle breaks 16B ldmatrix")

    # --- chunk grid ---
    print_chunk_grid(Scheme("Swizzle<3,3,3>", 128, Swizzle(3, 3, 3)))
    g = swizzled_chunk_grid(Scheme("x", 128, Swizzle(3, 3, 3)))
    check(all(sorted(r) == list(range(8)) for r in g), "each row is a permutation of the chunks")
    check(all(sorted(g[r][c] for r in range(8)) == list(range(8)) for c in range(8)), "each column is a permutation too (= ldmatrix has no conflict)")
    spans = print_bit_trace()
    check(all(b[0] == 4 * r for r, b in enumerate(spans)), "after the swizzle, row r starts at bank 4r (banks 0-3, 4-7, ..., 28-31)")
    print("[worked] row, column and ldmatrix conflict matrix, chunk grid and bit trace checked OK")


def demo_tma_atoms() -> None:
    print("\n=== [3] ldmatrix with TMA 32B/64B/128B atoms ===")
    print(f"  {'atom':<30} | {'ldmatrix ways (worst chunk)':>28}")
    print("  " + "-" * 62)
    res: Dict[str, float] = {}
    for s in tma_atom_schemes():
        w = atom_ldmatrix_worst(s)
        res[s.name] = w
        print(f"  {s.name:<30} | {w:28.0f}")
    # Without a swizzle, a narrow atom puts many rows into one 128 B line, so they conflict (8 rows / (128/pitch) different positions).
    check(res["SW128 atom 8x128B none"] == 8, "no-swizzle 128B pitch: 8-way")
    check(res["SW64  atom 8x64B  none"] == 4, "no-swizzle 64B pitch: 4-way")
    check(res["SW32  atom 8x32B  none"] == 2, "no-swizzle 32B pitch: 2-way")
    # The matching swizzle of each atom is conflict-free.
    check(res["SW128 atom 8x128B <3,3,3>"] == 1, "SW128 conflict-free")
    check(res["SW64  atom 8x64B  <2,3,3>"] == 1, "SW64 conflict-free")
    check(res["SW32  atom 8x32B  <1,3,3>"] == 1, "SW32 conflict-free")
    print("[worked] SW128/SW64/SW32 atoms: with the matching Swizzle, ldmatrix is conflict-free OK")


def demo_exhaustive_ldmatrix() -> None:
    """Check that Swizzle<3,3,3> is conflict-free for each group of 8 rows, for any number of rows and any chunk position, on a large tile."""
    print("\n=== [4] Exhaustive check on a large tile ===")
    s = Scheme("SW128", 128, Swizzle(3, 3, 3))
    bad = 0
    n = 0
    for g in range(0, 256, 8):
        for j in range(8):
            n += 1
            if ldmatrix_access(s, j, g) != 1:
                bad += 1
    check(bad == 0, f"{bad} conflicting ldmatrix groups")
    print(f"  256 rows x 8 chunk positions = {n} ldmatrix 8x16B groups, all conflict-free")
    # stmatrix has the same address shape, so the result is the same. The same swizzle is self-inverse,
    # so the write and read addresses built by one function never mismatch.
    sw = Swizzle(3, 3, 3)
    check(all(sw(sw(x)) == x for x in range(1 << 12)), "write/read use the same swizzle")
    print("  stmatrix has the same address shape, so the result is the same. The swizzle is self-inverse, so the store and load address functions are equal")


# -----------------------------------------------------------------------------
# 6. GPU-only snippet (run on a GPU host)
# -----------------------------------------------------------------------------
CUDA_SNIPPET = r'''
// verified on NVIDIA B300 (cc 10.3), driver 580.178.04, CUDA 13.4 nvcc, torch 2.13.0+cu130, nvidia-cutlass-dsl 4.9.0; primary runnable CuTe Python kernels: labs/ch06_swizzle_cute_b300.py & labs/ch06_tma_wavefronts_cute_b300.py (inline-PTX C++ ref: ch06_swizzle_b300.cu)
// CUDA fragment that stores an fp16 tile [rows x 64] with Swizzle<3,3,3> and reads it with ldmatrix.
#include <cuda_fp16.h>
__device__ __forceinline__ int swz333(int elem_off) {
  return elem_off ^ ((elem_off & (0b111 << 6)) >> 3);   // yyy=bit6..8 -> zzz=bit3..5
}
__global__ void ldmatrix_demo(const half* g, half* out) {
  __shared__ __align__(128) half s[8 * 64];
  int t = threadIdx.x;                       // 32 threads
  for (int i = t; i < 8 * 64; i += 32) s[swz333(i)] = g[i];   // the write uses the same swizzle
  __syncwarp();
  // thread t gives the 16 B address of matrix row (t % 8) and chunk (t / 8)
  unsigned addr = __cvta_generic_to_shared(&s[swz333((t % 8) * 64 + (t / 8) * 8)]);
  unsigned r0, r1, r2, r3;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
  out[t] = __ushort_as_half((unsigned short)r0);
}
// Nsight Compute check: the L1 Wavefronts Shared Excessive value on the Source page must be 0.
// (The raw metric l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld is not on the docs page. It gives a value on B300 with ncu 2025.3.1. For another version, check it with ncu --query-metrics.)
'''


def gpu_path() -> None:
    have = [n for n, m in (("torch", torch), ("triton", triton), ("cutlass", cutlass)) if m is not None]
    if not have:
        print("\n[GPU path skipped] torch, triton or cutlass not found. Run labs/ch06_swizzle_cute_b300.py and "
              "labs/ch06_tma_wavefronts_cute_b300.py on B300 (logged in labs/ch06_*_cute_b300.log)")
    else:
        print(f"\n[GPU path available] found {have}. Run labs/ch06_swizzle_cute_b300.py for B300 GPU benchmarks")


def main() -> int:
    print(f"python = {sys.executable}")
    prove_swizzle_properties()
    demo_conflict_matrices()
    demo_tma_atoms()
    demo_exhaustive_ldmatrix()
    gpu_path()
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
