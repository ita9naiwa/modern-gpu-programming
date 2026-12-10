"""Calculation module for the Chapter 6 (`chapters/ch06.tex`) practice problems (plain Python, standard library only, no GPU needed).

Every number that the practice solutions of Chapter 6 print comes from a function in this file.
Practice numbers follow the chapter. All 11 practices of the chapter use this module.

Bank model: 32 banks, each 4 bytes wide. Two threads that read the same 4-byte word are served together (broadcast).
Two different words in the same bank are served one after another (serialized).
A wide access is split into phases of 128 bytes each. A 4-byte access has 32 lanes per phase. A 16-byte access has 8 lanes per phase.
This phase split is the common model that Chapter 3 and Chapter 6 describe. It is a model, not a measurement on a chip.

B300 values (Chapter 1 and the EN conventions, section C): 148 SMs, a maximum SM clock of 2.032 GHz,
HBM 6720.7 GB/s measured (8 TB/s vendor), and 227 KiB of shared memory per CTA with opt-in.
"""
from __future__ import annotations

import math

# 1 KiB = 1024 bytes (binary prefix, used for capacities).
KB = 1024
NUM_BANKS, BANK_BYTES = 32, 4

# B300 constants used by the practice 7 time model.
B300_SMS = 148
B300_MAX_CLOCK_GHZ = 2.032          # maximum SM clock (not a sustained rate)
B300_HBM_MEASURED_TBS = 6.7207      # measured peak, 6720.7 GB/s
B300_HBM_VENDOR_TBS = 8.0           # vendor value, 8 TB/s per GPU


# ------------------------------------------------------------------ Common
def bank_of(byte_addr: int) -> int:
    """Bank that a byte address falls in: the word index modulo 32."""
    return (byte_addr // BANK_BYTES) % NUM_BANKS


def swizzle(offset: int, B: int, M: int, S: int) -> int:
    """CuTe Python `cute.make_swizzle(B, M, S)`: offset XOR (the B bits starting at bit M + S, shifted down by S).

    Steps: build a mask of B ones that starts at bit M + max(0, S). Take the offset bits under the mask.
    Shift them by S. XOR the result into the offset.
    """
    assert abs(S) >= B and M >= 0 and B >= 0
    yyy = ((1 << B) - 1) << (M + max(0, S))
    t = offset & yyy
    return offset ^ (t >> S if S >= 0 else t << -S)


def phase_ways(byte_addrs, access_bytes: int = 4) -> int:
    """Conflict degree of one phase: the largest number of different 4-byte words that share one bank.

    The word count per bank counts each word once, so two lanes that read the same word do not add up.
    """
    words = {}
    for a in byte_addrs:
        for w in range(a // BANK_BYTES, (a + access_bytes - 1) // BANK_BYTES + 1):
            words.setdefault(w % NUM_BANKS, set()).add(w)
    return max(len(v) for v in words.values())


def warp_wavefronts(byte_addrs, access_bytes: int = 4) -> int:
    """Wavefronts for one warp request: the sum of the conflict degree of each phase (a phase is a group of lanes that fill 128 bytes)."""
    lanes = 128 // access_bytes
    return sum(phase_ways(byte_addrs[i:i + lanes], access_bytes) for i in range(0, len(byte_addrs), lanes))


# ------------------------------------------------------------------ Practice 1 (extra set): bank from the address bits
def bank_bits(byte_addr: int) -> int:
    """Bits 6 to 2 of a byte address. For a 128-byte bank line, these five bits are the bank number."""
    return (byte_addr >> 2) & 0x1F


# ------------------------------------------------------------------ Practice 2 (extra set): a 4-bank toy tile
def toy_banks(pitch: int, lanes: int = 4, col: int = 1, toy_banks_n: int = 4) -> list:
    """Bank of each lane in the toy tile. Lane r reads element (r, col), at word pitch * r + col, and bank = word mod 4."""
    return [(pitch * r + col) % toy_banks_n for r in range(lanes)]


def toy_ways(pitch: int, lanes: int = 4, col: int = 1, toy_banks_n: int = 4) -> int:
    """Conflict degree of the column read: the largest number of different words in one bank."""
    words = {}
    for r in range(lanes):
        w = pitch * r + col
        words.setdefault(w % toy_banks_n, set()).add(w)
    return max(len(v) for v in words.values())


# ------------------------------------------------------------------ Practice 3 (extra set): paper swizzle make_swizzle(1, 1, 2)
def bank_group_of(offset: int, elem_per_group: int = 2, groups: int = 4) -> int:
    """Bank group of an element offset in the toy tile: (offset / 2) mod 4, one group per 2-element chunk."""
    return (offset // elem_per_group) % groups


def toy_swizzle(offset: int) -> int:
    """`make_swizzle(1, 1, 2)` on the 2 x 4 chunk tile: XOR bit 3 (the row bit) into bit 1."""
    return swizzle(offset, 1, 1, 2)


# ------------------------------------------------------------------ Practice 4: profile numbers
def avg_ways(requests: int, wavefronts: int) -> float:
    """Average conflict degree = wavefronts / requests. For 4-byte accesses without conflicts, the ideal value is 1 per request."""
    return wavefronts / requests


def excessive_wavefronts(wavefronts: int, ideal: int) -> int:
    """Extra wavefronts above the ideal count: the measured wavefronts minus the ideal count."""
    return wavefronts - ideal


def strides_with_ways(ways: int, max_stride: int = 64) -> list:
    """Strides for which reading data[tid * stride] has conflict degree `ways`.

    For 4-byte floats, the conflict degree is gcd(stride, 32), so the test is gcd(stride, 32) == ways.
    """
    return [s for s in range(1, max_stride + 1) if math.gcd(s, 32) == ways]


# ------------------------------------------------------------------ Practice 5: padding and stage count
def ldmatrix_phase_addrs(row_pitch_elems: int, chunk: int, elem_bytes: int = 2, rows: int = 8) -> list:
    """One ldmatrix phase: the start byte address of the same logical chunk (16 bytes) in each of 8 rows."""
    per_chunk = 16 // elem_bytes
    return [(r * row_pitch_elems + chunk * per_chunk) * elem_bytes for r in range(rows)]


def ldmatrix_ways_padded(row_elems: int, pad: int, elem_bytes: int = 2) -> int:
    """Worst conflict degree over all chunks of a row, when each row is padded by `pad` elements. Ignores the alignment rule."""
    pitch = row_elems + pad
    chunks = row_elems * elem_bytes // 16
    return max(phase_ways(ldmatrix_phase_addrs(pitch, k, elem_bytes), 16) for k in range(chunks))


def ldmatrix_answer(row_elems: int, pad: int, elem_bytes: int = 2):
    """The answer that the chapter asks for: 'invalid' when a row start is not a multiple of 16 bytes, else the conflict degree."""
    if ((row_elems + pad) * elem_bytes) % 16 != 0:
        return "invalid"
    return ldmatrix_ways_padded(row_elems, pad, elem_bytes)


def min_pad_elems(row_elems: int, elem_bytes: int = 2) -> int:
    """Smallest padding, in elements, that keeps 16-byte alignment (a multiple of 16 bytes) and gives conflict degree 1 for ldmatrix.

    The search goes up in steps of one 16-byte chunk.
    """
    unit = 16 // elem_bytes
    pad = 0
    while pad <= 4 * row_elems:
        if (row_elems + pad) * elem_bytes % 16 == 0 and ldmatrix_ways_padded(row_elems, pad, elem_bytes) == 1:
            return pad
        pad += unit
    raise ValueError("no pad")


def stage_bytes(tiles: int, rows: int, pitch_elems: int, elem_bytes: int = 2) -> int:
    """Shared memory bytes of one pipeline stage: tiles x rows x pitch (elements) x element bytes."""
    return tiles * rows * pitch_elems * elem_bytes


def max_stages(smem_bytes: int, per_stage: int) -> int:
    """Number of whole stages that fit in smem_bytes (rounded down)."""
    return smem_bytes // per_stage


# ------------------------------------------------------------------ Practice 6: TMA 128B swizzle by hand and an alignment bug
def tma128_phys(base: int, row: int, chunk: int) -> int:
    """TMA 128-byte mode: the hardware always applies `make_swizzle(3, 4, 3)` to the absolute shared-memory address.

    The logical position is base + 128 * row + 16 * chunk.
    """
    return swizzle(base + 128 * row + 16 * chunk, 3, 4, 3)


def reader_phys(base: int, row: int, chunk: int) -> int:
    """Consumer code that assumes the `SmemAllocator` base is 1024-byte aligned (`smem.allocate_tensor(..., 1024)`). It applies `make_swizzle(3, 4, 3)` to the offset from base."""
    return base + swizzle(128 * row + 16 * chunk, 3, 4, 3)


def mismatch_count(base: int, rows: int = 8, chunks: int = 8) -> int:
    """Number of (row, chunk) positions where the hardware address and the consumer address differ."""
    return sum(tma128_phys(base, r, k) != reader_phys(base, r, k) for r in range(rows) for k in range(chunks))


# ------------------------------------------------------------------ Practice 7: shared-memory time estimate for a transpose kernel
def transpose_tile_wavefronts(mode: str, n: int = 32) -> dict:
    """Wavefronts for an n x n float tile: n row writes (n warp requests) plus n column reads.

    mode is plain, padded or swizzle.
    plain: word index r * n + c. padded: word index r * (n + 1) + c. swizzle: `make_swizzle(5, 0, 5)` on r * n + c.
    """
    def phys_word(r, c):
        if mode == "plain":
            return r * n + c
        if mode == "padded":
            return r * (n + 1) + c
        if mode == "swizzle":                       # make_swizzle(5, 0, 5)
            return swizzle(r * n + c, 5, 0, 5)
        raise ValueError(mode)
    w = sum(warp_wavefronts([4 * phys_word(r, c) for c in range(n)]) for r in range(n))
    rd = sum(warp_wavefronts([4 * phys_word(r, c) for r in range(n)]) for c in range(n))
    return dict(write=w, read=rd, total=w + rd)


def smem_time_us(wavefronts_per_tile: int, tiles: int, num_sms: int = B300_SMS, clock_ghz: float = B300_MAX_CLOCK_GHZ,
                 wavefronts_per_cycle: float = 1.0) -> float:
    """Shared-memory time in microseconds for `tiles` tiles spread over num_sms SMs.

    Steps: wavefronts per SM = total wavefronts / SMs. Cycles = that count / wavefronts per cycle per SM.
    Seconds = cycles / (clock_ghz x 1e9 cycles per second). Multiply by 1e6 to get microseconds.
    """
    cycles = wavefronts_per_tile * tiles / num_sms / wavefronts_per_cycle
    return cycles / (clock_ghz * 1e9) * 1e6


def transpose_hbm_us(n: int, elem_bytes: int = 4, bw_tbs: float = B300_HBM_MEASURED_TBS) -> float:
    """HBM time in microseconds for the transpose: one read and one write of the n x n matrix.

    Bytes = 2 * n * n * elem_bytes. Time = bytes / (bw_tbs x 1e12 B per second), then times 1e6.
    The default is the measured peak of 6720.7 GB/s. Pass B300_HBM_VENDOR_TBS for the vendor value.
    """
    return 2 * n * n * elem_bytes / (bw_tbs * 1e12) * 1e6


# ------------------------------------------------------------------ Practice 8: buggy swizzle implementations
def swz_correct(o: int) -> int:
    """Correct swizzle for the element offset: `make_swizzle(3, 3, 3)`."""
    return swizzle(o, 3, 3, 3)


def swz_bug_shift_left(o: int) -> int:
    """Bug: the shift goes the wrong way. It must be >> 3, not << 3."""
    return o ^ ((o & 0x1C0) << 3)


def swz_bug_mask(o: int) -> int:
    """Bug: the mask is 0x038, not 0x1C0. This is `make_swizzle(3, 0, 3)`, with M = 0."""
    return o ^ ((o & 0x038) >> 3)


def swz_bug_units(byte_addr: int) -> int:
    """Bug: applies the element-unit `make_swizzle(3, 3, 3)` to a byte address. It must be `make_swizzle(3, 4, 3)`."""
    return swizzle(byte_addr, 3, 3, 3)


def swizzle_report(fn, domain: int = 512) -> dict:
    """Check a swizzle function over offsets 0 to domain - 1.

    in_range: every output is inside the domain. bijection: the outputs are a permutation of the domain.
    involution: applying the function twice gives the original offset.
    """
    img = [fn(o) for o in range(domain)]
    return dict(in_range=all(0 <= v < domain for v in img),
                bijection=sorted(img) == list(range(domain)),
                involution=all(fn(fn(o)) == o for o in range(domain)))


def fp16_ldmatrix_ways(fn, byte_units: bool = False, chunk: int = 0, row_elems: int = 64) -> int:
    """Conflict degree of one phase of 8 rows x 16 bytes, in a 128-byte fp16 row tile. fn maps an offset to an offset.

    If byte_units is True, fn works on byte addresses. Otherwise fn works on element offsets, and the code
    converts the result to bytes by multiplying by 2 (fp16 elements are 2 bytes each).
    """
    addrs = []
    for r in range(8):
        o = r * row_elems + chunk * 8
        addrs.append(fn(2 * o) if byte_units else 2 * fn(o))
    return phase_ways(addrs, 16)


# ------------------------------------------------------------------ Practice 9: derive (B, M, S)
def derive_swizzle(elem_bytes: int, row_bytes: int = 128, vec_bytes: int = 16) -> tuple:
    """Derive (B, M, S) for a row of row_bytes bytes (one full bank cycle, 128 bytes) that keeps 16-byte vectors whole.

    M = log2(elements per vector).
    B = log2(chunks per row).
    S = (bit where the row number starts) - M = log2(elements per row) - M.
    """
    per_vec = vec_bytes // elem_bytes
    row_elems = row_bytes // elem_bytes
    M = int(math.log2(per_vec))
    B = int(math.log2(row_bytes // vec_bytes))
    S = int(math.log2(row_elems)) - M
    return B, M, S


def vector_phase_ways(elem_bytes: int, B: int, M: int, S: int, chunk: int, row_bytes: int = 128) -> int:
    """Conflict degree of one phase of 8 rows x 16 bytes (one chunk) in a 128-byte row tile. B = 0 means no swizzle."""
    row_elems = row_bytes // elem_bytes
    per_vec = 16 // elem_bytes
    addrs = []
    for r in range(8):
        o = r * row_elems + chunk * per_vec
        o = swizzle(o, B, M, S) if B else o
        addrs.append(o * elem_bytes)
    return phase_ways(addrs, 16)


# ------------------------------------------------------------------ Practice 10: ldmatrix.x4 address generator
def ldsm_x4_offsets(k0: int, row_elems: int = 64, sw=None) -> list:
    """Element offsets (fp16) of the 32 lanes (`lane, _, _ = arch.thread_idx()`), using the Chapter 6 `ldmatrix.x4` row-address rule."""
    out = []
    for lane in range(32):
        j, i = lane >> 3, lane & 7
        r = (j & 1) * 8 + i
        c = k0 + (j >> 1) * 8
        off = r * row_elems + c
        out.append(sw(off) if sw else off)
    return out


def x4_wavefronts(k0: int, row_elems: int = 64, sw=None) -> int:
    """Wavefronts of one ldmatrix.x4 request, with the byte addresses of the 32 lanes (2 bytes per fp16 element)."""
    offs = ldsm_x4_offsets(k0, row_elems, sw)
    return warp_wavefronts([2 * o for o in offs], 16)


# ------------------------------------------------------------------ Practice 11 (extra set): row-major and column-major with one swizzle
def row_major_offset(r: int, c: int, row_elems: int = 64) -> int:
    """Layout (8, 64):(64, 1): offset = 64 r + c."""
    return r * row_elems + c


def col_major_offset(r: int, c: int, rows: int = 8) -> int:
    """Layout (8, 64):(1, 8): offset = r + 8 c."""
    return r + rows * c


def compose_swizzle(offset: int) -> int:
    """CuTe Python applies the outer layout first and then the swizzle (`make_composed_layout(make_swizzle(3, 3, 3), 0, outer)`)."""
    return swizzle(offset, 3, 3, 3)
