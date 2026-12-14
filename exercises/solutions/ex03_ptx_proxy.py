"""ex03: PTX state spaces, reading PTX and SASS, and placing generic vs async proxy fences (solution module).

Problem file: ../problems/ex03_ptx_proxy.md
The proxy rules in this file simplify the PTX ISA memory model and the CUTLASS conventions into a practice rule table:
- Use fence.proxy.async.shared::cta before a TMA store. TMA (Tensor Memory Accelerator) is the unit that copies tiles
  between global memory and SMEM (shared memory).
- A TMA load becomes visible through mbarrier complete_tx.
- The end of a TMA store's read of SMEM is confirmed by cp.async.bulk.wait_group.read.
This is a practice table. It is not a hardware test.
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------- Problem 1
_SPACES = ("global", "shared", "local", "const", "param")


def state_space(instr: str) -> str:
    """Return the state space that the data address of a PTX ld, st, atom, or cp.async instruction belongs to.

    - `ld.global.f32`, `st.shared.v4.f32`, `ld.const`, `ld.param`, `ld.local`: the space is the qualifier as written.
    - `ld.f32` and `st.u32` have no qualifier. They are **generic**. The address space is known only at run time.
    - `cp.async.bulk.shared::cluster.global...`: the destination (the first space) decides, so the space is shared.
    - Register instructions such as `mov.u32 r, %tid.x` return 'register'.
    """
    head = instr.split()[0]
    parts = head.split(".")
    if parts[0] not in ("ld", "st", "atom", "red", "cp", "prefetch", "ldmatrix", "stmatrix"):
        return "register"
    for p in parts[1:]:
        base = p.split("::")[0]
        if base in _SPACES:
            return base
    return "generic"


# ---------------------------------------------------------------- Problem 2
def bytes_per_thread(instr: str) -> int:
    """Bytes that one PTX instruction moves per thread: vector width (.v2 or .v4) × element size (.f32, .b16, .u64, and so on).

    `ld.global.nc.v4.f32` = 4 × 4 = 16 B per thread. One warp of 32 threads moves 512 B, spanning four 128 B lines if contiguous and line-aligned.
    `st.shared.b16` = 2 B. `ld.global.u64` = 8 B.
    """
    vec, elem = 1, None
    for p in instr.split()[0].split("."):
        if p in ("v2", "v4", "v8"):
            vec = int(p[1:])
        elif len(p) >= 2 and p[0] in "fubs" and p[1:].isdigit():
            elem = int(p[1:]) // 8
    if elem is None:
        raise ValueError(f"no element type in {instr!r}")
    return vec * elem


_SASS = {
    "LDG": ("global", "load"), "STG": ("global", "store"),
    "LDS": ("shared", "load"), "STS": ("shared", "store"),
    "LDSM": ("shared", "load"),          # ldmatrix
    "LDGSTS": ("global->shared", "async copy"),   # cp.async (Ampere+)
    "LDC": ("const", "load"), "LDL": ("local", "load"), "STL": ("local", "store"),
    "UTMALDG": ("global->shared", "TMA load"), "UTMASTG": ("shared->global", "TMA store"),
    "BAR": ("-", "barrier"),
}


def sass_mem_op(opcode: str) -> tuple:
    """Parse a SASS opcode, such as `LDG.E.128`, `LDS.U8`, or `LDGSTS.E.BYPASS.128`, into (space, kind, bytes or None).

    The number in a suffix such as `.128`, `.64`, or `.U8` is a bit count. The function converts it to bytes.
    If there is no size suffix, it returns None. It does not assume 32 bits.
    """
    parts = opcode.split(".")
    space, kind = _SASS[parts[0]]
    nbytes = None
    for p in parts[1:]:
        q = p[1:] if p[:1] in ("U", "S") else p       # sign prefix in LDS.U8 or LDG.S16
        if q.isdigit():
            nbytes = int(q) // 8
    return space, kind, nbytes


# ---------------------------------------------------------------- Problems 3, 4, and 5
# Event tokens
G_ST, G_LD = "G_ST", "G_LD"          # generic proxy write and read (st.shared / ld.shared)
A_ST, A_LD = "A_ST", "A_LD"          # async proxy write (a TMA load writes to SMEM) and read (a TMA store reads from SMEM)
SYNC = "SYNC"                        # thread ordering, such as bar.sync or mbarrier arrive-wait
FENCE_PA = "FENCE_PA"                # fence.proxy.async.shared::cta
MBAR_TX = "MBAR_TX"                  # a try_wait succeeds on an mbarrier that a TMA complete_tx signals (the async write is done)
WAIT_READ = "WAIT_READ"              # cp.async.bulk.wait_group.read (the TMA store finishes reading SMEM)

ACCESS = (G_ST, G_LD, A_ST, A_LD)
_WRITES = (G_ST, A_ST)

# (previous access, next access) -> the sync tokens that must ALL appear between the two
REQUIRED = {
    (G_ST, G_LD): {SYNC}, (G_ST, G_ST): {SYNC},
    (G_ST, A_LD): {FENCE_PA, SYNC},   # for a TMA store to see a generic write: the writing thread's fence, plus a sync to the issuing thread
    (G_ST, A_ST): {FENCE_PA, SYNC},
    (G_LD, A_ST): {SYNC},             # WAR (write after read): tell the TMA issuing thread that the read is done (for example, a consumer release)
    (A_ST, G_LD): {MBAR_TX},          # TMA load, then a thread read: only an mbarrier wait is needed. No proxy fence is needed.
    (A_ST, A_LD): {MBAR_TX},
    (A_ST, G_ST): {MBAR_TX},
    (A_LD, G_ST): {WAIT_READ, SYNC},  # the SMEM can be overwritten only after the TMA store reads all of it
    (A_LD, A_ST): {WAIT_READ, SYNC},
}


# Order rule: the first token comes first, and SYNC must come AFTER it.
#   The writing thread runs FENCE_PA. Then SYNC tells the issuing thread about that fence.
#   If the fence comes after SYNC, nothing can tell the issuing thread about it.
#   WAIT_READ works the same way. Wait for the read to finish, then use SYNC to tell the other thread.
_ORDERED = ((FENCE_PA, SYNC), (WAIT_READ, SYNC))


def find_races(seq: list) -> list:
    """List the risky pairs in the event sequence for one SMEM buffer, as [(i, j, missing_tokens)].

    For each access j, find the conflicting earlier access i. For a read, i is the last write.
    For a write, i is the last access. Then check two things between i and j:
    first, that all tokens in REQUIRED[(kind_i, kind_j)] are present.
    second, that the order is right, with SYNC after FENCE_PA or WAIT_READ.
    A missing token makes the pair racy. A SYNC that comes before the fence or wait also makes it racy.
    In that second case, the function reports SYNC as missing.
    A read after a read is not a conflict.
    """
    races = []
    last_write = last_any = None
    for j, tok in enumerate(seq):
        if tok not in ACCESS:
            continue
        prev = last_write if tok not in _WRITES else last_any
        if prev is not None:
            i = prev
            need = REQUIRED.get((seq[i], tok), set())
            window = seq[i + 1:j]
            missing = need - set(window)
            for first, then in _ORDERED:
                if first in need and then in need and first in window and then in window:
                    if then not in window[window.index(first) + 1:]:
                        missing.add(then)          # the token is there, but SYNC comes before the fence or wait
            if missing:
                races.append((i, j, sorted(missing)))
        last_any = j
        if tok in _WRITES:
            last_write = j
    return races


def insert_missing_syncs(seq: list) -> list:
    """Return a new sequence with the missing tokens added for each racy pair.

    The function only inserts tokens. It does not delete or move any.
    - If fence, wait, or mbarrier tokens are missing but SYNC is already there, insert the token right before the first SYNC.
      Example: `[G_ST, SYNC, A_LD]` becomes `[G_ST, FENCE_PA, SYNC, A_LD]`.
    - If SYNC is missing (or no SYNC comes after the fence), insert SYNC right before the second access.
      Put the other missing tokens before that SYNC.
    After the insertions, find_races must return an empty list.
    """
    order = [WAIT_READ, MBAR_TX, FENCE_PA]
    out = list(seq)
    for _ in range(len(seq) + 1):
        races = find_races(out)
        if not races:
            return out
        i, j, missing = races[0]
        pre = [t for t in order if t in missing]
        if SYNC in missing:
            out[j:j] = pre + [SYNC]
        else:
            # A TMA load can require only MBAR_TX. In that case there
            # may be no thread barrier in the window at all.
            first_sync = next((k for k in range(i + 1, j) if out[k] == SYNC), j)
            out[first_sync:first_sync] = pre
    return out


# ---------------------------------------------------------------- Problem 6
def expect_tx_bytes(box_dims: tuple, elem_bytes: int, num_tiles: int = 1) -> int:
    """Bytes that one TMA tensor load writes to SMEM = product of the box dimensions × element bytes.

    This is the value that you pass to mbarrier.arrive.expect_tx.
    A BF16 A tile of 128 × 64 has 16384 B (8192 elements × 2 B). A BF16 B tile of 128 × 64 has 16384 B.
    Together, the two loads give expect_tx = 32768 B.
    If expect_tx differs from the bytes that actually arrive, the barrier never opens, or it opens too early.
    """
    return math.prod(box_dims) * elem_bytes * num_tiles


def mbarrier_parity(completed_phases: int) -> int:
    """Convert a count of completed phases to the parity that try_wait.parity waits for.

    Waiting on the initial phase (0) uses parity 0. After one completion, the parity is 1. After two, it is 0 again.
    """
    return completed_phases % 2


# Buggy epilogue event sequence (problem 5). A thread writes its result to SMEM and then issues a TMA store right away.
# It does not check that the store finished. It then overwrites the same buffer with the next tile's result.
BUGGY_EPILOGUE = [A_ST, MBAR_TX, G_LD, G_ST, SYNC, A_LD, G_ST, SYNC, A_LD]
