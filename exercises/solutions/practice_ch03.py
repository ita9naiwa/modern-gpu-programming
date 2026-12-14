# -*- coding: utf-8 -*-
"""Analytical verification core for the Chapter 4 (`ch03` semantic ID) practice problems (plain Python).

Matches the inline drills and end-of-chapter practice problems in Chapter 4 (`chapters/ch04.md`) and `exercises/problems/ex03_ptx_proxy.md`; GPU execution counterparts live in `labs/ch03_vec_add_cute_b300.py` and `labs/ch03_ptx_inline_fence.cu`.
"""
from __future__ import annotations

import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ex03_ptx_proxy import (  # noqa: E402
    A_LD, FENCE_PA, G_ST, SYNC, WAIT_READ, bytes_per_thread, find_races,
)


# ------------------------------------------------------------------ Practice 1: which image runs on which GPU
def resolve_kernel_image(gpu_cc: tuple, cubins: list, ptxs: list) -> tuple:
    """Imitate the driver's choice from the cubin and PTX list in a fat binary and the GPU compute capability.

    cubin entries are (major, minor, arch_specific). A normal cubin runs on a GPU with the same major
    and a minor at most the GPU minor (binary compatibility).
    A cubin with the 'a' suffix (arch_specific) runs only on exactly the same compute capability.
    PTX: a normal PTX entry can be JIT-compiled when the GPU compute capability is at least the PTX one
    (forward compatibility). An 'a' PTX entry runs only on exactly the same compute capability.
    The driver uses a matching cubin first. With no cubin, it JIT-compiles the newest compatible PTX.
    With neither, it returns an error.
    The result is ("cubin", (maj, min, a)), ("jit", (maj, min, a)), or ("error", None).
    """
    maj, mnr = gpu_cc
    ok = []
    for c in cubins:
        cm, cn, a = c
        if (a and (cm, cn) == (maj, mnr)) or (not a and cm == maj and cn <= mnr):
            ok.append(c)
    if ok:
        return "cubin", max(ok, key=lambda c: (c[1], c[2]))
    okp = []
    for p in ptxs:
        pm, pn, a = p
        if (a and (pm, pn) == (maj, mnr)) or (not a and (pm, pn) <= (maj, mnr)):
            okp.append(p)
    if okp:
        return "jit", max(okp, key=lambda p: (p[0], p[1]))
    return "error", None


def arch_flag_images(flag: str) -> tuple:
    """Return the (cubins, ptxs) that one -arch=sm_XY or -arch=sm_XYa flag puts into the fat binary.

    For example, -arch=sm_90 gives one cubin for sm_90 and one PTX for compute_90.
    """
    m = re.fullmatch(r"sm_(\d+)(a?)", flag)
    cc = int(m.group(1))
    a = bool(m.group(2))
    major, minor = cc // 10, cc % 10
    # nvcc -arch=sm_90a includes ordinary compute_90 PTX as well.
    # https://docs.nvidia.com/cuda/archive/13.0.0/cuda-compiler-driver-nvcc/index.html#gpu-architecture-arch
    ptxs = [(major, minor, False)]
    if a:
        ptxs.append((major, minor, True))
    return [(major, minor, a)], ptxs


# ------------------------------------------------------------------ Practice 2: automate reading PTX
SAXPY4_PTX = """\
.visible .entry saxpy4(.param .u64 px, .param .u64 py, .param .f32 pa, .param .u32 pn)
{
  .reg .pred %p<2>;
  .reg .f32  %f<14>;
  .reg .b32  %r<6>;
  .reg .b64  %rd<8>;
  ld.param.u64 %rd1, [px];
  ld.param.u64 %rd2, [py];
  ld.param.f32 %f1, [pa];
  ld.param.u32 %r1, [pn];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r5, %r2, %r3, %r4;
  setp.ge.s32 %p1, %r5, %r1;
  @%p1 bra EXIT;
  mul.wide.s32 %rd3, %r5, 16;
  add.s64 %rd4, %rd1, %rd3;
  add.s64 %rd5, %rd2, %rd3;
  ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd4];
  ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd5];
  fma.rn.f32 %f10, %f1, %f2, %f6;
  fma.rn.f32 %f11, %f1, %f3, %f7;
  fma.rn.f32 %f12, %f1, %f4, %f8;
  fma.rn.f32 %f13, %f1, %f5, %f9;
  st.global.v4.f32 [%rd5], {%f10, %f11, %f12, %f13};
EXIT:
  ret;
}
"""

# Width of each PTX type in 32-bit register slots. A pred takes no slot, a 64-bit type takes 2 slots.
_REG_WIDTH_32 = {"pred": 0, "b16": 0.5, "f16": 0.5, "b32": 1, "u32": 1, "s32": 1, "f32": 1, "b64": 2, "u64": 2, "s64": 2, "f64": 2}


def analyze_ptx(text: str) -> dict:
    """Read PTX text and count the instructions, the count of each kind, the global bytes per thread,
    the FLOP per thread, the arithmetic intensity, and the 32-bit register slots of the virtual registers.

    FLOP: add, sub and mul on .f32 count 1 FLOP each. fma on .f32 counts 2 FLOP each.
    Global bytes: the width of ld.global and st.global (vector width times element width).
    Declarations (.reg and so on), labels and braces are not instructions.
    """
    counts: dict = {}
    n_instr = gbytes = flops = slots = 0
    for raw in text.splitlines():
        line = raw.split("//")[0].strip()
        if not line or line in ("{", "}") or line.endswith(":"):
            continue
        if line.startswith(".reg"):
            m = re.match(r"\.reg\s+\.(\w+)\s+%\w+<(\d+)>;", line)
            if m:
                slots += _REG_WIDTH_32[m.group(1)] * int(m.group(2))
            continue
        if line.startswith("."):
            continue                                    # the .visible .entry header
        if line.startswith("@"):
            line = line.split(None, 1)[1]               # remove the predicate guard
        op = line.split()[0].rstrip(";")
        base = op.split(".")[0]
        n_instr += 1
        counts[base] = counts.get(base, 0) + 1
        if op.startswith(("ld.global", "st.global")):
            gbytes += bytes_per_thread(op)
        if ".f32" in op and base in ("add", "sub", "mul"):
            flops += 1
        if ".f32" in op and base == "fma":
            flops += 2
    return {"instr": n_instr, "counts": counts, "global_bytes": gbytes, "flops": flops,
            "ai": flops / gbytes if gbytes else None, "reg_slots": int(slots)}


def thread_index_walk(ctaid: int, ntid: int, tid: int, n: int, base_a: int, elem: int = 4) -> dict:
    """Follow one thread through the mad.lo, setp, mul.wide and add steps of a vector add PTX kernel.

    Global index: i = ctaid * ntid + tid. The thread exits when i >= n.
    Byte offset: i * elem. Address: base_a + offset.
    """
    i = ctaid * ntid + tid
    skip = i >= n
    off = i * elem
    return {"i": i, "exit": skip, "offset": off, "addr": base_a + off}


# ------------------------------------------------------------------ Practice 3: inline asm constraint letters
_CONSTRAINT = {"u16": "h", "s16": "h", "b16": "h", "u32": "r", "s32": "r", "b32": "r",
               "u64": "l", "s64": "l", "b64": "l", "f32": "f"}


def constraint_for(ptx_type: str, is_immediate: bool = False) -> str:
    """Map a PTX operand type to an inline asm constraint letter.

    h is 16 bits, r is 32 bits, l is 64 bits, f is f32, and n is a compile-time constant.
    """
    return "n" if is_immediate else _CONSTRAINT[ptx_type]


def asm_operand_map(n_out: int, n_in: int) -> dict:
    """Which operand each template placeholder %0, %1, ... refers to.

    The outputs come first, in declaration order, and then the inputs.
    """
    m = {}
    for k in range(n_out):
        m[f"%{k}"] = f"output{k}"
    for k in range(n_in):
        m[f"%{n_out + k}"] = f"input{k}"
    return m


# ------------------------------------------------------------------ Practice 4: tracking cp.async wait_group
def async_pipeline_trace(tiles: int, stages: int, wait_n: int | None = None, commit_empty: bool = True) -> list:
    """For each iteration k of a multi-stage cp.async pipeline, the function records the following values.

    commits: number of commits made before wait_group.
    done: number of groups that are guaranteed complete right after the wait.
    need: number of groups that tile k needs to be guaranteed (k + 1).
    ok: whether tile k is guaranteed. in_flight: number of groups still in flight after the wait.

    Loop: the prologue issues tiles 0 to stages - 2 and commits each one (stages - 1 commits).
    Iteration k: wait_group(wait_n), then __syncthreads(). Then issue tile k + stages - 1 (if it exists).
    Then commit, which makes an empty group when commit_empty is True. Then compute tile k.
    The default wait_n is stages - 2, which is the correct value.
    """
    if wait_n is None:
        wait_n = stages - 2
    pro = stages - 1
    out = []
    for k in range(tiles):
        issued_iters = max(0, min(k, tiles - stages + 1))        # how many of iterations 0 to k - 1 issued a tile
        commits = pro + (k if commit_empty else issued_iters)
        done = max(0, commits - wait_n)
        out.append({"k": k, "commits": commits, "done": done, "need": k + 1,
                    "ok": done >= k + 1, "in_flight": commits - done})
    return out


# ------------------------------------------------------------------ Practice 5: tile tail and cp.async src_size
def cp_async_chunks(k_total: int, k_tile: int, elem_bytes: int, tile_idx: int, cp_size: int = 16) -> list:
    """Split one row of a tile (k_tile elements) into chunks of cp_size bytes. Return the src_size of each chunk.

    src_size is the number of valid bytes in the chunk. The rest of the chunk is filled with zeros.
    """
    per = cp_size // elem_bytes
    start = tile_idx * k_tile
    sizes = []
    for c in range(k_tile * elem_bytes // cp_size):
        e0 = start + c * per
        valid = min(max(k_total - e0, 0), per)
        sizes.append(valid * elem_bytes)
    return sizes


def max_cp_size(k_total: int, elem_bytes: int) -> int | None:
    """Largest cp.async chunk size (16, 8 or 4 bytes) that the row pitch allows, or None if none fits.

    The row pitch is k_total * elem_bytes. The rows have no gap between them.
    The start address of the array is assumed to be aligned enough.
    """
    pitch = k_total * elem_bytes
    for sz in (16, 8, 4):
        if pitch % sz == 0:
            return sz
    return None


def padded_ld(k_total: int, elem_bytes: int, align: int = 16) -> int:
    """Row length in elements after the row pitch is rounded up to a multiple of align bytes."""
    per = align // elem_bytes
    return -(-k_total // per) * per


def row_misalign(k_total: int, elem_bytes: int, row: int, align: int = 16) -> int:
    """Start address of row `row` modulo align, in a matrix with no gap between rows.

    The start of the array is assumed to be aligned.
    """
    return row * k_total * elem_bytes % align


def num_k_tiles(k_total: int, k_tile: int) -> int:
    """Number of tiles needed to cover k_total elements, with the last tile possibly partial."""
    return math.ceil(k_total / k_tile)


# ------------------------------------------------------------------ Practice 6: mbarrier state tracking
def tma_box_bytes(rows: int, cols: int, elem_bytes: int) -> int:
    """Bytes moved by one TMA tile load: the whole box.

    Parts of the box outside the tensor are filled with zeros, but the whole box is still written to shared memory.
    """
    return rows * cols * elem_bytes


def mbarrier_trace(count: int, events: list) -> list:
    """State machine of an mbarrier, simplified for teaching.

    Events: ("arrive_expect_tx", bytes), ("arrive",), or ("complete_tx", bytes).
    State: the arrivals still pending, the tx-count (it can be negative), and the number of completed phases.
    When the pending arrivals reach 0 and the tx-count is exactly 0, the phase completes.
    The phase bit flips, and the pending arrivals reset to count.
    The result lists, for each event: (event, pending_arrivals, tx, phases_done).
    """
    pending, tx, phases = count, 0, 0
    trace = []
    for ev in events:
        if ev[0] == "arrive_expect_tx":
            tx += ev[1]
            pending -= 1
        elif ev[0] == "arrive":
            pending -= 1
        elif ev[0] == "complete_tx":
            tx -= ev[1]
        else:
            raise ValueError(ev)
        if pending == 0 and tx == 0:
            phases += 1
            pending = count
        trace.append((ev, pending, tx, phases))
    return trace


# ------------------------------------------------------------------ Practice 7: double-buffered epilogue
def epilogue_wait_n(buffers: int) -> int:
    """N in cp.async.bulk.wait_group.read N, used just before a buffer is written again.

    With B shared-memory buffers that are reused in turn, and TMA stores committed as they go, N = B - 1.
    """
    return buffers - 1


def epilogue_trace(tiles: int, buffers: int, wait_n: int | None = None) -> list:
    """Track the epilogue buffers for each tile t.

    Just before tile t writes to buffer t % B, the number of committed store groups is t.
    After the wait, the number of groups that have finished reading shared memory is t - N.
    Buffer t % B can be reused only after the store of tile t - B is finished. So at least t - B + 1 groups must be done.
    """
    if wait_n is None:
        wait_n = epilogue_wait_n(buffers)
    out = []
    for t in range(tiles):
        done = max(0, t - wait_n)
        need = max(0, t - buffers + 1)
        out.append({"t": t, "buf": t % buffers, "done": done, "need": need, "ok": done >= need, "in_flight": t - done})
    return out


def epilogue_buffer_tokens(visits: int, wait_read: bool = True, fence: bool = True, sync_before_issue: bool = True) -> list:
    """Event sequence for one shared-memory buffer, written as tokens from the exercise module.

    Each visit has this order: [(WAIT_READ, SYNC),] G_ST, [FENCE_PA,] [SYNC,] A_LD.
    The first visit has no wait, because the buffer is not reused yet.
    """
    seq = []
    for v in range(visits):
        if v > 0 and wait_read:
            seq += [WAIT_READ, SYNC]
        seq.append(G_ST)
        if fence:
            seq.append(FENCE_PA)
        if sync_before_issue:
            seq.append(SYNC)
        seq.append(A_LD)
    return seq


def smem_budget(stages: int, stage_bytes: int, epi_buffers: int, epi_bytes: int, limit: int = 232448) -> dict:
    """Shared memory total for the pipeline stages and the epilogue buffers, checked against the limit.

    limit is in bytes. 232448 bytes is 227 KiB.
    """
    total = stages * stage_bytes + epi_buffers * epi_bytes
    return {"total": total, "limit": limit, "spare": limit - total, "fits": total <= limit}
