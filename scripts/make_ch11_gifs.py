#!/usr/bin/env python3
"""make_ch11_gifs.py -- New Ch 05 (old ch11) animations:
  ch11-fig03       ncu MemoryWorkloadAnalysis sectors/request (SoA stride-1 vs AoS stride-3 vs column stride-32)
  ch11-fp-order    FP32 non-associative rounding vs cute.arch.atomic_add arrival order
  ch11-tree-reduce deterministic CTA pairwise tree reduction (sum_block_tree_kernel)

  python3 scripts/make_ch11_gifs.py [--out-dir DIR]
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import struct
from gifkit import *


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def sectors_touched(stride_elems, elem_bytes=4, warp=32, sector=32):
    return sorted({(t * stride_elems * elem_bytes) // sector for t in range(warp)})


assert [len(sectors_touched(s)) for s in (1, 3, 32)] == [4, 12, 32]

A, B, C = 2 ** 24, 1, 1
assert f32(f32(A + B) + C) == 16777216 and f32(A + f32(B + C)) == 16777218
assert f32(A + B) == 16777216


def ncu_sectors():
    T = "ncu MemoryWorkloadAnalysis: sectors/request (4 B loads)"
    CASES = [
        ("SoA stride 1:  gPx[i]", 1, GREEN, "4.0 sectors · 128 B / 128 B (100%) · < 4.5 PASS"),
        ("AoS stride 3:  gP[i, 0]", 3, AMBER, "12.0 sectors · 384 B / 128 B (33.3%) · > 4.5 fix_coalescing"),
        ("Col stride 32: gA[tidx, c]", 32, ROSE, "32.0 sectors · 1,024 B / 128 B (12.5%) · > 4.5 fix_coalescing"),
    ]
    SX0, SW = 28, 17.8  # 32 sector boxes across ~570 px

    def draw_strip(p, y, lit_set, col, max_slots=32, stride=1):
        for s in range(max_slots):
            on = s in lit_set
            p.rect(SX0 + s * SW, y, SW - 2, 22, fill=tint(col, 0.28) if on else CELL,
                   outline=col if on else GRID, width=1.3 if on else 1.0)
        # 128 B cache-line ticks every 4 sectors
        for cl in range(0, max_slots + 1, 4):
            xx = SX0 + cl * SW - 1
            p.line(xx, y + 24, xx, y + 29, MUTED, 1.0)

    def draw_gauge(p, y, sec_val, col):
        GX0, GW = 170, 396.0  # 0..32 sectors mapped across 396 px
        p.rect(GX0, y, GW, 20, fill=CELL, outline=GRID, width=1.0)
        p.rect(GX0, y, GW * (sec_val / 32.0), 20, fill=tint(col, 0.32), outline=col, width=1.4)
        cut_x = GX0 + GW * (4.5 / 32.0)
        p.line(cut_x, y - 10, cut_x, y + 25, ROSE, 1.6)
        p.text(cut_x + 5, y - 8, "triage > 4.5", 13, fill=ROSE, bold=True, anchor="lb")
        p.text(162, y + 10, "sectors/req", 13, fill=MUTED, anchor="rm")
        p.text(GX0 + GW + 8, y + 10, "%d / 32" % sec_val, 13, fill=col, bold=True, anchor="lm", mono=True)

    fr = []
    p = Panel(T, ["32 lanes (tidx = cute.arch.thread_idx()[0]) read 4 B each = 128 B useful.",
                  "Ideal is 4 sectors (32 B each). Above 4.5 sectors/req, ncu triage flags coalescing."])
    p.text(SX0, 62, "32 physical 32 B sectors (4 sectors = one 128 B cache line)", 13, fill=MUTED)
    draw_strip(p, 84, set(), BLUE)
    p.text(SX0, 122, "sector 0", 13, fill=MUTED)
    p.text(SX0 + 32 * SW - 2, 122, "sector 31", 13, fill=MUTED, anchor="ra")
    draw_gauge(p, 196, 4, BLUE)
    p.text(SX0, 250, "Ideal 4 B coalesced load: 32 × 4 B = 128 B = 4 sectors (100% sector efficiency)", 13, fill=BLUE, bold=True)
    fr.append((p, 2100))

    for label, stride, col, summary in CASES:
        secs = sectors_touched(stride)
        lit = set(range(32)) if stride == 32 else set(secs)
        sub_hdr = (
            "32 strided cache lines (1 sector used per 128 B line = 32 sectors total)"
            if stride == 32
            else "32 contiguous 32 B sectors (every 4 sectors = one 128 B cache line)"
        )
        cap = [
            "%s  →  %d sectors touched (%d B moved for 128 B useful)." % (label.strip(), len(secs), len(secs) * 32),
            "Sector efficiency = 4 / %d = %.1f%%." % (len(secs), 400.0 / len(secs)),
        ]
        p = Panel(T, cap)
        p.text(SX0, 54, label, 15, fill=col, bold=True, mono=True)
        p.text(SX0, 78, sub_hdr, 13, fill=MUTED)
        draw_strip(p, 100, lit, col)
        draw_gauge(p, 178, len(secs), col)
        p.text(SX0, 236, summary, 14, fill=col, bold=True)
        fr.append((p, 2200))

    # Final frame (also the single static summary keyframe): all 3 patterns + 4.5 cutoff
    p = Panel(T, ["Map tidx = cute.arch.thread_idx()[0] to stride 1 and split AoS structs into SoA",
                  "arrays so ncu sectors/request drops to 4.0 (100% sector efficiency)."])
    BX0, BW = 180, 312.0
    cut_x = BX0 + BW * (4.5 / 32.0)
    p.line(cut_x, 56, cut_x, 272, ROSE, 1.6)
    p.text(cut_x + 5, 58, "triage cutoff = 4.5", 13, fill=ROSE, bold=True, anchor="lb")
    for idx, (label, stride, col, _) in enumerate(CASES):
        nsec = len(sectors_touched(stride))
        eff = 400.0 / nsec
        yy = 74 + idx * 68
        p.text(18, yy + 4, label.split(":")[0], 13, fill=TEXT, bold=True)
        p.text(18, yy + 23, label.split(":")[1].strip(), 13, fill=col, mono=True)
        p.rect(BX0, yy + 4, BW, 20, fill=CELL, outline=GRID, width=1.0)
        p.rect(BX0, yy + 4, BW * (nsec / 32.0), 20, fill=tint(col, 0.30), outline=col, width=1.4)
        eff_s = "12.5%" if nsec == 32 else ("%.0f%%" % eff)
        p.text(BX0 + BW + 8, yy + 14, "%2d sec (%s)" % (nsec, eff_s), 13, fill=col, bold=True, anchor="lm", mono=True)
        # Exact 32-sector strip (32 * 9.75 = 312.0 px = BW) aligned 1-to-1 with bar & 4.5 cutoff
        cw = BW / 32.0
        for c in range(32):
            on = c < nsec
            p.rect(BX0 + c * cw, yy + 30, cw - 1.8, 9, fill=tint(col, 0.34) if on else WHITE,
                   outline=col if on else GRID, width=0.9)
        p.text(BX0 + BW + 8, yy + 34, "%d B moved" % (nsec * 32), 13, fill=MUTED, anchor="lm")
    fr.append((p, 3200))
    return fr


def numline(p, y, floats, sel=None, hollow=None, arrows=()):
    """floats on the line: 16,777,216 (x=150) and 16,777,218 (x=490); 217 sits in the middle, not a float"""
    X = {16777216: 150, 16777217: 320, 16777218: 490}
    p.line(70, y, 570, y, MUTED, 1.6)
    for v, x in X.items():
        if v in floats:
            p.rect(x - 6, y - 6, 12, 12, fill=BLUE if v != sel else ROSE)
        else:
            p.rect(x - 6, y - 6, 12, 12, fill=WHITE, outline=MUTED, width=1.4)
        p.text(x, y + 14, "{:,}".format(v), 13, anchor="mt", fill=TEXT if v in floats else MUTED)
    p.text(235, y + 40, "2 apart", 13, fill=MUTED, anchor="mt")
    p.text(405, y + 40, "2 apart", 13, fill=MUTED, anchor="mt")
    for (a, b, label, col) in arrows:
        p.arrow(X[a], y - 34, X[b], y - 34, col, 1.8)
        p.text((X[a] + X[b]) / 2, y - 40, label, 13, fill=col, anchor="mb", bold=True)


def fp_order():
    T = "FP32: the order of additions changes the bits"
    fr = []
    p = Panel(T, ["a = 2^24 = 16,777,216, b = 1, c = 1. Above 2^24 the floats are 2 apart,", "so 16,777,217 is not a float."])
    numline(p, 190, {16777216, 16777218})
    p.text(320, 110, "which sum do you get?", 17, fill=TEXT, anchor="mm", bold=True)
    fr.append((p, 2200))
    p = Panel(T, ["(a + b) + c, step 1: a + b = 16,777,217 is a tie between two floats.", "Round to nearest even gives 16,777,216."])
    numline(p, 190, {16777216, 16777218}, arrows=[(16777216, 16777217, "+ b", ROSE)])
    p.text(320, 110, "(a + b) + c", 17, fill=ROSE, anchor="mm", bold=True)
    p.text(320, 262, "tie → even → 16,777,216", 15, fill=ROSE, anchor="mm")
    fr.append((p, 2200))
    p = Panel(T, ["(a + b) + c, step 2: adding c = 1 meets the same tie and rounds the same way.", "Result 16,777,216: both 1s are lost."])
    numline(p, 190, {16777216, 16777218}, sel=16777216, arrows=[(16777216, 16777217, "+ c", ROSE)])
    p.text(320, 110, "(a + b) + c = 16,777,216", 17, fill=ROSE, anchor="mm", bold=True)
    fr.append((p, 2200))
    p = Panel(T, ["a + (b + c): add the small numbers first.", "b + c = 1 + 1 = 2, and 2 is a float."])
    numline(p, 190, {16777216, 16777218})
    p.text(320, 110, "a + (b + c)", 17, fill=BLUE, anchor="mm", bold=True)
    p.text(320, 262, "b + c = 2", 17, fill=BLUE, anchor="mm")
    fr.append((p, 2200))
    p = Panel(T, ["a + (b + c): 16,777,216 + 2 = 16,777,218, exact.", "Nothing was rounded away."])
    numline(p, 190, {16777216, 16777218}, sel=16777218, arrows=[(16777216, 16777218, "+ 2", BLUE)])
    p.text(320, 110, "a + (b + c) = 16,777,218", 17, fill=BLUE, anchor="mm", bold=True)
    fr.append((p, 2200))
    p = Panel(T, ["Same inputs, two orders, two answers. cute.arch.atomic_add keeps every", "update whole, but arrival order varies so the low bits can drift across runs."])
    p.text(320, 95, "(a + b) + c  =  16,777,216", 19, fill=ROSE, anchor="mm", bold=True)
    p.text(320, 140, "a + (b + c)  =  16,777,218", 19, fill=BLUE, anchor="mm", bold=True)
    p.text(320, 200, "≠", 28, fill=TEXT, anchor="mm", bold=True)
    p.text(320, 255, "Fix the order (sum_block_tree, gPartial[bidx]) and the bits repeat.", 15, anchor="mm")
    fr.append((p, 3000))
    return fr


def tree_reduce():
    T = "sum_block_tree_kernel: a fixed pairwise order"
    s = [1, 2, 3, 4, 5, 6, 7, 8]
    stages = []
    cur = list(s)
    for off in (4, 2, 1):
        new = list(cur)
        for t in range(off):
            new[t] = cur[t] + cur[t + off]
        stages.append((off, cur, new))
        cur = new
    assert stages[0][2][:4] == [6, 8, 10, 12] and stages[1][2][:2] == [16, 20] and stages[2][2][0] == 36
    X0, W, Y = 68, 60, 150

    def row(p, y, vals, active, color=None, upto=8, lab=''):
        for i in range(upto):
            on = i in active
            p.box(X0 + i * W, y, W - 6, 34, str(vals[i]), fill=tint(color, 0.18) if (on and color) else (CELL if i < upto else WHITE),
                  outline=color if (on and color) else MUTED, color=TEXT if (on or not color) else MUTED, bold=on)
            p.text(X0 + i * W + (W - 6) / 2, y + 38, "s[%d]" % i, 13, fill=MUTED, anchor="mt")
        p.text(8, y + 17, lab, 13, fill=MUTED, anchor="lm")

    fr = []
    p = Panel(T, ["Each CTA loads its values into shared memory: s = [1, 2, 3, 4, 5, 6, 7, 8]", "(the text's 8-value trace; sum_block_tree_kernel uses 256 per CTA)."])
    row(p, Y, s, set())
    fr.append((p, 2000))
    for off, before, after in stages:
        who = "tidx 0 does" if off == 1 else "tidx 0 … %d do" % (off - 1)
        p = Panel(T, ["off = %d: %s s[tidx] += s[tidx + %d]." % (off, who, off), "Each pair (tidx, tidx + %d) is fixed by code, not by arrival." % off])
        row(p, 90, before, set(range(2 * off)), AMBER, lab="before")
        p.text(320, 215, "s[tidx] + s[tidx + %d] for tidx = 0 … %d" % (off, off - 1), 15, fill=AMBER, anchor="mm")
        fr.append((p, 1800))
        line2 = (
            "tidx 0 writes gPartial[bidx] = s[0] = 36: one slot per CTA, no atomic."
            if off == 1
            else "The upper entries are not read again."
        )
        p = Panel(T, ["After cute.arch.sync_threads(): %s hold%s the new sum%s." % ("s[0]" if off == 1 else "s[0] … s[%d]" % (off - 1), "s" if off == 1 else "", "" if off == 1 else "s"), line2])
        row(p, 90, before, set(range(2 * off)), AMBER, lab="before")
        for t in range(off):
            p.arrow(X0 + (t + off) * W + (W - 6) / 2, 90 + 56, X0 + t * W + (W - 6) / 2 + 2, 215 - 6, AMBER, 1.4)
        row(p, 215, after, set(range(off)), GREEN, lab="after")
        fr.append((p, 2300))
    p = Panel(T, ["Offsets 4, 2, 1 give [6, 8, 10, 12], then [16, 20], then [36].", "tidx 0 writes gPartial[bidx] = s[0] = 36: one slot per CTA, no atomic."])
    row(p, Y, stages[2][2], {0}, GREEN)
    p.text(320, 95, "same input → same order → same bits", 17, anchor="mm", bold=True)
    fr.append((p, 3000))
    return fr


if __name__ == "__main__":
    out = out_dir_arg(__doc__)
    s = ncu_sectors()
    save_all(out, "ch11-fig03", s, [4])
    f = fp_order()
    save_all(out, "ch11-fp-order", f, [2, 4, 5])
    t = tree_reduce()
    save_all(out, "ch11-tree-reduce", t, [2, 4, 6])
