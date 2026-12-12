#!/usr/bin/env python3
"""make_ch02_gifs.py -- white-paper animated GIFs & static keyframes for New Ch 03 (old ch02).

  python3 scripts/make_ch02_gifs.py [--out-dir DIR] [--only ID ...] [--frames-dir DIR]

Generates deterministically (Pillow + DejaVu only, 0 external files):
  - ch02-fig01             : 32-lane sector coalescing across Strides 1, 2, and 32 (gX[s * tidx])
  - ch02-thread-index      : 2D CTA flattening tid = tx + ty * bx ((32,32) vs (16,4))
  - ch02-grid-stride       : grid-stride loop (stride = gdim * bdim, i = bidx * bdim + tidx, gY[i])
  - ch02-shfl-reduce       : arch.shuffle_sync_down reduction with partner arrows
  - ch02-scan-hillis-steele: arch.shuffle_sync_up inclusive scan + 17-addition summary
  - ch02-scan-blelloch     : Blelloch two-sweep exclusive scan (offset=1,2,4 / d=4,2,1)
  - figures/ch02-fig04.{svg,png,pdf}: static stand-in of Warp Sector & Shuffle Simulator
"""
import argparse
import math
import os
import time
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 3
LW, LH = 640, 364
MINPT = 11
BLUE, AMBER, GREEN, ROSE = (37, 99, 235), (217, 119, 6), (5, 150, 105), (220, 38, 38)
VIOLET = (124, 58, 237)
TEXT, MUTED, GRID, CELL, WHITE = (17, 24, 39), (71, 85, 105), (223, 225, 230), (248, 250, 252), (255, 255, 255)
FONT_DIR = os.environ.get("DEJAVU_FONT_DIR", "/usr/share/fonts/truetype/dejavu")
FONT = os.path.join(FONT_DIR, "DejaVuSans.ttf")
BOLD = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
MONO = os.path.join(FONT_DIR, "DejaVuSansMono.ttf")
_fonts = {}
HOLD, HOLD_LAST = 1100, 2800


def font(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(MONO if mono else (BOLD if bold else FONT), int(round(max(size, MINPT) * S)))
    return _fonts[k]


def tint(c, a):
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


def width(s, size=14, bold=False, mono=False):
    return font(size, bold, mono).getlength(s) / float(S)


def wrap(text, maxpx, size=13, bold=False, mono=False):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if width(t, size, bold, mono) <= maxpx:
            cur = t
        else:
            if cur:
                out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


class Panel:
    def __init__(self):
        self.im = Image.new("RGB", (LW * S, LH * S), WHITE)
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, fill=None, outline=None, width_px=1.0):
        self.d.rectangle(
            [x * S, y * S, (x + w) * S - 1, (y + h) * S - 1],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width_px * S))) if outline else 0,
        )

    def line(self, x1, y1, x2, y2, fill=MUTED, width_px=1.0):
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=max(1, int(round(width_px * S))))

    def arrow(self, x1, y1, x2, y2, fill=BLUE, width_px=1.5):
        self.line(x1, y1, x2, y2, fill=fill, width_px=width_px)
        a = math.atan2(y2 - y1, x2 - x1)
        h = 5.5
        pts = [
            (x2, y2),
            (x2 - h * math.cos(a - 0.45), y2 - h * math.sin(a - 0.45)),
            (x2 - h * math.cos(a + 0.45), y2 - h * math.sin(a + 0.45)),
        ]
        self.d.polygon([(px * S, py * S) for px, py in pts], fill=fill)

    def text(self, x, y, s, size=13, fill=TEXT, bold=False, mono=False, anchor="la"):
        self.d.text((x * S, y * S), str(s), font=font(size, bold, mono), fill=fill, anchor=anchor)

    def box(self, x, y, w, h, fill=None, outline=None, width_px=1.0, label=None, size=13, color=TEXT, bold=False, mono=False):
        self.rect(x, y, w, h, fill=fill, outline=outline, width_px=width_px)
        if label is not None:
            self.text(x + w / 2, y + h / 2, label, size=size, fill=color, bold=bold, mono=mono, anchor="mm")


def base(title, caption):
    p = Panel()
    p.text(16, 8, title, 17, bold=True)
    raw = " ".join(caption) if isinstance(caption, list) else caption
    for i, ln in enumerate(wrap(raw, 608, size=13)[:2]):
        p.text(16, 324 + i * 18, ln, 13, fill=MUTED)
    return p


# =================================================================== 1. ch02-fig01 (32-lane sector waste)
def ch02_fig01():
    # Show the first sector at word resolution, then count all sectors in the warp.
    # The base is 128 B aligned. Every touched sector has the same occupancy
    # for these strides, including stride 32, which skips three sectors per line.
    modes = [(1, (15, 111, 97)), (2, (29, 78, 183)), (32, (172, 64, 22))]
    frames = []
    for active in range(len(modes)):
        p = Panel()
        p.text(16, 9, "How much of each 32 B sector is used?", 19, bold=True)
        p.text(16, 38, "gX[stride * lane]", 14, fill=MUTED, mono=True)
        p.text(624, 38, "128 B aligned base  ·  32 lanes × 4 B = 128 B", 14, fill=MUTED, anchor="ra")
        p.text(16, 72, "Stride", 14, bold=True)
        p.text(88, 72, "Sector 0  ·  lane ID per word", 14, bold=True)
        p.text(360, 72, "Full warp", 14, bold=True)
        p.text(624, 72, "Used", 14, bold=True, anchor="ra")
        for row, (stride, color) in enumerate(modes):
            y = 96 + row * 74
            p.line(16, y, 624, y, GRID)
            p.text(36, y + 29, stride, 19, fill=color, bold=True, anchor="mm")
            words = {lane * stride: lane for lane in range(32)}
            sectors = {word // 8 for word in words}
            lines = {word // 32 for word in words}
            used = sum(word in words for word in range(8))
            assert (len(sectors), len(lines)) == [(4, 1), (8, 2), (32, 32)][row]
            assert used * len(sectors) == 32
            for word in range(8):
                selected = word in words and row <= active
                p.box(88 + word * 31, y + 13, 29, 32,
                      fill=color if selected else CELL, outline=color if selected else GRID,
                      label=words[word] if selected else None, size=16, bold=True, color=WHITE)
            if row > active:
                continue
            p.text(88, y + 48, f"{used * 4} B used  ·  {(8 - used) * 4} B unused", 13, fill=MUTED)
            p.text(360, y + 17, f"{len(sectors)} sectors  ·  {len(lines)} line{'s' if len(lines) > 1 else ''}", 14)
            p.text(360, y + 43, f"{len(sectors)} × 32 B = {32 * len(sectors):,} B", 14, fill=MUTED)
            p.text(624, y + 35, f"{100 * used / 8:g}%", 19, fill=color, bold=True, anchor="rm")
        p.line(16, 318, 624, 318, GRID)
        notes = [
            "Eight consecutive lanes fill one sector. Four sectors fit in one 128 B line.",
            "Skipping alternate words halves the useful bytes per sector.",
            "At stride ≥ 8 each lane needs its own sector, so utilization stays at 12.5%.",
        ]
        p.text(16, 330, notes[active], 14, fill=MUTED)
        frames.append((p, 3400 if active == 2 else 2200))
    return frames, [2]


# =================================================================== 2. ch02-thread-index
def ch02_thread_index():
    frames = []
    CS = 7.8
    GX, GY = 32, 56

    def tid_of(tx, ty, bx):
        return tx + ty * bx

    assert [tid_of(0, 2, 32), tid_of(31, 2, 32), tid_of(6, 2, 32)] == [64, 95, 70]

    def grid_panel(title, caption, warp, side, thread=None, allw=False):
        p = base(title, caption)
        for y in range(32):
            for x in range(32):
                w = tid_of(x, y, 32) // 32
                hot = w == warp or allw
                col = BLUE if w % 2 == 0 else AMBER
                p.box(GX + x * CS, GY + y * CS, CS, CS, fill=col if hot else tint(col, 0.12), outline=WHITE if not hot else None)
        if thread:
            tx_, ty_ = thread
            p.rect(GX + tx_ * CS - 2, GY + ty_ * CS - 2, CS + 4, CS + 4, fill=ROSE, outline=WHITE, width_px=1.0)
        p.rect(GX, GY, 32 * CS, 32 * CS, outline=MUTED, width_px=1.2)
        p.text(GX, GY - 5, "tx = 0..31 (arch.thread_idx()[0])", 13, fill=MUTED, mono=True, anchor="lb")
        for i, (t, col, b, mn) in enumerate(side):
            p.text(302, 64 + i * 24, t, 13.5, fill=col, bold=b, mono=mn)
        return p

    for w in range(3):
        col = BLUE if w % 2 == 0 else AMBER
        side = [
            ("tx, ty, _ = arch.thread_idx()", TEXT, True, True),
            ("bx, by, _ = arch.block_dim()", TEXT, False, True),
            ("tid = tx + ty * bx   (bx = 32)", BLUE, True, True),
            (f"warp {w}: row ty = {w}", col, True, False),
            (f"tid = {32 * w} .. {32 * w + 31}", col, True, True),
            ("lane = tid % 32 == tx", GREEN, True, True),
        ]
        frames.append((
            grid_panel(
                "2D CTA flattened row-major into 32-lane warps",
                "Hardware slices warps every 32 consecutive tid values. When bx = 32, each row ty is one warp.",
                w,
                side,
            ),
            int(HOLD * (1.6 if w == 2 else 1.1)),
        ))

    side_70 = [
        ("block = (32, 32, 1)", MUTED, False, True),
        ("tid = tx + ty * 32", TEXT, True, True),
        ("Example thread (tx=6, ty=2):", ROSE, True, False),
        ("tid  = 6 + 2 * 32 = 70", ROSE, True, True),
        ("warp = 70 // 32   = 2", BLUE, True, True),
        ("lane = 70 % 32    = 6 (= tx)", GREEN, True, True),
    ]
    frames.append((
        grid_panel(
            "(a) block=(32, 32): tid = 70 is (tx = 6, ty = 2), lane 6 of warp 2",
            "Because bx = 32 is a multiple of 32, consecutive warp lanes step tx = 0..31 along one row.",
            2,
            side_70,
            thread=(6, 2),
        ),
        int(HOLD * 1.8),
    ))

    cs = 14
    p_16 = Panel()
    p_16.text(16, 10, "(b) block=(16, 4): bx = 16 < 32 makes each warp straddle 2 rows", 15.8, bold=True)
    for i, ln in enumerate(wrap("Warp 0 (tid 0..31) spans rows ty = 0 and ty = 1; lane = tid % 32 = tx + 16 * (ty % 2).", 608, size=13)[:2]):
        p_16.text(16, 324 + i * 18, ln, 13, fill=MUTED)
    gx, gy = 36, 92
    for y in range(4):
        for x in range(16):
            w = tid_of(x, y, 16) // 32
            p_16.box(gx + x * cs, gy + y * cs, cs, cs, fill=BLUE if w == 0 else AMBER, outline=WHITE)
    p_16.rect(gx, gy, 16 * cs, 4 * cs, outline=MUTED, width_px=1.2)
    p_16.text(gx, gy - 6, "tx = 0..15 (bx = 16)", 13, fill=MUTED, mono=True, anchor="lb")
    p_16.text(286, 88, "block = (16, 4, 1)  →  tid = tx + ty * 16", 13.5, bold=True, mono=True)
    p_16.text(286, 118, "warp 0 (tid 0..31):  rows ty = 0 and ty = 1", 13.5, fill=BLUE, bold=True)
    p_16.text(286, 146, "warp 1 (tid 32..63): rows ty = 2 and ty = 3", 13.5, fill=AMBER, bold=True)
    p_16.text(286, 180, "Split row jump across lanes 15→16 breaks", 13, fill=MUTED)
    p_16.text(286, 200, "single-row coalescing unless rows pack tightly.", 13, fill=MUTED)
    frames.append((p_16, HOLD_LAST))
    # Stack (a) tid=70 in (32,32) and (b) (16,4) straddling warp into static PNG/PDF!
    return frames, [3, 4]


# =================================================================== 3. ch02-grid-stride
def ch02_grid_stride():
    n, nb, bs = 10, 2, 4
    stride = nb * bs
    passes = [list(range(start, start + stride)) for start in range(0, n, stride)]
    written = [i for indices in passes for i in indices if i < n]
    assert written == list(range(n)) and passes[1][:2] == [8, 9]

    # A column follows one thread down the page. The output row stays in
    # contiguous memory order, with the two passes distinguished by color.
    colors = [(29, 78, 183), (15, 111, 97)]
    notes = [
        "Each thread starts at its global index t = bidx * bdim + tidx.",
        "The first pass writes elements 0 through 7. Two elements remain.",
        "Add 8 to each index. Threads t2 through t7 reach i ≥ 10 and exit.",
        "Only t0 and t1 write elements 8 and 9. Their next indices (16, 17) exceed n.",
    ]
    frames = []
    write_steps = (1, 3)
    for step, note in enumerate(notes):
        p = Panel()
        p.text(16, 9, "Grid-stride loop", 19, bold=True)
        p.text(624, 12, "n = 10   ·   stride = 2 CTAs × 4 threads = 8", 15, fill=MUTED, anchor="ra")
        x0, dx = 121, 63
        for b in range(nb):
            x = x0 + b * bs * dx
            p.box(x, 50, bs * dx - 5, 26, fill=tint(MUTED, 0.11), label=f"CTA {b}", size=14, bold=True)
        p.text(16, 98, "Thread", 14, fill=MUTED, anchor="lm")
        p.text(16, 146, "i = t", 15, fill=colors[0], mono=True, anchor="lm")
        p.text(16, 214, "i = t + 8", 15, fill=colors[1], mono=True, anchor="lm")
        for t in range(stride):
            x, center = x0 + t * dx, x0 + t * dx + (dx - 5) / 2
            p.text(center, 98, f"t{t}", 16, mono=True, bold=True, anchor="mm")
            for k, indices in enumerate(passes):
                index, y = indices[t], 128 + 68 * k
                visible = k == 0 or step >= 2
                valid = index < n
                marked = valid and step >= write_steps[k]
                color = colors[k] if valid else MUTED
                if k == 1 and visible:
                    p.arrow(center, 168, center, 192, fill=color, width_px=1.4)
                p.box(x, y, dx - 5, 36, fill=color if marked else CELL,
                      outline=color if visible and valid else GRID,
                      label=index if visible else None, size=17, bold=valid, color=WHITE if marked else color)
                if visible and not valid:
                    p.text(center, y + 46, "exit", 13, fill=MUTED, anchor="mm")
        p.line(16, 255, 624, 255, GRID)
        p.text(16, 291, "gY index", 15, mono=True, anchor="lm")
        for i in written:
            k = i // stride
            marked = step >= write_steps[k]
            p.box(x0 + i * 50.4, 273, 46, 36, fill=colors[k] if marked else CELL,
                  outline=colors[k] if marked else GRID, label=i, size=16, bold=marked,
                  color=WHITE if marked else MUTED)
        p.text(16, 329, note, 14, fill=MUTED)
        frames.append((p, 3400 if step == 3 else 2100))
    return frames, [3]


# =================================================================== 4. ch02-shfl-reduce
def shfl_down_steps(vals):
    rows, cur = [list(vals)], list(vals)
    off = len(vals) // 2
    while off >= 1:
        cur = [cur[l] + (cur[l + off] if l + off < len(cur) else cur[l]) for l in range(len(cur))]
        rows.append(list(cur))
        off //= 2
    return rows


TX0, TY0, TRH, TBH, TCW = 156, 66, 62, 30, 56


def lane_header(p):
    p.text(TX0 - 10, 44, "lane", 13.5, fill=MUTED, anchor="ra", mono=True)
    for l in range(8):
        p.text(TX0 + l * TCW + (TCW - 3) / 2, 44, str(l), 13.5, fill=MUTED, anchor="ma", mono=True)


def table_rows(p, labels, rows, shown, highlight=None):
    for r in range(shown):
        y = TY0 + r * TRH
        p.text(TX0 - 10, y + TBH / 2, labels[r], 13, fill=MUTED, anchor="rm", mono=True)
        for l, v in enumerate(rows[r]):
            fill, col, bold = CELL, TEXT, False
            if highlight:
                fill, col, bold = highlight(r, l, v, fill, col, bold)
            p.box(TX0 + l * TCW, y, TCW - 3, TBH, fill=fill, outline=GRID, label=v, color=col, bold=bold, mono=True)


def row_arrows(p, row_idx, pairs, color):
    y_prev, y_cur = TY0 + (row_idx - 1) * TRH + TBH, TY0 + row_idx * TRH
    for src, dst in pairs:
        p.arrow(TX0 + src * TCW + (TCW - 3) / 2, y_prev + 1, TX0 + dst * TCW + (TCW - 3) / 2, y_cur - 1, fill=color, width_px=1.3)


def ch02_shfl_reduce():
    vals = [3, 1, 4, 1, 5, 9, 2, 6]
    rows = shfl_down_steps(vals)
    assert rows == [
        [3, 1, 4, 1, 5, 9, 2, 6],
        [8, 10, 6, 7, 10, 18, 4, 12],
        [14, 17, 16, 25, 14, 30, 8, 24],
        [31, 33, 41, 39, 44, 38, 32, 48],
    ]
    labels = ["start", "off = 4", "off = 2", "off = 1"]
    offs = [0, 4, 2, 1]
    caps = [
        "8-lane toy warp: each step runs v += arch.shuffle_sync_down(v, off) in registers.",
        "off = 4: lane l adds lane l + 4 (lane 0: 3 + 5 = 8). Out-of-range lanes 4..7 clamp to themselves.",
        "off = 2: lane 0 adds lane 2 (8 + 6 = 14); lane 1 adds lane 3 (10 + 7 = 17).",
        "off = 1: lane 0 adds lane 1 (14 + 17 = 31), completing the 8-lane sum in log2(8) = 3 steps.",
    ]

    def hl_step(r, l, v, fill, col, bold):
        return (tint(GREEN, 0.25), GREEN, True) if (l == 0 and r > 0) else (fill, col, bold)

    frames = []
    for shown in range(1, 5):
        p = base("arch.shuffle_sync_down reduction: lane 0 gathers the sum", caps[shown - 1])
        lane_header(p)
        table_rows(p, labels, rows, shown, hl_step)
        for r_i in range(1, shown):
            o = offs[r_i]
            row_arrows(p, r_i, [(l + o, l) for l in range(8) if l + o < 8 and l > 0], tint(BLUE, 0.45))
            row_arrows(p, r_i, [(o, 0)], BLUE)
        frames.append((p, int(HOLD * 1.4)))

    p_final = base(
        "arch.shuffle_sync_down: read the warp sum from lane 0 only",
        "Lane 0 follows 3 -> 8 -> 14 -> 31; lanes 1..7 hold overlapping sums (33, 41, ...). A 32-lane warp uses off = 16, 8, 4, 2, 1.",
    )
    lane_header(p_final)
    table_rows(
        p_final,
        labels,
        rows,
        4,
        lambda r, l, v, f, c, b: (tint(GREEN, 0.28), GREEN, True)
        if (l == 0 and r > 0)
        else ((tint(ROSE, 0.16), ROSE, False) if (r == 3 and l > 0) else (f, c, b)),
    )
    for r_i in range(1, 4):
        o = offs[r_i]
        row_arrows(p_final, r_i, [(l + o, l) for l in range(8) if l + o < 8 and l > 0], tint(BLUE, 0.40))
        row_arrows(p_final, r_i, [(o, 0)], GREEN)
    frames.append((p_final, HOLD_LAST))
    return frames, [4]


# =================================================================== 5. ch02-scan-hillis-steele
def ch02_scan_hillis_steele():
    vals = [2, 5, 1, 4, 3, 6, 0, 2]
    rows, cur, adds = [list(vals)], list(vals), 0
    for off in (1, 2, 4):
        cur = [cur[l] + (cur[l - off] if l >= off else 0) for l in range(8)]
        adds += 8 - off
        rows.append(list(cur))
    assert rows[1:] == [[2, 7, 6, 5, 7, 9, 6, 2], [2, 7, 8, 12, 13, 14, 13, 11], [2, 7, 8, 12, 15, 21, 21, 23]] and adds == 17
    labels = ["start", "off = 1", "off = 2", "off = 4"]
    offs = [0, 1, 2, 4]
    caps = [
        "Hillis-Steele warp scan: prev = arch.shuffle_sync_up(v, off); if lane >= off: v += prev.",
        "off = 1 (7 adds): lanes 1..7 add lane - 1 -> [2, 7, 6, 5, 7, 9, 6, 2].",
        "off = 2 (6 adds): lanes 2..7 add lane - 2 -> [2, 7, 8, 12, 13, 14, 13, 11].",
        "off = 4 (4 adds): lanes 4..7 add lane - 4 -> [2, 7, 8, 12, 15, 21, 21, 23].",
    ]
    frames = []
    for shown in range(1, 5):
        p = base("Hillis-Steele inclusive scan (arch.shuffle_sync_up)", caps[shown - 1])
        lane_header(p)
        table_rows(
            p,
            labels,
            rows,
            shown,
            lambda r, l, v, f, c, b, sh=shown: (tint(BLUE, 0.24), BLUE, True) if (r > 0 and l >= offs[r] and r == sh - 1) else (f, c, b),
        )
        if shown > 1:
            o = offs[shown - 1]
            row_arrows(p, shown - 1, [(l - o, l) for l in range(o, 8)], tint(BLUE, 0.65))
        frames.append((p, int(HOLD * 1.35)))

    p_sum = Panel()
    p_sum.text(16, 10, "Hillis-Steele scan: 7 + 6 + 4 = 17 adds (32 lanes: 129 adds)", 16, bold=True)
    for i, ln in enumerate(wrap("prev = arch.shuffle_sync_up(v, off) runs across all lanes; if lane >= off: v += prev finishes 32 lanes in 5 register steps.", 608, size=13)[:2]):
        p_sum.text(16, 324 + i * 18, ln, 13, fill=MUTED)
    lane_header(p_sum)
    table_rows(
        p_sum,
        labels,
        rows,
        4,
        lambda r, l, v, f, c, b: (tint(GREEN, 0.26), GREEN, True) if r == 3 else (f, c, b),
    )
    for r_i in range(1, 4):
        o = offs[r_i]
        row_arrows(p_sum, r_i, [(l - o, l) for l in range(o, 8)], tint(BLUE, 0.50))
    frames.append((p_sum, HOLD_LAST))
    return frames, [4]


# =================================================================== 6. ch02-scan-blelloch
def blelloch_steps(vals):
    s, n = list(vals), len(vals)
    out = [("s[0..7] in", list(s), [])]
    offset, d = 1, n // 2
    while d > 0:
        ch = []
        for tid in range(d):
            ai = offset * (2 * tid + 1) - 1
            bi = offset * (2 * tid + 2) - 1
            s[bi] += s[ai]
            ch.append(bi)
        out.append((f"up off={offset} (d={d})", list(s), ch))
        offset <<= 1
        d >>= 1
    s[n - 1] = 0
    out.append(("set s[7] = 0", list(s), [n - 1]))
    d = 1
    while d < n:
        offset >>= 1
        ch = []
        for tid in range(d):
            ai = offset * (2 * tid + 1) - 1
            bi = offset * (2 * tid + 2) - 1
            t = s[ai]
            s[ai] = s[bi]
            s[bi] += t
            ch += [ai, bi]
        out.append((f"dn off={offset} (d={d})", list(s), sorted(ch)))
        d <<= 1
    return out


def ch02_scan_blelloch():
    steps = blelloch_steps([3, 1, 7, 0, 4, 1, 6, 3])
    want = [
        [3, 1, 7, 0, 4, 1, 6, 3],
        [3, 4, 7, 7, 4, 5, 6, 9],
        [3, 4, 7, 11, 4, 5, 6, 14],
        [3, 4, 7, 11, 4, 5, 6, 25],
        [3, 4, 7, 11, 4, 5, 6, 0],
        [3, 4, 7, 0, 4, 5, 6, 11],
        [3, 0, 7, 4, 4, 11, 6, 16],
        [0, 3, 4, 11, 11, 15, 16, 22],
    ]
    assert [st[1] for st in steps] == want
    X0, Y0, RH, CW = 212, 64, 29, 48
    caps = [
        "Work-efficient Blelloch exclusive scan in SMEM s[0..7]: 2(N - 1) = 14 additions.",
        "Up-sweep offset=1 (d=4 active threads): neighbor pairs s[1], s[3], s[5], s[7].",
        "Up-sweep offset=2 (d=2 active threads): 4-element partial sums s[3]=11, s[7]=14.",
        "Up-sweep offset=4 (d=1 active thread): root s[7] = 11 + 14 = 25 (total block sum).",
        "Clear root s[7] = 0 (after saving block sum 25 to gBlockSum[bidx]).",
        "Down-sweep offset=4 (d=1): swap & add at (ai=3, bi=7) -> s[3]=0, s[7]=11.",
        "Down-sweep offset=2 (d=2): propagate prefixes to (1,3) and (5,7).",
        "Down-sweep offset=1 (d=4): exclusive scan [0, 3, 4, 11, 11, 15, 16, 22] matches blelloch_scan.py.",
    ]
    frames = []
    for shown in range(1, 9):
        p = base("Blelloch two-sweep exclusive scan (offset = 1, 2, 4; d = 4, 2, 1)", caps[shown - 1])
        p.text(X0 - 10, 44, "step \\ s[k]", 13, fill=MUTED, anchor="ra", mono=True)
        for l in range(8):
            p.text(X0 + l * CW + (CW - 3) / 2, 44, str(l), 13, fill=MUTED, anchor="ma", mono=True)
        for r in range(shown):
            lab, arr, ch = steps[r]
            y = Y0 + r * RH
            p.text(X0 - 10, y + (RH - 4) / 2, lab, 13, fill=MUTED, anchor="rm", mono=True)
            col = BLUE if lab.startswith("up") else (AMBER if lab.startswith("set") else GREEN)
            for l, v in enumerate(arr):
                hot = (r == shown - 1) and (l in ch)
                p.box(
                    X0 + l * CW,
                    y,
                    CW - 3,
                    RH - 4,
                    fill=tint(col, 0.25) if (l in ch) else CELL,
                    outline=col if hot else GRID,
                    width_px=1.6 if hot else 0.9,
                    label=v,
                    color=col if (l in ch) else TEXT,
                    bold=(l in ch),
                    mono=True,
                )
        frames.append((p, HOLD_LAST if shown == 8 else int(HOLD * 1.2)))
    return frames, [7]


def write_fig04_static(out_dir):
    """Static stand-in SVG + PNG + PDF for web/ch02-fig04.html (Warp Sector & Shuffle Simulator)."""
    p = Panel()
    p.text(16, 10, "Interactive Lab — Warp 32 B Sector & Shuffle Simulator", 16.2, bold=True)
    for i, ln in enumerate(wrap("Evaluates touched 32 B sectors, 128 B cache lines, η_sector = B_useful / (N_sectors · 32) at B300 8 TB/s, plus 32-lane shuffles.", 608, size=12.5)[:2]):
        p.text(16, 324 + i * 17, ln, 12.5, fill=MUTED)
    rows = [
        ("Stride 1 · Float32 (default)", "gX[tidx]", 4, 1, 128, 128, "100.0%", "8.00 TB/s", GREEN),
        ("Misaligned +4 B · Float32", "gX[1 + tidx]", 5, 2, 160, 128, "80.0%", "6.40 TB/s", AMBER),
        ("12 B AoS struct (.x field)", "gPts[tidx].x", 12, 3, 384, 128, "33.3%", "2.67 TB/s", AMBER),
        ("Stride 8 · Float32 (32 B)", "gX[8 * tidx]", 32, 8, 1024, 128, "12.5%", "1.00 TB/s", ROSE),
        ("128-bit TiledCopy (16 B)", "tIn -> rVal", 16, 4, 512, 512, "100.0%", "8.00 TB/s", BLUE),
    ]
    headers = [("Preset", 20), ("Access", 226), ("Sec", 344), ("Moved", 394), ("Eff", 468), ("B300 BW", 542)]
    p.rect(16, 44, 608, 178, fill=CELL, outline=GRID, width_px=1.0)
    for h_txt, hx in headers:
        p.text(hx, 52, h_txt, 11.8, fill=MUTED, bold=True)
    p.line(20, 72, 620, 72, fill=GRID, width_px=1.0)
    for idx, (name, expr, nsec, _nl, moved, _use, eff, ebw, col) in enumerate(rows):
        ry = 80 + idx * 27
        p.text(20, ry, name, 11.5, fill=TEXT, bold=(idx == 0))
        p.text(226, ry, expr, 11.5, fill=BLUE if idx == 4 else MUTED, mono=True)
        p.text(348, ry, str(nsec), 11.5, fill=col, bold=True, mono=True)
        p.text(394, ry, f"{moved} B", 11.5, fill=TEXT, mono=True)
        p.text(468, ry, eff, 11.5, fill=col, bold=True, mono=True)
        p.text(542, ry, ebw, 11.5, fill=col, bold=True, mono=True)

    # Bottom card: 32-lane shuffle tracer summary
    p.rect(16, 234, 608, 78, fill=CELL, outline=GRID, width_px=1.0)
    p.text(24, 242, "Warp Shuffle Step Tracer (lanes 0..31 = 1..32, expected sum = 528):", 12, bold=True)
    p.text(24, 266, "• arch.shuffle_sync_down (16,8,4,2,1): step 5 → lane 0 = 528 (lane 0 only)", 11.2, fill=GREEN, mono=True)
    p.text(24, 288, "• arch.shuffle_sync_bfly (16,8,4,2,1): step 5 → all 32 lanes = 528", 11.2, fill=BLUE, mono=True)

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    im_png = p.im.resize((1280, 728), Image.LANCZOS)
    im_png.save(os.path.join(fig_dir, "ch02-fig04.png"), optimize=True)
    im_png.save(
        os.path.join(fig_dir, "ch02-fig04.pdf"),
        "PDF",
        resolution=1280 / 5.75,
        creationDate=time.gmtime(0),
        modDate=time.gmtime(0),
    )
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 270" role="img" aria-label="Warp 32 B Sector and Shuffle Simulator presets" style="background:#ffffff;color:#111827;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;">
  <rect x="8" y="8" width="744" height="254" rx="8" fill="#f8fafc" stroke="#dfe1e6"/>
  <text x="22" y="32" font-size="14" font-weight="700">Warp 32 B Sector &amp; Shuffle Simulator — Key Presets at B300 8.0 TB/s</text>
  <g font-size="11.5" font-family="monospace">
    <text x="22" y="60" fill="#64748b" font-weight="700">Preset                        Access              Sectors   Moved    Efficiency   Eff. BW</text>
    <text x="22" y="84" fill="#059669" font-weight="700">Stride 1 · Float32 (default)  gX[tidx]                 4     128 B     100.0%     8.00 TB/s</text>
    <text x="22" y="106" fill="#d97706">Misaligned +4 B · Float32     gX[1 + tidx]             5     160 B      80.0%     6.40 TB/s</text>
    <text x="22" y="128" fill="#d97706">12 B AoS struct (.x field)    gPts[tidx].x            12     384 B      33.3%     2.67 TB/s</text>
    <text x="22" y="150" fill="#dc2626" font-weight="700">Stride 8 · Float32 (32 B)     gX[8 * tidx]            32   1,024 B      12.5%     1.00 TB/s</text>
    <text x="22" y="172" fill="#2563eb" font-weight="700">128-bit TiledCopy (4×Float32) tIn -&gt; rVal (16 B)      16     512 B     100.0%     8.00 TB/s</text>
  </g>
  <line x1="22" y1="190" x2="738" y2="190" stroke="#dfe1e6"/>
  <text x="22" y="214" font-size="12" fill="#059669" font-family="monospace">arch.shuffle_sync_down(v, 16..1) on 1..32 → step 5: lane 0 = 528</text>
  <text x="22" y="236" font-size="12" fill="#2563eb" font-family="monospace">arch.shuffle_sync_bfly(v, 16..1) on 1..32 → step 5: all 32 lanes = 528</text>
</svg>
"""
    with open(os.path.join(fig_dir, "ch02-fig04.svg"), "w", encoding="utf-8") as fh:
        fh.write(svg)
    print("ch02-fig04 static stand-in: wrote figures/ch02-fig04.{svg,png,pdf}")


GIFS = {
    "ch02-fig01": ch02_fig01,
    "ch02-thread-index": ch02_thread_index,
    "ch02-grid-stride": ch02_grid_stride,
    "ch02-shfl-reduce": ch02_shfl_reduce,
    "ch02-scan-hillis-steele": ch02_scan_hillis_steele,
    "ch02-scan-blelloch": ch02_scan_blelloch,
}


def write(fid, frames, keys, out_dir, frames_dir):
    ims = [p.im.resize((960, 546), Image.LANCZOS) for p, _ in frames]
    durs = [d for _, d in frames]
    sheet = Image.new("RGB", (960, 546 * len(ims)))
    for i, f in enumerate(ims):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in ims]
    gif = os.path.join(out_dir, "web", fid + ".gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)

    if isinstance(keys, int):
        keys = [keys]
    kf = [frames[k][0].im.resize((1280, 728), Image.LANCZOS) for k in keys]
    strip = Image.new("RGB", (1280, len(kf) * 728 + 8 * (len(kf) - 1)), (203, 213, 225))
    for i, f in enumerate(kf):
        strip.paste(f, (0, i * (728 + 8)))
    fig = os.path.join(out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    strip.save(os.path.join(fig, fid + ".png"), optimize=True)
    strip.save(os.path.join(fig, fid + ".pdf"), "PDF", resolution=1280 / 5.75, creationDate=time.gmtime(0), modDate=time.gmtime(0))
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
        for i, f in enumerate(ims):
            f.save(os.path.join(frames_dir, "%s-%02d.png" % (fid, i)))
    print("%-24s %2d frames  %7d bytes  keys=%s" % (fid, len(ims), os.path.getsize(gif), keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--frames-dir", default=None)
    a = ap.parse_args()
    for fid, fn in GIFS.items():
        if a.only and fid not in a.only:
            continue
        frames, keys = fn()
        write(fid, frames, keys, a.out_dir, a.frames_dir)
    if not a.only or "ch02-fig04" in a.only:
        write_fig04_static(a.out_dir)


if __name__ == "__main__":
    main()
