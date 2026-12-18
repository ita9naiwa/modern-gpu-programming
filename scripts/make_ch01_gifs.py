#!/usr/bin/env python3
"""make_ch01_gifs.py -- white-paper animated GIFs and static keyframes for Chapter 01.

  python3 scripts/make_ch01_gifs.py [--out-dir DIR] [--only ID ...] [--frames-dir DIR]

Generates deterministically (Pillow + DejaVu only, 0 external files):
  - ch01-latency-hiding : Little's law warp-scheduler slots (c = 8, L = 600, 1 vs 16 vs 76 warps)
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
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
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


def wrap(text, maxpx, size=14, bold=False, mono=False):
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

    def dashed_line(self, x1, y1, x2, y2, fill=MUTED, width_px=1.2, dash=6, gap=4):
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist == 0:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(pos + dash, dist)
            self.line(x1 + ux * pos, y1 + uy * pos, x1 + ux * end, y1 + uy * end, fill=fill, width_px=width_px)
            pos += dash + gap

    def circle(self, cx, cy, r, fill=BLUE, outline=WHITE, width_px=1.2):
        self.d.ellipse(
            [(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width_px * S))) if outline else 0,
        )

    def text(self, x, y, s, size=14, fill=TEXT, bold=False, mono=False, anchor="la"):
        self.d.text((x * S, y * S), str(s), font=font(size, bold, mono), fill=fill, anchor=anchor)

    def box(self, x, y, w, h, fill=None, outline=None, width_px=1.0, label=None, size=14, color=TEXT, bold=False, mono=False):
        self.rect(x, y, w, h, fill=fill, outline=outline, width_px=width_px)
        if label is not None:
            self.text(x + w / 2, y + h / 2, label, size=size, fill=color, bold=bold, mono=mono, anchor="mm")


def base(title, caption):
    p = Panel()
    p.text(16, 10, title, 17, bold=True)
    raw = " ".join(caption) if isinstance(caption, list) else caption
    lines = wrap(raw, 608, size=13)
    for i, ln in enumerate(lines[:2]):
        p.text(16, 324 + i * 18, ln, 13, fill=MUTED)
    return p

def ch01_latency_hiding():
    c, L = 8, 600
    period = c + L
    need = 1 + L // c
    per_sched = 64 // 4
    assert (period, need, per_sched) == (608, 76, 16)
    X0, X1 = 36, 604
    sx = (X1 - X0) / float(period)

    def draw_single(n, title, caption):
        p = base(title, caption)
        p.text(X0, 44, "Issue slots of one SM sub-partition scheduler across c + L = 608 cycles", 13, fill=MUTED)
        y = 66
        p.box(X0, y, X1 - X0, 24, fill=CELL, outline=GRID)
        for w in range(n):
            p.box(X0 + w * c * sx, y, c * sx, 24, fill=BLUE if w % 2 == 0 else tint(BLUE, 0.55))
        pct = (n * c) / float(period) * 100.0
        p.text(X0, y + 30, f"{n * c} / {period} slots active ({pct:.1f}%)", 11.5, fill=BLUE, bold=True)
        p.text(X1, y + 30, "blue: issuing (c = 8)   amber: waiting on HBM (L = 600)", 11.5, fill=MUTED, anchor="ra")
        y0 = 124
        rh = min(12.0, 165.0 / n)
        for w in range(n):
            yy = y0 + w * (rh + (1.0 if rh > 4 else 0.25))
            xs = X0 + w * c * sx
            if (w + 1) * c < period:
                p.rect(xs + c * sx, yy, (period - (w + 1) * c) * sx, rh, fill=tint(AMBER, 0.35))
            p.rect(xs, yy, max(c * sx, 1.5), rh, fill=BLUE if w % 2 == 0 else tint(BLUE, 0.6))
        return p

    # Final summary frame stacks all 3 regimes (1 warp, 16 warps on B300, 76 warps) cleanly on one canvas!
    p_sum = Panel()
    p_sum.text(16, 10, "Scheduler latency hiding (c = 8 instr, L = 600 cyc → period 608)", 15.5, bold=True)
    for i, ln in enumerate(wrap("B300 holds at most 64 / 4 = 16 warps/scheduler (21.1% at c=8); raising per-thread ILP (larger c) closes the gap.", 608, size=12.5)[:2]):
        p_sum.text(16, 324 + i * 17, ln, 12.5, fill=MUTED)
    rows = [
        (1, "1 warp / scheduler", "8 / 608 = 1.3% busy (600 cyc stalled)", ROSE),
        (16, "16 warps / sched (B300 max 64/4)", "128 / 608 = 21.1% busy (needs ILP > 1)", AMBER),
        (76, "76 warps (W_sched = 1 + 600/8)", "608 / 608 = 100% busy (or 16 warps @ c=40)", GREEN),
    ]
    for idx, (nw, lbl, stat, col) in enumerate(rows):
        ry = 54 + idx * 88
        p_sum.text(X0, ry, lbl, 12.2, fill=TEXT, bold=True)
        p_sum.text(X1, ry, stat, 11.8, fill=col, bold=True, anchor="ra")
        bar_y = ry + 22
        p_sum.box(X0, bar_y, X1 - X0, 34, fill=tint(AMBER, 0.20), outline=GRID)
        for w in range(nw):
            p_sum.rect(X0 + w * c * sx, bar_y, max(c * sx, 1.5), 34, fill=BLUE if w % 2 == 0 else tint(BLUE, 0.60))
        if nw * c < period:
            p_sum.text(
                X0 + nw * c * sx + (period - nw * c) * sx / 2,
                bar_y + 17,
                f"stall gap ({period - nw * c} cyc)",
                13,
                fill=MUTED,
                anchor="mm",
            )

    frames = [
        (draw_single(1, "1 warp: c = 8 instructions, then L = 600 HBM stall cycles", "One period is 608 cycles; a lone warp leaves the scheduler idle 98.7% of the time."), int(HOLD * 1.2)),
        (draw_single(4, "4 warps swap in round-robin", "While warp 0 waits on HBM, warps 1..3 issue their 8 instructions (32 / 608 slots)."), HOLD),
        (draw_single(16, "16 warps/sched (B300 limit: 64 warps / 4 schedulers)", "16 * 8 = 128 / 608 slots (21.1%): warps alone cannot hide a 600-cycle stall at c = 8."), int(HOLD * 1.8)),
        (draw_single(76, "76 warps (1 + 600 / 8 = 76) fill every cycle", "On B300 (16 warps/scheduler), raising ILP to c >= 40 (640 / 640) achieves 100% cover."), int(HOLD * 1.8)),
        (p_sum, HOLD_LAST),
    ]
    return frames, [4]

GIFS = {
    "ch01-latency-hiding": ch01_latency_hiding,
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


if __name__ == "__main__":
    main()
