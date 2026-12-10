#!/usr/bin/env python3
"""make_gemm_access_gif.py -- the ch04 GEMM memory-access figure (id ch04-gemm-access).

  python3 scripts/make_gemm_access_gif.py [--out-dir DIR] [--frames-dir DIR]

Writes (deterministic; only Pillow + DejaVu fonts are needed, no randomness):
  web/ch04-gemm-access.gif          animated, loops, pause at the end of every step (HTML edition)
  figures/ch04-gemm-access{,-b}.png/.pdf the 4 key frames as a two floats of 2 stacked key frames: ch04-gemm-access (steps 1, 2) and -b (steps 3, 5)
  --frames-dir: the 4 key frames as separate PNGs
It shows how the CuTe Python ladder kernels read mA and mB and accumulate mC:
  step 1 sgemm_naive         tx = row, ty = col : mA[row, k] strided, mB[k, col] broadcast
  step 2 sgemm_coalesced     ty = row, tx = col : mA[row, k] broadcast, mB[k, col], mC[row, col] consecutive
  step 3 sgemm_smem          BS = 32 slices bk load into sA, sB; arch.sync_threads(); read sA[ty, k], sB[k, tx]
  step 5 sgemm_2d_blocktile  thread (thread_row, thread_col): regM[i] from sA, regN[j] from sB, acc[i, j] += regM[i] * regN[j]
Colours: white-paper semantic palette (mA blue, mB amber, mC green, warp lanes rose).
"""
import argparse
import os
import sys
import time
from PIL import Image, ImageDraw, ImageFont

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, "-B"] + sys.argv)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 3                      # supersampling of the logical 640x364 panel
LW, LH = 640, 364
MINPT = 14                 # smallest text, logical px
BLUE, AMBER, GREEN, ROSE = (30, 64, 175), (180, 83, 9), (21, 128, 61), (190, 18, 60)
TEXT, MUTED, GRID, CELL, WHITE = (17, 24, 39), (100, 116, 139), (203, 213, 225), (248, 250, 252), (255, 255, 255)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_fonts = {}


def font(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(MONO if mono else (BOLD if bold else FONT), int(round(size * S)))
    return _fonts[k]


def tint(c, a):
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


class Panel:
    def __init__(self):
        self.im = Image.new("RGB", (LW * S, LH * S), WHITE)
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, fill=None, outline=None, width=1.0):
        self.d.rectangle([x * S, y * S, (x + w) * S - 1, (y + h) * S - 1], fill=fill, outline=outline,
                         width=max(1, int(round(width * S))) if outline else 0)

    def text(self, x, y, s, size=15, fill=TEXT, bold=False, mono=False, anchor="la"):
        self.d.text((x * S, y * S), s, font=font(max(size, MINPT), bold, mono), fill=fill, anchor=anchor)

    def arrow(self, x1, y1, x2, y2, fill, width=1.6):
        import math
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=int(width * S))
        a = math.atan2(y2 - y1, x2 - x1)
        h = 6
        pts = [(x2, y2), (x2 - h * math.cos(a - 0.45), y2 - h * math.sin(a - 0.45)),
               (x2 - h * math.cos(a + 0.45), y2 - h * math.sin(a + 0.45))]
        self.d.polygon([(px * S, py * S) for px, py in pts], fill=fill)


# matrices: A, B, C are drawn as 144x144 squares at these places
MY = 56
AX, BX, CX = 40, 240, 440
MS = 144


def grid(p, x, y, nc, nr, cw, ch, color=None):
    """empty matrix: grey cells with hairlines"""
    p.rect(x, y, nc * cw, nr * ch, fill=CELL)
    for i in range(nc + 1):
        p.d.line([(x + i * cw) * S, y * S, (x + i * cw) * S, (y + nr * ch) * S], fill=GRID, width=S // 2 or 1)
    for j in range(nr + 1):
        p.d.line([x * S, (y + j * ch) * S, (x + nc * cw) * S, (y + j * ch) * S], fill=GRID, width=S // 2 or 1)
    p.rect(x, y, nc * cw, nr * ch, outline=color or MUTED, width=1.2)


def cell(p, x, y, cw, ch, col, row, fill, outline=None):
    p.rect(x + col * cw, y + row * ch, cw, ch, fill=fill, outline=outline, width=1.0)


def frame_base(title, caption, names=("mA", "mB", "mC")):
    p = Panel()
    p.text(14, 8, title, 19, bold=True)
    for name, x, c in zip(names, (AX, BX, CX), (BLUE, AMBER, GREEN)):
        p.text(x + MS / 2, MY - 6, name, 17, fill=c, bold=True, anchor="mb")
    p.text((AX + MS + BX) / 2, MY + MS / 2, "×", 20, fill=MUTED, anchor="mm")
    p.text((BX + MS + CX) / 2, MY + MS / 2, "=", 20, fill=MUTED, anchor="mm")
    lines = caption if isinstance(caption, list) else [caption]
    for i, ln in enumerate(lines):
        p.text(14, 326 + i * 18, ln, 14, fill=MUTED)
    return p


def lane_marks(p, x, y, cw, ch, vertical, n=32):
    """rose ticks beside the 32 lanes of the warp"""
    for l in range(n):
        if vertical:
            p.rect(x - 4, y + l * ch + 1, 2.5, ch - 2, fill=ROSE)
        else:
            p.rect(x + l * cw + 1, y - 4, cw - 2, 2.5, fill=ROSE)


CW = MS / 32.0   # 4.5


def lane_bar(p):
    """the 32 lanes of one warp: tx, ty, _ = arch.thread_idx(), lanes 0..31 have consecutive tx = 0..31"""
    x0, y0, w = 40, 276, 14
    for l in range(32):
        p.rect(x0 + l * w, y0, w - 1, 16, fill=tint(ROSE, 0.55))
    p.text(x0, y0 - 5, "one warp: lane 0 … 31 = 32 consecutive tx values (fixed ty)", 14, fill=ROSE, anchor="lb")


def step1(k):
    p = frame_base("Step 1 · Naive: tx = row", ["tx = row, ty = col: 32 lanes read mA[row, k] K·4 B apart,",
                                                "touching 32 sectors of mA (uncoalesced); mB[k, col] broadcasts."])
    for x, c in ((AX, BLUE), (BX, AMBER), (CX, GREEN)):
        grid(p, x, MY, 32, 32, CW, CW, c)
    for l in range(32):
        cell(p, AX, MY, CW, CW, k, l, tint(BLUE, 0.85), ROSE)      # mA[row, k]: one cell in each of 32 rows
        cell(p, CX, MY, CW, CW, 7, l, tint(GREEN, 0.6))            # mC[row, col]
    cell(p, BX, MY, CW, CW, 7, k, tint(AMBER, 0.95), ROSE)          # mB[k, col]: one cell, every lane
    lane_marks(p, AX, MY, CW, CW, True)
    p.text(AX + MS / 2, MY + MS + 6, "32 rows, 32 sectors", 14, fill=BLUE, anchor="ma")
    p.text(BX + MS / 2, MY + MS + 6, "mB[k, col]: broadcast", 14, fill=AMBER, anchor="ma")
    p.text(CX + MS / 2, MY + MS + 6, "mC[row, col]: strided", 14, fill=GREEN, anchor="ma")
    p.text(626, 10, "k = %d" % k, 16, fill=TEXT, bold=True, anchor="ra")
    lane_bar(p)
    return p


def step2(k):
    p = frame_base("Step 2 · Coalesced: tx = col", ["ty = row, tx = col: mB[k, col] and mC[row, col] are 32 consecutive",
                                                    "floats (coalesced); mA[row, k] broadcasts one value to all lanes."])
    for x, c in ((AX, BLUE), (BX, AMBER), (CX, GREEN)):
        grid(p, x, MY, 32, 32, CW, CW, c)
    cell(p, AX, MY, CW, CW, k, 7, tint(BLUE, 0.95), ROSE)           # mA[row, k]
    for l in range(32):
        cell(p, BX, MY, CW, CW, l, k, tint(AMBER, 0.85), ROSE)      # mB[k, col]
        cell(p, CX, MY, CW, CW, l, 7, tint(GREEN, 0.6))             # mC[row, col]
    lane_marks(p, BX, MY, CW, CW, False)
    p.text(AX + MS / 2, MY + MS + 6, "mA[row, k]: broadcast", 14, fill=BLUE, anchor="ma")
    p.text(BX + MS / 2, MY + MS + 6, "32 consecutive floats", 14, fill=AMBER, anchor="ma")
    p.text(CX + MS / 2, MY + MS + 6, "32 consecutive floats", 14, fill=GREEN, anchor="ma")
    p.text(626, 10, "k = %d" % k, 16, fill=TEXT, bold=True, anchor="ra")
    lane_bar(p)
    return p


def step3(bk, phase):
    p = frame_base("Step 3 · SMEM tiling: K slices", ["Each K slice bk (BS = 32) loads once from mA, mB into sA and sB;",
                                                      "threads call arch.sync_threads(), then read sA[ty, k] and sB[k, tx]."])
    for x, c in ((AX, BLUE), (BX, AMBER), (CX, GREEN)):
        grid(p, x, MY, 32, 32, CW, CW, c)
    sw = 8 * CW   # one slice = 8 cells in this drawing (K = 4 slices)
    for s in range(1, 4):
        p.d.line([(AX + s * sw) * S, MY * S, (AX + s * sw) * S, (MY + MS) * S], fill=MUTED, width=S)
        p.d.line([BX * S, (MY + s * sw) * S, (BX + MS) * S, (MY + s * sw) * S], fill=MUTED, width=S)
    p.rect(AX + bk * sw, MY, sw, MS, fill=tint(BLUE, 0.75), outline=BLUE, width=1.5)
    p.rect(BX, MY + bk * sw, MS, sw, fill=tint(AMBER, 0.75), outline=AMBER, width=1.5)
    p.rect(CX, MY, MS, MS, fill=tint(GREEN, 0.25 + 0.15 * bk))
    p.text(AX + MS / 2, MY + MS + 4, "bk = %d (slice %d of 4)" % (32 * bk, bk + 1), 14, fill=BLUE, anchor="ma")
    p.text(BX + MS / 2, MY + MS + 4, "bk = %d (slice %d of 4)" % (32 * bk, bk + 1), 14, fill=AMBER, anchor="ma")
    p.text(CX + MS / 2, MY + MS + 4, "acc after bk = %d" % (32 * bk), 14, fill=GREEN, anchor="ma")
    # SMEM tiles
    ty, tx = 9, 21
    sy, ss = 232, 72
    for x, nm, c in ((AX + 36, "sA", BLUE), (BX + 36, "sB", AMBER)):
        grid(p, x, sy, 32, 32, ss / 32.0, ss / 32.0, c)
        p.text(x - 8, sy + ss / 2, nm, 15, fill=c, bold=True, anchor="rm")
    rx = 408
    if phase == 0:
        p.rect(AX + 36, sy, ss, ss, fill=tint(BLUE, 0.4), outline=BLUE, width=1.5)
        p.rect(BX + 36, sy, ss, ss, fill=tint(AMBER, 0.4), outline=AMBER, width=1.5)
        p.arrow(AX + MS / 2, MY + MS + 22, AX + 36 + ss / 2, sy - 2, BLUE)
        p.arrow(BX + MS / 2, MY + MS + 22, BX + 36 + ss / 2, sy - 2, AMBER)
        p.text(rx, sy + 4, "1. sA[ty, tx] = mA[row, …]", 14, fill=TEXT)
        p.text(rx, sy + 24, "   sB[ty, tx] = mB[…, col]", 14, fill=TEXT)
        p.text(rx, sy + 46, "2. arch.sync_threads()", 14, fill=MUTED)
    else:
        c2 = ss / 32.0
        for k in range(32):
            p.rect(AX + 36 + k * c2, sy + ty * c2, c2, c2, fill=tint(ROSE, 0.7))
            p.rect(BX + 36 + tx * c2, sy + k * c2, c2, c2, fill=tint(ROSE, 0.7))
        p.rect(CX + tx * CW, MY + ty * CW, CW, CW, fill=GREEN, outline=ROSE, width=1.2)
        p.text(rx, sy + 4, "3. read from SMEM:", 14, fill=TEXT)
        p.text(rx, sy + 24, "acc += sA[ty, k] * sB[k, tx]", 14, fill=TEXT)
        p.text(rx, sy + 46, "for k in range(32)", 14, fill=MUTED)
    return p


def step5(dot):
    p = frame_base("Step 5 · 2D register tiling: outer product", ["Per dot step, a thread loads regM[i] from sA and regN[j] from sB",
                                                                  "and updates its 8×8 rmem tile: acc[i, j] += regM[i] * regN[j]."],
                   names=("sA", "sB", "mC"))
    # A: 16 row groups x 8 k, B: 8 k x 16 col groups, C: 16 x 16 groups
    grid(p, AX, MY, 8, 16, MS / 8.0, MS / 16.0, BLUE)
    grid(p, BX, MY, 16, 8, MS / 16.0, MS / 8.0, AMBER)
    grid(p, CX, MY, 16, 16, MS / 16.0, MS / 16.0, GREEN)
    tr, tc = 5, 9
    gw = MS / 16.0
    cell(p, AX, MY, MS / 8.0, gw, dot, tr, tint(BLUE, 0.9), ROSE)
    p.rect(AX, MY + tr * gw, MS, gw, outline=BLUE, width=1.0)
    cell(p, BX, MY, gw, MS / 8.0, tc, dot, tint(AMBER, 0.95), ROSE)
    p.rect(BX + tc * gw, MY, gw, MS, outline=AMBER, width=1.0)
    p.rect(CX + tc * gw, MY + tr * gw, gw, gw, fill=GREEN, outline=ROSE, width=1.3)
    p.text(AX + MS / 2, MY + MS + 4, "sA: BM × BK slice", 14, fill=BLUE, anchor="ma")
    p.text(BX + MS / 2, MY + MS + 4, "sB: BK × BN slice", 14, fill=AMBER, anchor="ma")
    p.text(CX + MS / 2, MY + MS + 4, "one thread owns 8×8 of mC", 14, fill=GREEN, anchor="ma")
    # registers
    ry = 232
    for i in range(8):
        p.rect(AX + 28 + i * 14, ry, 14, 14, fill=tint(BLUE, 0.9), outline=BLUE, width=1.0)
        p.rect(BX + 28 + i * 14, ry, 14, 14, fill=tint(AMBER, 0.95), outline=AMBER, width=1.0)
    p.text(AX + 24, ry + 7, "regM", 14, fill=BLUE, bold=True, anchor="rm")
    p.text(BX + 24, ry + 7, "regN", 14, fill=AMBER, bold=True, anchor="rm")
    p.text(AX + 28, ry + 20, "regM[i] ← sA[…, dot]", 14, fill=MUTED)
    p.text(BX + 28, ry + 20, "regN[j] ← sB[dot, …]", 14, fill=MUTED)
    p.arrow(AX + 84, MY + MS + 22, AX + 84, ry - 3, BLUE)
    p.arrow(BX + 84, MY + MS + 22, BX + 84, ry - 3, AMBER)
    a = 0.25 + 0.75 * (dot + 1) / 8.0
    ax0, ay0 = CX + 28, ry - 4
    for i in range(8):
        for j in range(8):
            p.rect(ax0 + j * 9, ay0 + i * 9, 9, 9, fill=tint(GREEN, a), outline=WHITE, width=0.5)
    p.rect(ax0, ay0, 72, 72, outline=GREEN, width=1.2)
    p.text(ax0 - 6, ay0 + 36, "acc", 14, fill=GREEN, bold=True, anchor="rm")
    p.text(626, 10, "dot = %d" % dot, 16, fill=TEXT, bold=True, anchor="ra")
    p.text(AX, ry + 52, "acc[i, j] += regM[i] * regN[j]", 14, fill=TEXT, mono=True)
    return p


def build():
    steps = []   # (list of panels, key frame index)
    steps.append(([step1(k) for k in range(5)], 2))
    steps.append(([step2(k) for k in range(5)], 2))
    s3 = []
    for bk in range(4):
        s3 += [step3(bk, 0), step3(bk, 1)]
    steps.append((s3, 3))
    steps.append(([step5(d) for d in range(8)], 7))
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    ap.add_argument("--frames-dir", default=None)
    a = ap.parse_args()
    steps = build()
    frames, durations = [], []
    for panels, _ in steps:
        for i, p in enumerate(panels):
            frames.append(p.im.resize((960, 546), Image.LANCZOS))
            durations.append(1800 if i == len(panels) - 1 else 520)
    # one shared adaptive palette for all frames keeps the file small and the colours stable
    pal = frames[0].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    sheet = Image.new("RGB", (960, 546 * len(frames)))
    for i, f in enumerate(frames):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    gif = os.path.join(a.out_dir, "web", "ch04-gemm-access.gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    keys = [panels[k].im.resize((1280, 728), Image.LANCZOS) for panels, k in steps]
    fig = os.path.join(a.out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    # two static floats of two stacked panels (steps 1-2, steps 3 and 5): one column = 5.75 in text width
    for name, pair in (("ch04-gemm-access", keys[:2]), ("ch04-gemm-access-b", keys[2:])):
        strip = Image.new("RGB", (1280, 2 * 728 + 6), (203, 213, 225))
        for i, kf in enumerate(pair):
            strip.paste(kf, (0, i * (728 + 6)))
        strip.save(os.path.join(fig, name + ".png"), optimize=True)
        strip.save(os.path.join(fig, name + ".pdf"), "PDF", resolution=1280 / 5.75,
                   creationDate=time.gmtime(0), modDate=time.gmtime(0))
    if a.frames_dir:
        os.makedirs(a.frames_dir, exist_ok=True)
        for i, kf in enumerate(keys):
            kf.save(os.path.join(a.frames_dir, "keyframe%d.png" % (i + 1)))
    print("%s: %d frames, %d bytes" % (gif, len(frames), os.path.getsize(gif)))


if __name__ == "__main__":
    main()
