"""anim_common.py -- shared drawing + output helpers for the animated-figure generators (make_ch07_gifs.py ...).

Deterministic: Pillow + DejaVu fonts only, no randomness.  Same look as scripts/make_gemm_access_gif.py
(white paper, black ink, A blue / B amber / C green / lanes rose).

emit(out_dir, name, panels, key_idx, sheet_dir=None) writes
  web/<name>.gif                animated, loops forever, ~1.1 s per frame, last frame held 2.8 s
  figures/<name>.png / .pdf     (static=True) two stacked key frames (panels[key_idx[0]], panels[key_idx[1]]), 5.75 in wide
  sheet_dir/<name>.png          contact sheet: first / middle / last frame (reviewer aid)
"""
import math
import os
import time
from PIL import Image, ImageDraw, ImageFont

S = 3                      # supersampling of the logical panel
LW, LH = 640, 364
MINPT = 15                 # smallest text, logical px = 6 pt in the PDF at 4.1 in per panel (two panels stacked)
BLUE, AMBER, GREEN, ROSE = (30, 64, 175), (180, 83, 9), (21, 128, 61), (190, 18, 60)
TEXT, MUTED, GRID, CELL, WHITE = (26, 26, 26), (75, 85, 99), (226, 232, 240), (243, 244, 246), (255, 255, 255)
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
    """colour c at strength a over white"""
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


class Panel:
    def __init__(self, title=None, caption=None):
        self.im = Image.new("RGB", (LW * S, LH * S), WHITE)
        self.d = ImageDraw.Draw(self.im)
        if title:
            self.text(14, 8, title, 19, bold=True)
        for i, ln in enumerate([] if caption is None else (caption if isinstance(caption, list) else [caption])):
            self.text(14, 326 + i * 19, ln, 15, fill=MUTED)

    def rect(self, x, y, w, h, fill=None, outline=None, width=1.0):
        if w * S < 1 or h * S < 1:
            return
        self.d.rectangle([x * S, y * S, (x + w) * S - 1, (y + h) * S - 1], fill=fill, outline=outline,
                         width=max(1, int(round(width * S))) if outline else 0)

    def line(self, x1, y1, x2, y2, fill=MUTED, width=1.0):
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=max(1, int(round(width * S))))

    def text(self, x, y, s, size=15, fill=TEXT, bold=False, mono=False, anchor="la"):
        self.d.text((x * S, y * S), s, font=font(max(size, MINPT), bold, mono), fill=fill, anchor=anchor)

    def arrow(self, x1, y1, x2, y2, fill=MUTED, width=1.6):
        self.line(x1, y1, x2, y2, fill, width)
        a = math.atan2(y2 - y1, x2 - x1)
        h = 6
        pts = [(x2, y2), (x2 - h * math.cos(a - 0.45), y2 - h * math.sin(a - 0.45)),
               (x2 - h * math.cos(a + 0.45), y2 - h * math.sin(a + 0.45))]
        self.d.polygon([(px * S, py * S) for px, py in pts], fill=fill)

    def box(self, x, y, w, h, label=None, fill=None, outline=MUTED, color=TEXT, bold=False, mono=False, width=1.2):
        self.rect(x, y, w, h, fill=fill, outline=outline, width=width)
        if label is not None:
            self.text(x + w / 2, y + h / 2, label, 15, fill=color, bold=bold, mono=mono, anchor="mm")


def emit(out_dir, name, panels, key_idx, sheet_dir=None, hold=1100, last=2800, static=True):
    frames = [p.im.resize((960, 546), Image.LANCZOS) for p in panels]
    durations = [hold] * len(frames)
    durations[-1] = last
    sheet = Image.new("RGB", (960, 546 * len(frames)))
    for i, f in enumerate(frames):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=48, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    gif = os.path.join(out_dir, "web", name + ".gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    fig = os.path.join(out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    keys = [panels[k].im.resize((1280, 728), Image.LANCZOS) for k in key_idx] if static else []
    strip = Image.new("RGB", (1280, 2 * 728 + 6), (203, 213, 225))
    for i, kf in enumerate(keys):
        strip.paste(kf, (0, i * (728 + 6)))
    if static:
        strip.save(os.path.join(fig, name + ".png"), optimize=True)
        strip.save(os.path.join(fig, name + ".pdf"), "PDF", resolution=1280 / 5.75,
                   creationDate=time.gmtime(0), modDate=time.gmtime(0))
    if sheet_dir:
        os.makedirs(sheet_dir, exist_ok=True)
        pick = [0, len(panels) // 2, len(panels) - 1]
        cs = Image.new("RGB", (3 * 640 + 8, 364), (203, 213, 225))
        for i, k in enumerate(pick):
            cs.paste(panels[k].im.resize((640, 364), Image.LANCZOS), (i * 648, 0))
        cs.save(os.path.join(sheet_dir, name + ".png"))
    print("%s: %d frames, %d bytes" % (gif, len(frames), os.path.getsize(gif)))


def cli():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--sheet-dir", default=None, help="write first/middle/last contact sheets here")
    return ap.parse_args()
