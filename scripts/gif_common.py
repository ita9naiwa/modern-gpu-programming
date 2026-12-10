"""gif_common.py -- shared drawing + output helpers for the figure generators make_ch0{4,5,6}_*_gif(s).py.

Same look as make_gemm_access_gif.py: white paper, ink text, the book palette (blue, amber, green, rose),
Pillow only, DejaVu fonts, no randomness.  A panel is 640x364 logical px, drawn at 3x and resized to 960x546.
"""
import math
import os
import time
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 3
LW, LH = 640, 364
MINPT = 14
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
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


class Panel:
    def __init__(self):
        self.im = Image.new("RGB", (LW * S, LH * S), WHITE)
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, fill=None, outline=None, width=1.0):
        self.d.rectangle([x * S, y * S, (x + w) * S - 1, (y + h) * S - 1], fill=fill, outline=outline,
                         width=max(1, int(round(width * S))) if outline else 0)

    def line(self, x1, y1, x2, y2, fill=MUTED, width=1.0):
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=max(1, int(round(width * S))))

    def text(self, x, y, s, size=14, fill=TEXT, bold=False, mono=False, anchor="la"):
        self.d.text((x * S, y * S), s, font=font(max(size, MINPT), bold, mono), fill=fill, anchor=anchor)

    def arrow(self, x1, y1, x2, y2, fill, width=1.6):
        self.line(x1, y1, x2, y2, fill, width)
        a = math.atan2(y2 - y1, x2 - x1)
        h = 6
        pts = [(x2, y2), (x2 - h * math.cos(a - 0.45), y2 - h * math.sin(a - 0.45)),
               (x2 - h * math.cos(a + 0.45), y2 - h * math.sin(a + 0.45))]
        self.d.polygon([(px * S, py * S) for px, py in pts], fill=fill)


def header(p, title, caption):
    p.text(14, 8, title, 19, bold=True)
    lines = caption if isinstance(caption, list) else [caption]
    for i, ln in enumerate(lines):
        p.text(14, 326 + i * 19 - 19 * (len(lines) - 2), ln, 14, fill=MUTED)


def write_all(name, panels, keys, out_dir, hold_ms=1000, last_ms=2500, frames_dir=None):
    """panels: list of Panel (frames in order); keys: indices of the 2 key frames for the static float.
    Writes web/<name>.gif and figures/<name>.png/.pdf (two key frames stacked)."""
    frames = [p.im.resize((960, 546), Image.LANCZOS) for p in panels]
    durations = [hold_ms] * len(frames)
    durations[-1] = last_ms
    sheet = Image.new("RGB", (960, 546 * len(frames)))
    for i, f in enumerate(frames):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    gif = os.path.join(out_dir, "web", name + ".gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    kf = [panels[k].im.resize((1280, 728), Image.LANCZOS) for k in keys]
    strip = Image.new("RGB", (1280, len(kf) * 728 + 6 * (len(kf) - 1)), (203, 213, 225))
    for i, f in enumerate(kf):
        strip.paste(f, (0, i * (728 + 6)))
    fig = os.path.join(out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    strip.save(os.path.join(fig, name + ".png"), optimize=True)
    strip.save(os.path.join(fig, name + ".pdf"), "PDF", resolution=1280 / 5.75,
               creationDate=time.gmtime(0), modDate=time.gmtime(0))
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
        for i, p in enumerate(panels):
            p.im.resize((640, 364), Image.LANCZOS).save(os.path.join(frames_dir, "%s-%02d.png" % (name, i)))
    print("%s: %d frames, %d bytes" % (gif, len(frames), os.path.getsize(gif)))
