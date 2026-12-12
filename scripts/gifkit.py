"""gifkit.py -- shared drawing helpers for the GIF generators of chapters 11-14.

Pillow + DejaVu fonts only; no randomness, so a re-run gives identical frames.
Look: white paper, black ink, the palette of make_gemm_access_gif.py (blue, amber, green, rose; at most 3 per GIF).
A figure is a list of frames; every frame is a 640x364 logical panel drawn at 3x and shown at 960x546.
"""
import math
import os
import time
from PIL import Image, ImageDraw, ImageFont

S = 3
LW, LH = 640, 364
MINPT = 13                 # logical px; 13 px = 8.4 pt in the full-width (5.75 in) static figure
BLUE, AMBER, GREEN, ROSE = (30, 64, 175), (180, 83, 9), (21, 128, 61), (190, 18, 60)
TEXT, MUTED, GRID, CELL, WHITE = (26, 26, 26), (75, 85, 99), (226, 232, 240), (243, 244, 246), (255, 255, 255)
FONT_DIR = os.environ.get("DEJAVU_FONT_DIR", "/usr/share/fonts/truetype/dejavu")
FONT = os.path.join(FONT_DIR, "DejaVuSans.ttf")
BOLD = os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf")
MONO = os.path.join(FONT_DIR, "DejaVuSansMono.ttf")
_fonts = {}


def font(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(MONO if mono else (BOLD if bold else FONT), int(round(size * S)))
    return _fonts[k]


def tint(c, a):
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


class Panel:
    def __init__(self, title=None, caption=None):
        self.im = Image.new("RGB", (LW * S, LH * S), WHITE)
        self.d = ImageDraw.Draw(self.im)
        if title:
            self.text(14, 8, title, 17, bold=True)
        lines = caption if isinstance(caption, list) else ([caption] if caption else [])
        for i, ln in enumerate(lines):
            self.text(14, 326 + i * 18, ln, 13, fill=MUTED)

    def rect(self, x, y, w, h, fill=None, outline=None, width=1.0):
        self.d.rectangle([x * S, y * S, (x + w) * S - 1, (y + h) * S - 1], fill=fill, outline=outline,
                         width=max(1, int(round(width * S))) if outline else 0)

    def rrect(self, x, y, w, h, fill=None, outline=None, width=1.2, r=5):
        self.d.rounded_rectangle([x * S, y * S, (x + w) * S - 1, (y + h) * S - 1], radius=r * S, fill=fill,
                                 outline=outline, width=max(1, int(round(width * S))) if outline else 0)

    def text(self, x, y, s, size=13, fill=TEXT, bold=False, mono=False, anchor="la"):
        self.d.text((x * S, y * S), s, font=font(max(size, MINPT), bold, mono), fill=fill, anchor=anchor)

    def line(self, x1, y1, x2, y2, fill=MUTED, width=1.2):
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=max(1, int(width * S)))

    def arrow(self, x1, y1, x2, y2, fill=MUTED, width=1.6):
        self.line(x1, y1, x2, y2, fill, width)
        a = math.atan2(y2 - y1, x2 - x1)
        h = 7
        pts = [(x2, y2), (x2 - h * math.cos(a - 0.45), y2 - h * math.sin(a - 0.45)),
               (x2 - h * math.cos(a + 0.45), y2 - h * math.sin(a + 0.45))]
        self.d.polygon([(px * S, py * S) for px, py in pts], fill=fill)

    def box(self, x, y, w, h, label=None, fill=CELL, outline=MUTED, color=TEXT, size=13, bold=False, mono=False,
            width=1.2):
        self.rect(x, y, w, h, fill=fill, outline=outline, width=width)
        if label is not None:
            self.text(x + w / 2, y + h / 2, label, size, fill=color, bold=bold, mono=mono, anchor="mm")


def save_all(out_dir, name, frames, keys, hold_last=2600, hold=1100, static_caption_frames=None):
    """frames: list of (Panel, ms or None); keys: indices of the frames for the static float.
    web/<name>.gif and figures/<name>.png/.pdf (key frames stacked, 5.75 in wide)."""
    ims = [p.im.resize((960, 546), Image.LANCZOS) for p, _ in frames]
    dur = [(ms if ms else hold) for _, ms in frames]
    dur[-1] = max(dur[-1], hold_last)
    sheet = Image.new("RGB", (960, 546 * len(ims)))
    for i, f in enumerate(ims):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=48, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in ims]
    gif = os.path.join(out_dir, "web", name + ".gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True, disposal=1)
    kims = [frames[k][0].im.resize((1280, 728), Image.LANCZOS) for k in keys]
    strip = Image.new("RGB", (1280, len(kims) * 728 + 6 * (len(kims) - 1)), (203, 213, 225))
    for i, kf in enumerate(kims):
        strip.paste(kf, (0, i * (728 + 6)))
    fig = os.path.join(out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    strip.save(os.path.join(fig, name + ".png"), optimize=True)
    strip.save(os.path.join(fig, name + ".pdf"), "PDF", resolution=1280 / 5.75,
               creationDate=time.gmtime(0), modDate=time.gmtime(0))
    print("%s: %d frames, %d bytes" % (gif, len(frames), os.path.getsize(gif)))


def out_dir_arg(doc):
    import argparse
    import sys
    if os.environ.get("PYTHONHASHSEED") != "0":
        # Pillow numbers the PDF objects in set order, which depends on the hash seed: pin it so the PDF bytes repeat
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return ap.parse_args().out_dir
