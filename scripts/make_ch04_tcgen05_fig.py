#!/usr/bin/env python3
"""make_ch04_tcgen05_fig.py -- B300 (sm_103a) Step 10 5-stage hardware-tier dataflow (id ch04-tcgen05-dataflow).

Writes deterministically (Pillow + DejaVu fonts, epoch PDF timestamps):
  figures/ch04-tcgen05-dataflow.png   static complete 5-stage annotated summary frame (EPUB)
  figures/ch04-tcgen05-dataflow.pdf   static complete 5-stage annotated summary frame (PDF, 5.75 in width)
  web/ch04-tcgen05-dataflow.gif       animated stage highlight pulse across Stages 1 -> 5 + summary (HTML)
"""
import argparse
import math
import os
import sys
import time
from PIL import Image, ImageDraw, ImageFont

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, "-B"] + sys.argv)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 3
LW, LH = 1120, 368
MINPT = 12

# Strict 3-accent white-paper semantic palette (REBUILD-PLAN §1.2 Rules 1 & 5)
BLUE   = (37, 99, 235)     # #2563eb: GMEM (HBM3e) & TMA transfers
AMBER  = (217, 119, 6)     # #d97706: SMEM ring, make_swizzle(3, 4, 3) & mbarrier
TEAL   = (5, 150, 105)     # #059669: Tensor Core tcgen05, TMEM & Epilogue
TEXT   = (17, 24, 39)      # #111827: dark ink
MUTED  = (100, 116, 139)   # #64748b: muted labels
BORDER = (203, 213, 225)   # #cbd5e1: hairlines
HAIR   = (223, 225, 230)   # #dfe1e6: subtle inner hairlines
CARD   = (248, 250, 252)   # #f8fafc: subtle panel fill
WHITE  = (255, 255, 255)   # #ffffff: pure white canvas

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
_fonts = {}


def font(size, bold=False, mono=False):
    sz = max(size, MINPT)
    k = (sz, bold, mono)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(MONO if mono else (BOLD if bold else FONT), int(round(sz * S)))
    return _fonts[k]


def twidth(s, size=12, bold=False, mono=False):
    return font(size, bold, mono).getlength(s) / float(S)


def tint(c, a):
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


class Canvas:
    def __init__(self):
        self.im = Image.new("RGB", (LW * S, LH * S), WHITE)
        self.d = ImageDraw.Draw(self.im)

    def rrect(self, x, y, w, h, r=6, fill=None, outline=None, width=1.2):
        self.d.rounded_rectangle(
            [x * S, y * S, (x + w) * S - 1, (y + h) * S - 1],
            radius=int(round(r * S)),
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * S))) if outline else 0,
        )

    def line(self, x1, y1, x2, y2, fill=BORDER, width=1.2):
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=max(1, int(round(width * S))))

    def arrow(self, x1, y1, x2, y2, fill=TEXT, width=1.8):
        self.line(x1, y1, x2, y2, fill=fill, width=width)
        a = math.atan2(y2 - y1, x2 - x1)
        h = 6.8
        pts = [
            (x2, y2),
            (x2 - h * math.cos(a - 0.48), y2 - h * math.sin(a - 0.48)),
            (x2 - h * math.cos(a + 0.48), y2 - h * math.sin(a + 0.48)),
        ]
        self.d.polygon([(px * S, py * S) for px, py in pts], fill=fill)

    def circle(self, cx, cy, r, fill=WHITE, outline=TEXT, width=1.4):
        self.d.ellipse(
            [(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * S))),
        )

    def text(self, x, y, s, size=12, fill=TEXT, bold=False, mono=False, anchor="la"):
        self.d.text((x * S, y * S), s, font=font(size, bold, mono), fill=fill, anchor=anchor)


STAGES = [
    {
        "num": "① Stage 1",
        "title": "GMEM (HBM3e)",
        "sub": "Global Tile Inputs",
        "color": BLUE,
        "chips": [
            (["mA 128×64 BF16"], True),
            (["mB 256×64 BF16"], True),
        ],
        "banner": "Stage 1: Producer warp issues 3D TMA tile loads (mA 128×64 BF16, mB 256×64 BF16) + mbarrier.",
    },
    {
        "num": "② Stage 2",
        "title": "SMEM",
        "sub": "4-stage, 192 KiB",
        "color": AMBER,
        "chips": [
            (["make_swizzle(3, 4, 3)"], True),
            (["128 B bank-free"], False),
        ],
        "banner": "Stage 2: 4-stage 192 KiB SMEM ring applies make_swizzle(3, 4, 3) for 128 B bank-free reads.",
    },
    {
        "num": "③ Stage 3",
        "title": "TMEM",
        "sub": "256 KiB/SM",
        "color": TEAL,
        "chips": [
            (["128×256 FP32 acc", "= 128 KiB"], False),
            (["~39 GPRs/thread"], False),
        ],
        "banner": "Stage 3: 1 thread issues tcgen05.mma into TMEM (256 KiB/SM; 128×256 FP32 acc = 128 KiB, ~39 GPRs/thread).",
    },
    {
        "num": "④ Stage 4",
        "title": "Registers + Epilogue",
        "sub": "128 Epilogue Threads",
        "color": TEAL,
        "chips": [
            (["32-lane quadrants"], False),
            (["FP32 → BF16 cast"], False),
        ],
        "banner": "Stage 4: After tcgen05.commit + fence, epilogue warps load TMEM via tcgen05.ld (Ld32x32bOp) and cast FP32 -> BF16.",
    },
    {
        "num": "⑤ Stage 5",
        "title": "GMEM Output mD",
        "sub": "Global Tile Output",
        "color": BLUE,
        "chips": [
            (["128×256 BF16"], True),
            (["GROUP_M=8 L2 swizzle"], False),
        ],
        "banner": "Stage 5: Epilogue writes 128×256 BF16 output tile mD via TMA store / 128-bit TiledCopy.",
    },
]

TRANSITIONS = [
    (["3D TMA", "+ mbarrier"], BLUE),
    (["tcgen05.mma", "(1 thread)"], TEAL),
    (["tcgen05.ld", "(Ld32x32bOp)"], TEAL),
    (["TMA store /", "128-bit TiledCopy"], BLUE),
]


def render_frame(active=None):
    """active: 0..4 highlights one stage; None shows the complete static summary."""
    c = Canvas()
    c.text(20, 12, "B300 (sm_103a) Step 10 · 5-Stage tcgen05 + TMA + TMEM Dataflow (128×256×64 BF16)",
           size=16, bold=True, fill=TEXT)
    badge = "Complete 5-Stage Pipeline" if active is None else f"Stage {active + 1} of 5 Active"
    bcol = TEAL if active is None else STAGES[active]["color"]
    c.text(LW - 20, 14, badge, size=13, bold=True, fill=bcol, anchor="ra")
    c.line(20, 38, LW - 20, 38, fill=BORDER, width=1.0)

    # 5 horizontal hardware-tier cards across y = 112 .. 278
    bx0, gap, bw, bh = 20, 30, 192, 166
    by = 112

    # Transition callout pills perched cleanly above inter-stage arrows (y = 50 .. 94)
    py0, ph = 50, 44
    for i, (tlines, tcol) in enumerate(TRANSITIONS):
        mx = bx0 + i * (bw + gap) + bw + gap / 2.0
        ay = by + bh / 2.0
        t_on = (active is None) or (active in (i, i + 1))
        pw = max(twidth(ln, 12, mono=True) for ln in tlines) + 24
        assert pw <= bw + gap - 28, f"transition pill {i} too wide: {pw}"
        px = mx - pw / 2.0

        scol = tint(tcol, 0.72) if t_on else BORDER
        c.line(mx, py0 + ph, mx, ay, fill=scol, width=1.3 if t_on else 1.0)
        c.rrect(
            px,
            py0,
            pw,
            ph,
            r=6,
            fill=tint(tcol, 0.10) if (active in (i, i + 1) and active is not None) else (CARD if t_on else WHITE),
            outline=tcol if t_on else BORDER,
            width=1.6 if (active is not None and active in (i, i + 1)) else 1.1,
        )
        c.text(mx, py0 + 13, tlines[0], size=12, mono=True, bold=True, fill=tcol if t_on else MUTED, anchor="mm")
        c.text(mx, py0 + 31, tlines[1], size=12, mono=True, bold=False, fill=TEXT if t_on else MUTED, anchor="mm")

    # Draw 5 stage cards and horizontal arrows
    for i, st in enumerate(STAGES):
        x = bx0 + i * (bw + gap)
        on = (active is None) or (active == i)
        is_pulse = (active == i)
        col = st["color"]

        if is_pulse:
            c.rrect(x - 3, by - 3, bw + 6, bh + 6, r=10, fill=tint(col, 0.14), outline=tint(col, 0.45), width=1.2)

        fill = tint(col, 0.07) if is_pulse else (CARD if on else WHITE)
        outline = col if on else BORDER
        w = 2.4 if is_pulse else (1.5 if on else 1.1)
        c.rrect(x, by, bw, bh, r=8, fill=fill, outline=outline, width=w)
        c.rrect(x, by, bw, 28, r=8, fill=tint(col, 0.18 if on else 0.05), outline=outline, width=w)

        assert twidth(st["title"], 14, bold=True) <= bw - 20, f"stage {i} title padding < 10px"
        assert twidth(st["sub"], 12, bold=False) <= bw - 20, f"stage {i} sub padding < 10px"

        c.text(x + bw / 2, by + 14, st["num"], size=12, bold=True, fill=col if on else MUTED, anchor="mm")
        c.text(x + bw / 2, by + 42, st["title"], size=14, bold=True, fill=TEXT if on else MUTED, anchor="mm")
        c.text(x + bw / 2, by + 61, st["sub"], size=12, bold=False, fill=col if on else MUTED, anchor="mm")
        c.line(x + 12, by + 75, x + bw - 12, by + 75, fill=tint(col, 0.32) if on else HAIR, width=1.0)

        # Two inner specification sub-boxes (>= 10 px inner padding on every side)
        cy = by + 84
        for clines, is_mono in st["chips"]:
            ch = 38 if len(clines) == 2 else 30
            cw = bw - 20
            for ln in clines:
                assert twidth(ln, 12, mono=is_mono) <= cw - 20, (
                    f"chip '{ln}' inner padding < 10px ({twidth(ln, 12, mono=is_mono):.1f} vs {cw})"
                )
            c.rrect(
                x + 10,
                cy,
                cw,
                ch,
                r=5,
                fill=WHITE if on else CARD,
                outline=tint(col, 0.45) if on else HAIR,
                width=1.0,
            )
            if len(clines) == 1:
                c.text(x + bw / 2, cy + ch / 2, clines[0], size=12, mono=is_mono, bold=not is_mono,
                       fill=TEXT if on else MUTED, anchor="mm")
            else:
                c.text(x + bw / 2, cy + 12, clines[0], size=12, mono=is_mono, bold=True,
                       fill=TEXT if on else MUTED, anchor="mm")
                c.text(x + bw / 2, cy + 27, clines[1], size=12, mono=is_mono, bold=True,
                       fill=col if on else MUTED, anchor="mm")
            cy += ch + 8

        if i < 4:
            ax1 = x + bw + 2
            ax2 = x + bw + gap - 2
            ay = by + bh / 2
            mx = (ax1 + ax2) / 2
            tcol = TRANSITIONS[i][1]
            acol = tcol if (active is None or active in (i, i + 1)) else BORDER
            c.arrow(ax1, ay, ax2, ay, fill=acol, width=2.0 if (active in (i, i + 1)) else 1.7)
            c.circle(mx, ay, 3.2, fill=WHITE, outline=acol, width=1.4)

    # Feedback loop arrow from Stage 3 (UMMA) back to Stage 2 (empty_mbar release)
    fy = by + bh + 18
    s2_mid = bx0 + 1 * (bw + gap) + bw / 2
    s3_mid = bx0 + 2 * (bw + gap) + bw / 2
    loop_on = (active is None) or (active in (1, 2))
    loop_col = AMBER if loop_on else BORDER
    c.line(s3_mid, by + bh, s3_mid, fy, fill=loop_col, width=1.4)
    c.line(s3_mid, fy, s2_mid, fy, fill=loop_col, width=1.4)
    c.arrow(s2_mid, fy, s2_mid, by + bh + 2, fill=loop_col, width=1.5)
    c.text(
        (s2_mid + s3_mid) / 2,
        fy + 5,
        "empty_mbar release (reclaim SMEM stage)",
        size=12,
        bold=loop_on and (active is not None),
        fill=AMBER if loop_on else MUTED,
        anchor="ma",
    )

    # Bottom concise pipeline status bar
    strip_y = 324
    c.rrect(20, strip_y, LW - 40, 30, r=5, fill=CARD, outline=BORDER, width=1.0)
    msg = (
        "B300 Step 10 pipeline: 3D TMA -> make_swizzle(3, 4, 3) SMEM -> tcgen05.mma -> TMEM (128 KiB acc) -> tcgen05.ld -> mD."
        if active is None
        else STAGES[active]["banner"]
    )
    c.text(32, strip_y + 15, msg, size=12, fill=TEXT, anchor="lm")

    return c.im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    a = ap.parse_args()

    fig_dir = os.path.join(a.out_dir, "figures")
    web_dir = os.path.join(a.out_dir, "web")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(web_dir, exist_ok=True)

    # Static summary frame for PDF & EPUB
    summary_hi = render_frame(None)
    out_w = 1440
    out_h = int(round(LH * out_w / LW))
    static_im = summary_hi.resize((out_w, out_h), Image.LANCZOS)
    png_path = os.path.join(fig_dir, "ch04-tcgen05-dataflow.png")
    pdf_path = os.path.join(fig_dir, "ch04-tcgen05-dataflow.pdf")
    static_im.save(png_path, optimize=True)
    static_im.save(
        pdf_path,
        "PDF",
        resolution=out_w / 5.75,
        creationDate=time.gmtime(0),
        modDate=time.gmtime(0),
    )

    # Animated 6-frame GIF for HTML (Stages 1..5 -> Summary)
    gw = 960
    gh = int(round(LH * gw / LW))
    raw_frames = [render_frame(i).resize((gw, gh), Image.LANCZOS) for i in range(5)] + [
        summary_hi.resize((gw, gh), Image.LANCZOS)
    ]
    durations = [1300, 1300, 1300, 1300, 1300, 2600]
    sheet = Image.new("RGB", (gw, gh * len(raw_frames)))
    for i, f in enumerate(raw_frames):
        sheet.paste(f, (0, gh * i))
    pal = sheet.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in raw_frames]
    gif_path = os.path.join(web_dir, "ch04-tcgen05-dataflow.gif")
    q[0].save(gif_path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f"wrote {png_path} ({os.path.getsize(png_path)} B), {pdf_path} ({os.path.getsize(pdf_path)} B), {gif_path} ({os.path.getsize(gif_path)} B)")


if __name__ == "__main__":
    main()
