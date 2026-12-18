#!/usr/bin/env python3
"""make_ch05_hierarchy_fig.py -- static figure ch05-hierarchy (six (4,8) layouts of Cecka, Figure 3).

Reads scripts/ch02_hierarchy_oracle.json (written by scripts/ch02_hierarchy_oracle.py), the same table the widget is tested against.
Writes deterministically (reportlab with invariant=1 for the vector PDF, Pillow for the 300 dpi PNG; DejaVu Sans in both):
  figures/ch05-hierarchy.pdf   5.75 in wide, text >= 6.4 pt at that width
  figures/ch05-hierarchy.png   the EPUB image
Each panel: the 4x8 grid (rows m = 0..3, columns n = 0..7) with the OFFSET written in every cell, and the memory strip below it
(cosize is the number of strip slots; dashed = hole, rose = offset shared by several cells).  Usage: python3 scripts/make_ch05_hierarchy_fig.py
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
# native palette (html/book.css, light theme)
BLUE, ROSE, AMBER, INK, MUTED, BORDER = "#1e40af", "#be123c", "#b45309", "#0a0a0a", "#4b5563", "#cbd5e1"
BLUE_T, ROSE_T = "#e4e8f5", "#f8e4e9"      # 12 % tints on white
W = 414.0                                   # 5.75 in in pt
COLW, GAP, PAD = 203.0, 8.0, 0.0
CELL_W, CELL_H = 21.0, 12.0
FS, FS_T = 6.6, 7.6                         # cell text, panel title (pt)
STRIP_ROW = 11.0             # strip slot height; width = (COLW - 2) / 20
SLOTS_PER_ROW = 20


class Doc:
    """tiny drawing list rendered by both back-ends; origin top-left, units pt"""
    def __init__(self, w, h):
        self.w, self.h, self.ops = w, h, []

    def rect(self, x, y, w, h, fill=None, stroke=None, lw=0.5, dash=None):
        self.ops.append(("rect", x, y, w, h, fill, stroke, lw, dash))

    def text(self, x, y, s, size, color=INK, bold=False, anchor="l"):   # y = baseline
        self.ops.append(("text", x, y, s, size, color, bold, anchor))


def hexrgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def to_pdf(doc, path):
    pdfmetrics.registerFont(TTFont("DV", FONT))
    pdfmetrics.registerFont(TTFont("DVB", BOLD))
    c = canvas.Canvas(path, pagesize=(doc.w, doc.h), invariant=1, pageCompression=1)
    c.setTitle("Six (4,8) layouts of Cecka, Figure 3")
    for op in doc.ops:
        if op[0] == "rect":
            _, x, y, w, h, fill, stroke, lw, dash = op
            if fill:
                c.setFillColor(fill)
            if stroke:
                c.setStrokeColor(stroke)
                c.setLineWidth(lw)
                c.setDash(dash if dash else [])
            c.rect(x, doc.h - y - h, w, h, stroke=1 if stroke else 0, fill=1 if fill else 0)
        else:
            _, x, y, s, size, color, bold, anchor = op
            c.setFillColor(color)
            c.setFont("DVB" if bold else "DV", size)
            yy = doc.h - y
            {"l": c.drawString, "m": c.drawCentredString, "r": c.drawRightString}[anchor](x, yy, s)
    c.showPage()
    c.save()


def to_png(doc, path, dpi=300):
    S = dpi / 72.0
    im = Image.new("RGB", (int(round(doc.w * S)), int(round(doc.h * S))), "white")
    d = ImageDraw.Draw(im)
    fonts = {}
    for op in doc.ops:
        if op[0] == "rect":
            _, x, y, w, h, fill, stroke, lw, dash = op
            box = [x * S, y * S, (x + w) * S, (y + h) * S]
            if fill:
                d.rectangle(box, fill=fill)
            if stroke:
                if dash:
                    seg = dash[0] * S
                    for k in range(int(box[0]), int(box[2]), int(2 * seg)):
                        d.line([k, box[1], min(k + seg, box[2]), box[1]], fill=stroke, width=max(1, int(lw * S)))
                        d.line([k, box[3], min(k + seg, box[2]), box[3]], fill=stroke, width=max(1, int(lw * S)))
                    for k in range(int(box[1]), int(box[3]), int(2 * seg)):
                        d.line([box[0], k, box[0], min(k + seg, box[3])], fill=stroke, width=max(1, int(lw * S)))
                        d.line([box[2], k, box[2], min(k + seg, box[3])], fill=stroke, width=max(1, int(lw * S)))
                else:
                    d.rectangle(box, outline=stroke, width=max(1, int(round(lw * S))))
        else:
            _, x, y, s, size, color, bold, anchor = op
            k = (size, bold)
            if k not in fonts:
                fonts[k] = ImageFont.truetype(BOLD if bold else FONT, int(round(size * S)))
            d.text((x * S, y * S), s, font=fonts[k], fill=color, anchor={"l": "ls", "m": "ms", "r": "rs"}[anchor])
    im.save(path, dpi=(dpi, dpi))


def panel(doc, x0, y0, k, L):
    shared = {}
    for r in L["rows"]:
        shared[r["offset"]] = shared.get(r["offset"], 0) + 1
    doc.text(x0, y0 + 7, "%d  %s" % (k + 1, L["name"]), FS_T, INK, bold=True)
    doc.text(x0 + COLW - 2, y0 + 7, "%s" % L["text"], FS, MUTED, anchor="r")
    gx, gy = x0 + 9, y0 + 18                # grid origin (room for the row heads and the column heads)
    for n in range(8):
        doc.text(gx + n * CELL_W + CELL_W / 2, gy - 2.2, str(n), FS - 0.2, MUTED, anchor="m")
    for m in range(4):
        doc.text(gx - 2.5, gy + m * CELL_H + CELL_H / 2 + 2.2, str(m), FS - 0.2, MUTED, anchor="r")
    for r in L["rows"]:
        sh = shared[r["offset"]] > 1
        cx, cy = gx + r["n"] * CELL_W, gy + r["m"] * CELL_H
        doc.rect(cx + 0.4, cy + 0.4, CELL_W - 0.8, CELL_H - 0.8, ROSE_T if sh else BLUE_T, ROSE if sh else BLUE, 0.4)
        doc.text(cx + CELL_W / 2, cy + CELL_H / 2 + 2.3, str(r["offset"]), FS, INK, anchor="m")
    sy = gy + 4 * CELL_H + 6
    sw = (COLW - 2) / SLOTS_PER_ROW
    for o in range(L["cosize"]):
        cx, cy = x0 + 1 + (o % SLOTS_PER_ROW) * sw, sy + (o // SLOTS_PER_ROW) * STRIP_ROW
        if o in shared:
            sh = shared[o] > 1
            doc.rect(cx + 0.3, cy + 0.3, sw - 0.6, STRIP_ROW - 0.6, ROSE_T if sh else BLUE_T, ROSE if sh else BLUE, 0.4)
        else:
            doc.rect(cx + 0.3, cy + 0.3, sw - 0.6, STRIP_ROW - 0.6, None, BORDER, 0.5, dash=[1.2, 1.2])
        doc.text(cx + sw / 2, cy + STRIP_ROW / 2 + 2.2, str(o), FS - 0.2, INK if o in shared else MUTED, anchor="m")


def build():
    data = json.load(open(os.path.join(ROOT, "scripts", "ch02_hierarchy_oracle.json")))
    Ls = data["layouts"]
    panel_h = 18 + 4 * CELL_H + 6 + 2 * STRIP_ROW + 2
    H = 3 * panel_h + 2 * 5 + 2
    doc = Doc(W, H)
    for k, L in enumerate(Ls):
        col, row = k % 2, k // 2
        panel(doc, col * (COLW + GAP), 1 + row * (panel_h + 5), k, L)
    return doc


def main():
    doc = build()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    to_pdf(doc, os.path.join(ROOT, "figures", "ch05-hierarchy.pdf"))
    to_png(doc, os.path.join(ROOT, "figures", "ch05-hierarchy.png"))
    print("wrote figures/ch05-hierarchy.pdf and .png (%.0f x %.0f pt)" % (doc.w, doc.h))


if __name__ == "__main__":
    main()
