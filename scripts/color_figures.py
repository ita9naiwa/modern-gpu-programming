#!/usr/bin/env python3
"""color_figures.py -- the PDF/EPUB static figures in the native edition's colours.

  python3 scripts/color_figures.py [ID ...]      (default: every web/color/<id>.svg)

scripts/color_svgs.py writes the coloured originals web/color/<id>.svg (CSS variables resolved to the palette of
html/book.css).  This script renders each of them with headless Chromium (python playwright; PLAYWRIGHT_BROWSERS_PATH)
to figures/<id>.pdf (vector), figures/<id>.png (300 dpi, white) and copies the SVG to figures/<id>.svg, so that the
PDF and EPUB show the figure in colour, as the HTML edition does.  Only the inline-SVG figures of chapters 1-14 have a
coloured original; GIF key frames and lab placeholders are not touched.  Output is deterministic for a given Chromium.
"""
import os, re, shutil, sys
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "web", "color")
FIG = os.path.join(ROOT, "figures")
DPI = 300


def main():
    ids = sys.argv[1:] or sorted(f[:-4] for f in os.listdir(SRC) if f.endswith(".svg"))
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"])
        for i in ids:
            svg = open(os.path.join(SRC, i + ".svg"), encoding="utf-8").read()
            vb = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg)
            w, h = float(vb.group(1)), float(vb.group(2))
            svg = svg.replace("<svg ", '<svg width="%g" height="%g" ' % (w, h), 1)
            page = b.new_page(viewport={"width": int(w) + 1, "height": int(h) + 1}, device_scale_factor=DPI / 96.0)
            page.set_content('<!doctype html><meta charset="utf-8"><style>@page{size:%gpx %gpx;margin:0}html,body{margin:0;background:#fff}'
                             'svg{display:block}</style>%s' % (w, h, svg))
            page.pdf(path=os.path.join(FIG, i + ".pdf"), width="%gpx" % w, height="%gpx" % h, print_background=True, page_ranges="1")
            page.screenshot(path=os.path.join(FIG, i + ".png"), clip={"x": 0, "y": 0, "width": w, "height": h})
            shutil.copy(os.path.join(SRC, i + ".svg"), os.path.join(FIG, i + ".svg"))
            page.close()
        b.close()
    print("coloured %d figures" % len(ids))


if __name__ == "__main__":
    main()
