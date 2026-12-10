#!/usr/bin/env python3
"""color_svgs.py -- write the coloured originals of the inline SVG figures to web/color/<id>.svg (legacy importer).

  python3 scripts/tools/color_svgs.py [SRC_DIR]      (default SRC = ../gpu-programming-bible-en)

figures/<id>.svg is the black-and-white version used by the PDF.  The HTML edition shows the figure
in the native edition's colours: this script takes each <svg> of the native chapters, gives the
figures the same ids as scripts/make_figures.py (chNN-figKK, source order of figures and labs),
resolves the CSS variables (--blue, --border, ...) to the palette of html/book.css and
writes a self-contained SVG file (an <img> cannot see the page's CSS variables).
The output is committed; run this only when the native figures or the palette change.
"""
import html, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "gpu-programming-bible-en"
OUT = ROOT / "web" / "color"
# the palette of html/book.css (= the native styles/book.css, light theme)
PALETTE = {"bg": "#ffffff", "surface": "#ffffff", "surface-2": "#f3f4f6", "border": "#e2e8f0",
           "border-strong": "#cbd5e1", "text": "#1a1a1a", "text-strong": "#0a0a0a", "muted": "#4b5563",
           "subtle": "#6b7280", "blue": "#1e40af", "cyan": "#0f766e", "green": "#15803d",
           "purple": "#5b21b6", "amber": "#b45309", "rose": "#be123c", "bg-elev": "#fafafa"}
XML_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"


def resolve(svg):
    svg = re.sub(r"&([A-Za-z][A-Za-z0-9]*);",
                 lambda m: m.group(0) if m.group(1) in XML_ENTITIES else html.unescape(m.group(0)), svg)
    svg = re.sub(r"var\(--font-mono\)", "'JetBrains Mono',Menlo,Consolas,monospace", svg)
    svg = re.sub(r"var\(--([a-z0-9-]+)(?:\s*,\s*([^)]*))?\)",
                 lambda m: PALETTE.get(m.group(1)) or (m.group(2) or "#888888").strip(), svg)
    return svg


def items(path):
    s = path.read_text(encoding="utf-8")
    its = []
    for m in re.finditer(r'<figure class="figure">(.*?)</figure>', s, re.S):
        svg = re.search(r"<svg\b.*?</svg>", m.group(1), re.S)
        its.append((m.start(), svg.group(0) if svg else None))
    for m in re.finditer(r'<div class="lab-box"[^>]*>', s):
        its.append((m.start(), None))
    its.sort(key=lambda t: t[0])
    return its


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for chap in sorted((SRC / "chapters").glob("ch*.html")):
        ch = chap.name[:4]
        for k, (_, svg) in enumerate(items(chap), 1):
            if not svg:
                continue
            svg = resolve(svg)
            svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
            svg = re.sub(r'style="([^"]*)"', lambda m: 'style="%sfont-family:%s;"' % (re.sub(r"max-width:[^;]*;?", "", m.group(1)), FONT), svg, 1) \
                if re.match(r"<svg[^>]*style=", svg) else svg.replace("<svg ", '<svg style="font-family:%s" ' % FONT, 1)
            (OUT / ("%s-fig%02d.svg" % (ch, k))).write_text(svg + "\n", encoding="utf-8")
            n += 1
    print("wrote %d coloured SVGs to %s" % (n, OUT))


if __name__ == "__main__":
    main()
