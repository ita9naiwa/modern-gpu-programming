#!/usr/bin/env python3
"""Build REPO/figures/, REPO/web/, REPO/figures/manifest.json from the SRC book (legacy one-time importer).

Usage: python3 scripts/tools/make_figures.py [--labs-only] [SRC_DIR] [REPO_DIR]
  --labs-only: write only web/chNN-figKK.html (no figures, no manifests; no cairosvg needed)

Every <figure class="figure"> (inline SVG or GIF) and every <div class="lab-box">
(interactive lab) of SRC/chapters/chNN_*.html gets an id chNN-figKK in source order.

  inline SVG -> figures/<id>.svg (monochrome), .pdf (vector), .png (300 dpi)
  GIF        -> figures/<id>.png/.pdf: one key frame (KEYFRAME table), black ink on white;
                web/<id>.gif: the SRC GIF, unchanged
  lab        -> figures/<id>.png/.pdf: captioned placeholder that points to the HTML edition
                (ch01-fig04 keeps the static stand-in made by figures/src/ch01_make_figures.py);
                web/<id>.html: the lab markup plus the chapter's inline script, unchanged
  web/book.css, web/book.js: copies of SRC styles/book.css and scripts/book.js

Writes figures/manifest.json (id -> source, static, web, caption) and web/manifest.json
(the scaffold schema read by the preamble macro: gif and lab entries only).
Deps: requirements.txt (Pillow, cairosvg; needs libcairo and DejaVu Sans).
"""
import html
import json
import re
import shutil
import sys
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageOps, ImageSequence
try:
    import cairosvg
except ImportError:       # only needed for the figures, not for --labs-only
    cairosvg = None

LABS_ONLY = "--labs-only" in sys.argv
if LABS_ONLY:
    sys.argv.remove("--labs-only")

_DEFAULT_REPO = Path(__file__).resolve().parent.parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT_REPO.parent / "gpu-programming-bible-en"
REPO = Path(sys.argv[2]) if len(sys.argv) > 2 else _DEFAULT_REPO

DPI = 300
LAB_HEIGHT = 1250          # iframe height used by the scaffold manifest (as in the ch01 entry)
STAND_IN = {"ch01-fig04"}  # static roofline stand-in for the ch01 lab, from figures/src/ch01_make_figures.py
# Key frame per chapter (index in the SRC GIF; chosen by reading contact sheets, not frame 0).
KEYFRAME = {"ch01": 37, "ch02": 19, "ch03": 30, "ch04": 32, "ch05": 43, "ch06": 26, "ch07": 25,
            "ch08": 17, "ch09": 22, "ch10": 29, "ch11": 27, "ch12": 21, "ch13": 25, "ch14": 3}

FIG = REPO / "figures"
WEB = REPO / "web"
XML_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}


def line_of(s, pos):
    return s.count("\n", 0, pos) + 1


def plain(fragment):
    """Caption text: drop the leading '<strong>Figure N.</strong>', strip tags, unescape."""
    t = re.sub(r"^\s*<strong>[^<]*</strong>\s*", "", fragment.strip())
    t = re.sub(r"<[^>]+>", "", t)
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


def div_end(s, start):
    depth = 0
    for t in re.finditer(r"<div\b[^>]*>|</div>", s[start:]):
        depth += -1 if t.group(0) == "</div>" else 1
        if depth == 0:
            return start + t.end()
    raise ValueError("unclosed div at line %d" % line_of(s, start))


def chapter_items(path):
    s = path.read_text(encoding="utf-8")
    items = []
    for m in re.finditer(r'<figure class="figure">(.*?)</figure>', s, re.S):
        body = m.group(1)
        cap = re.search(r"<figcaption>(.*?)</figcaption>", body, re.S)
        caption = plain(cap.group(1)) if cap else ""
        svg = re.search(r"<svg\b.*?</svg>", body, re.S)
        if svg:
            label = re.search(r'aria-label="([^"]*)"', svg.group(0))
            items.append(dict(pos=m.start(), kind="svg", line=line_of(s, m.start()), svg=svg.group(0),
                              anchor='figure > svg[aria-label="%s"]' % (label.group(1) if label else ""),
                              caption=caption))
            continue
        img = re.search(r'<img src="([^"]+\.gif)"', body)
        if not img:
            raise ValueError("figure without svg or gif at line %d of %s" % (line_of(s, m.start()), path.name))
        items.append(dict(pos=m.start(), kind="gif", line=line_of(s, m.start()),
                          gif=(path.parent / img.group(1)).resolve(),
                          anchor='figure > img[src="%s"]' % img.group(1), caption=caption))
    for m in re.finditer(r'<div class="lab-box"[^>]*>', s):
        end = div_end(s, m.start())
        lab_html = s[m.start():end]
        title = re.search(r'<span class="lab-title">(.*?)</span>', lab_html, re.S)
        title = plain(title.group(1)) if title else "Interactive lab"
        items.append(dict(pos=m.start(), kind="lab", line=line_of(s, m.start()), lab=lab_html,
                          anchor='div.lab-box "%s"' % title, caption="Interactive lab: " + title, title=title))
    items.sort(key=lambda it: it["pos"])
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", s, re.S)
    return s, items, scripts


# ---------------------------------------------------------------- monochrome SVG
TAG_RE = re.compile(r"<(\w[\w:-]*)((?:\s+[\w:-]+=\"[^\"]*\")*)\s*(/?)>")
ATTR_RE = re.compile(r'([\w:-]+)="([^"]*)"')
DECL_RE = re.compile(r"(fill|stroke|color)\s*:\s*([^;\"}]+)")


def mono_value(prop, val, tag):
    """Black ink on white: strokes, text and colour are #000; fills become a grey of the same tone."""
    v = val.strip()
    low = v.lower()
    if low in ("none", "transparent", "inherit", "white", "#fff", "#ffffff"):
        return v
    if prop in ("stroke", "color"):
        return "#000"
    if tag in ("text", "tspan"):
        return "#000"
    if tag in ("g", "svg") and (low == "currentcolor" or low.startswith("var(")):
        return "#000"  # group text colour is inherited by the labels inside it
    m = re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", v)
    if m:
        h = m.group(1)
        h = "".join(c * 2 for c in h) if len(h) == 3 else h
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        lum = round(0.299 * r + 0.587 * g + 0.114 * b)
        return "#%02x%02x%02x" % (lum, lum, lum)
    return "#d9d9d9"  # var(--...), color-mix(), rgba(), hsl(): a light tint


def mono_svg(svg):
    svg = re.sub(r"&([A-Za-z][A-Za-z0-9]*);",
                 lambda m: m.group(0) if m.group(1) in XML_ENTITIES else html.unescape(m.group(0)), svg)

    def mono_tag(m):
        tag, attrs, slash = m.group(1), m.group(2), m.group(3)

        def rep(a):
            name, val = a.group(1), a.group(2)
            if name in ("fill", "stroke", "color", "stop-color"):
                return '%s="%s"' % (name, mono_value(name, val, tag))
            if name == "style":
                return 'style="%s"' % DECL_RE.sub(
                    lambda d: "%s:%s" % (d.group(1), mono_value(d.group(1), d.group(2), tag)), val)
            if name == "font-family":
                return 'font-family="DejaVu Sans"'
            return a.group(0)
        return "<%s%s%s>" % (tag, ATTR_RE.sub(rep, attrs), slash)

    svg = TAG_RE.sub(mono_tag, svg)
    svg = re.sub(r"<style>(.*?)</style>",
                 lambda m: "<style>" + DECL_RE.sub(
                     lambda d: "%s:%s" % (d.group(1), mono_value(d.group(1), d.group(2), "")),
                     m.group(1)) + "</style>", svg, flags=re.S)
    if not re.search(r"<svg[^>]*\swidth=", svg):
        vb = re.search(r'viewBox="[\d.\s-]*?([\d.]+)\s+([\d.]+)"', svg)
        w, h = (vb.group(1), vb.group(2)) if vb else ("640", "320")
        svg = re.sub(r"<svg\b", '<svg width="%s" height="%s"' % (w, h), svg, count=1)
    if "xmlns=" not in svg.split(">", 1)[0]:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return svg


def placeholder_svg(fid, title):
    lines = textwrap.wrap("Interactive lab: " + title, 64)
    body = []
    y = 40
    for ln in lines:
        body.append('<text x="24" y="%d" font-size="16" fill="#000">%s</text>' % (y, escape(ln)))
        y += 24
    y += 14
    for ln in ["This lab is interactive. The static edition does not draw it.",
               "Open web/%s.html in a browser to use its controls and presets." % fid]:
        body.append('<text x="24" y="%d" font-size="13" fill="#000">%s</text>' % (y, escape(ln)))
        y += 22
    h = y + 6
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="640" height="%d" viewBox="0 0 640 %d" '
            'font-family="DejaVu Sans"><rect x="1" y="1" width="638" height="%d" fill="none" '
            'stroke="#000" stroke-width="1.5"/>%s</svg>' % (h, h, h - 2, "".join(body)))


def write_svg_outputs(svg_text, stem):
    svg_path = FIG / (stem + ".svg")
    svg_path.write_text(svg_text, encoding="utf-8")
    cairosvg.svg2pdf(bytestring=svg_text.encode("utf-8"), write_to=str(FIG / (stem + ".pdf")))
    cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), write_to=str(FIG / (stem + ".png")),
                     scale=DPI / 96.0, background_color="white")
    flat = Image.new("RGB", Image.open(FIG / (stem + ".png")).size, "white")
    flat.paste(Image.open(FIG / (stem + ".png")).convert("RGBA"), (0, 0),
               Image.open(FIG / (stem + ".png")).convert("RGBA"))
    flat.save(FIG / (stem + ".png"))
    return svg_path


# ---------------------------------------------------------------- GIF key frame
def gif_keyframe(gif, index):
    im = Image.open(gif)
    for i, fr in enumerate(ImageSequence.Iterator(im)):
        if i == index:
            # SRC GIFs are light-on-dark; invert luminance for black ink on white (ruling 2).
            return ImageOps.invert(ImageOps.grayscale(fr.convert("RGB")))
    raise ValueError("%s has no frame %d" % (gif, index))


# ---------------------------------------------------------------- lab web page
def lab_page(fid, title, lab_html, scripts, chapter_labs, styles=""):
    """One lab as a page of its own.  The chapter's other labs are in the page only so that the chapter script finds
    its element ids: they are hidden.  `styles` is the chapter's <style> (the CSS of its labs: c5-*, sw-*, ...)."""
    inline = "\n".join("<script>\n%s\n</script>" % sc for sc in scripts)
    own = lab_html
    lab_html = "\n".join(['<div id="%s">' % fid + own + "</div>"] +
                         ['<div hidden>' + other + "</div>" for other in chapter_labs if other != own])
    style = "<style>\n%s\n</style>\n" % styles.strip() if styles.strip() else ""
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<title>%s</title>\n<link rel="stylesheet" href="book.css">\n%s</head>\n<body>\n'
            '%s\n<script src="book.js"></script>\n%s\n</body>\n</html>\n'
            % (escape(title), style, lab_html, inline))


def unresolved_ids(page_html, scripts):
    """ids the chapter script reads (getElementById, $ / querySelector '#id') that the page lacks."""
    js = "\n".join(scripts)
    wanted = set(re.findall(r"getElementById\(\s*['\"]([^'\"]+)['\"]", js))
    wanted |= set(re.findall(r"""(?:\$|querySelector(?:All)?)\(\s*['"]#([A-Za-z][\w-]*)['"]""", js))
    have = set(re.findall(r'id="([^"]+)"', page_html))
    return sorted(wanted - have)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    if not LABS_ONLY:
        shutil.copy(SRC / "styles" / "book.css", WEB / "book.css")
        shutil.copy(SRC / "scripts" / "book.js", WEB / "book.js")

    manifest, web_manifest, report = {}, {}, []
    audit = []
    for chap in sorted((SRC / "chapters").glob("ch*.html")):
        ch = chap.name[:4]  # chNN
        page_src, items, scripts = chapter_items(chap)
        styles = "\n".join(re.findall(r"<style[^>]*>(.*?)</style>", page_src, re.S))
        counts = dict(svg=0, gif=0, lab=0, placeholder=0, stand_in=0)
        for k, it in enumerate(items, 1):
            fid = "%s-fig%02d" % (ch, k)
            rel = "chapters/" + chap.name
            entry = dict(chapter=ch, kind=it["kind"], caption=it["caption"],
                         source=dict(file=rel, line=it["line"], anchor=it["anchor"]))
            if LABS_ONLY and it["kind"] != "lab":
                continue
            if it["kind"] == "svg":
                counts["svg"] += 1
                svg_text = mono_svg(it["svg"])
                write_svg_outputs(svg_text, fid)
                entry["web"] = None
            elif it["kind"] == "gif":
                counts["gif"] += 1
                img = gif_keyframe(it["gif"], KEYFRAME[ch])
                img.save(FIG / (fid + ".png"))
                img.save(FIG / (fid + ".pdf"), "PDF", resolution=144.0)
                shutil.copy(it["gif"], WEB / (fid + ".gif"))
                entry["frame"] = KEYFRAME[ch]
                entry["web"] = "web/%s.gif" % fid
                entry["source"]["asset"] = "assets/gifs/" + it["gif"].name
                web_manifest[fid] = dict(type="gif", file="web/%s.gif" % fid)
            else:
                counts["lab"] += 1
                labs = [x["lab"] for x in items if x["kind"] == "lab"]
                page = lab_page(fid, it["title"], it["lab"], scripts, labs, styles)
                (WEB / (fid + ".html")).write_text(page, encoding="utf-8")
                if LABS_ONLY:
                    continue
                entry["web"] = "web/%s.html" % fid
                web_manifest[fid] = dict(type="lab", file="web/%s.html" % fid, height=LAB_HEIGHT)
                missing = unresolved_ids(page, scripts)
                audit.append((fid, it["title"], missing))
                if fid in STAND_IN:
                    counts["stand_in"] += 1
                    entry["static_note"] = "static stand-in of the lab default state (ch01_make_figures.py)"
                    img = Image.open(FIG / (fid + ".png")).convert("RGB")
                    img.save(FIG / (fid + ".pdf"), "PDF", resolution=200.0)
                else:
                    counts["placeholder"] += 1
                    write_svg_outputs(placeholder_svg(fid, it["title"]), fid)
                    entry["static_note"] = "placeholder: the lab has no static default state in SRC"
            entry["static"] = dict(pdf="figures/%s.pdf" % fid, png="figures/%s.png" % fid,
                                   svg=("figures/%s.svg" % fid) if it["kind"] != "gif" else None)
            if it["kind"] == "gif" or fid in STAND_IN:
                entry["static"]["svg"] = None
            manifest[fid] = entry
        report.append((ch, counts))

    if LABS_ONLY:
        return
    (FIG / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (WEB / "manifest.json").write_text(json.dumps(web_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("| chapter | inline SVG | GIF | lab | lab placeholder | lab stand-in | total |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    tot = dict(svg=0, gif=0, lab=0, placeholder=0, stand_in=0)
    for ch, c in report:
        total = c["svg"] + c["gif"] + c["lab"]
        print("| %s | %d | %d | %d | %d | %d | %d |" % (ch, c["svg"], c["gif"], c["lab"], c["placeholder"], c["stand_in"], total))
        for k in tot:
            tot[k] += c[k]
    print("| **all** | %d | %d | %d | %d | %d | %d |" % (tot["svg"], tot["gif"], tot["lab"], tot["placeholder"],
                                                       tot["stand_in"], tot["svg"] + tot["gif"] + tot["lab"]))
    print()
    print("Lab web pages: ids the chapter script reads that the lab page does not contain (unverified in a browser):")
    for fid, title, missing in audit:
        print("- %s (%s): %s" % (fid, title, ", ".join(missing) if missing else "none"))


if __name__ == "__main__":
    main()
