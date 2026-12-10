#!/usr/bin/env python3
"""make_blog_bundle.py -- package dist/html/chapters/chNN.html into a standalone blog bundle dist/blog/chNN/ + dist/blog/chNN.zip.

  python3 scripts/tools/make_blog_bundle.py [04]

Outputs:
  dist/blog/chNN/index.html      standalone nav-free chapter page (with in-page section TOC sidebar, collapsible)
  dist/blog/chNN/chNN.html       identical copy so both index.html and chNN.html open directly from file://
  dist/blog/chNN/book.css        chapter stylesheet
  dist/blog/chNN/nav.js          sidebar toggle + lab iframe auto-resizer
  dist/blog/chNN/web/fonts/*     local Latin Modern Roman/Sans/Math woff2 fonts
  dist/blog/chNN/web/*           only the GIFs, colour SVGs, and interactive lab HTML+CSS referenced by chNN
  dist/blog/chNN/figures/*       any static figures referenced by chNN (plus PDF/PNG companions of chNN figures)
  dist/blog/chNN.zip             deterministic zip archive of dist/blog/chNN/

All links inside dist/blog/chNN/{index,chNN}.html are strictly relative or in-page #anchors; cross-chapter book links
(e.g. ch05.html#ch05:divide) are converted into styled non-broken <span class="xref-ext"> labels so zero broken
file:// links exist in the standalone bundle.
"""
import argparse
import glob
import os
import re
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIST = os.path.join(ROOT, "dist")
HTMLDIR = os.path.join(DIST, "html")


def build_bundle(num):
    ch = "ch%02d" % int(num)
    src_page = os.path.join(HTMLDIR, "chapters", ch + ".html")
    if not os.path.exists(src_page):
        sys.exit("missing %s (run make html first)" % src_page)

    out_dir = os.path.join(DIST, "blog", ch)
    zip_path = os.path.join(DIST, "blog", ch + ".zip")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "web", "fonts"), exist_ok=True)

    raw = open(src_page, encoding="utf-8").read()
    m_sec = re.search(r'<section\b[^>]*\bid="([^"]+)"[^>]*\bclass="[^"]*\blevel1\b|<section\b[^>]*\bclass="[^"]*\blevel1\b[^>]*\bid="([^"]+)"', raw)
    root_id = (m_sec.group(1) or m_sec.group(2)) if m_sec else ch
    tex_page = os.path.join(ROOT, "chapters", ch + ".tex")
    sem_ch = root_id
    if os.path.exists(tex_page):
        m_lbl = re.search(r"\\chapter(?:\[[^\]]*\])?\{.*?\}\s*\\label\{(ch\d\d)\}", open(tex_page, encoding="utf-8").read(4096), re.S)
        if m_lbl:
            sem_ch = m_lbl.group(1)

    # 1. Rewrite "../" asset prefixes (since chapters/ch04.html moves up to index.html / ch04.html)
    html = raw.replace('href="../book.css"', 'href="book.css"').replace('src="../nav.js"', 'src="nav.js"')
    html = re.sub(r'\b(src|href|poster)="\.\./((?:web|figures)/[^"]+)"', r'\1="\2"', html)

    # 2. Remove book-wide <nav class="pager">...</nav> bars
    html = re.sub(r'<nav class="pager">.*?</nav>', "", html, flags=re.S)

    # 3. Replace book-wide sidebar with a clean, Chapter-only in-page section TOC sidebar
    m_cur = re.search(r'<li class="current"><details open><summary><a href="[^"]*">(.*?)</a></summary>(<ul>.*?</ul>)</details></li>', html, re.S)
    if m_cur:
        ch_label, sec_ul = m_cur.group(1), m_cur.group(2)
        blog_sidebar = (
            '<aside class="sidebar" id="sidebar">'
            '<a class="home" href="#%s">Modern GPU Programming</a>'
            '<ul><li class="part">Standalone Chapter</li>'
            '<li class="current"><details open><summary><a href="#%s">%s</a></summary>%s</details></li>'
            '</ul></aside>' % (root_id, root_id, ch_label, sec_ul)
        )
        html = re.sub(r'<aside class="sidebar" id="sidebar">.*?</aside>', lambda _: blog_sidebar, html, count=1, flags=re.S)

    # 4. Unwrap cross-chapter / appendix links (chMM.html..., ../cheatsheet.html..., ../index.html) into clean text spans
    def unwrap_other_page(m):
        href, inner = m.group(1), m.group(2)
        if href.startswith(("http://", "https://", "mailto:", "#", "web/", "figures/")):
            return m.group(0)
        if href in ("index.html", ch + ".html") or href.startswith(ch + ".html#"):
            frag = href.partition("#")[2]
            return '<a href="#%s">%s</a>' % (frag or root_id, inner)
        return '<span class="xref-ext">%s</span>' % inner

    html = re.sub(r'<a\b[^>]*\bhref="([^"]+)"[^>]*>(.*?)</a>', unwrap_other_page, html, flags=re.S)

    # 5. Copy book.css (plus subtle styling for .xref-ext) and nav.js
    css = open(os.path.join(HTMLDIR, "book.css"), encoding="utf-8").read()
    css += "\nspan.xref-ext { color: var(--muted); font-style: italic; }\n"
    open(os.path.join(out_dir, "book.css"), "w", encoding="utf-8").write(css)
    shutil.copy2(os.path.join(HTMLDIR, "nav.js"), os.path.join(out_dir, "nav.js"))

    # 6. Copy local fonts referenced by book.css
    for f in sorted(glob.glob(os.path.join(HTMLDIR, "web", "fonts", "*"))):
        shutil.copy2(f, os.path.join(out_dir, "web", "fonts", os.path.basename(f)))

    # 7. Copy every web/ and figures/ asset referenced by the chapter HTML
    assets = sorted(set(re.findall(r'\b(?:src|href|poster)="((?:web|figures)/[^"#]+)"', html)))
    need_lab_css = False
    for rel in assets:
        src_f = os.path.join(HTMLDIR, rel)
        if not os.path.exists(src_f):
            sys.exit("missing referenced asset %s" % src_f)
        dst_f = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst_f), exist_ok=True)
        shutil.copy2(src_f, dst_f)
        if rel.startswith("web/") and rel.endswith(".html"):
            need_lab_css = True
            # Also check any local assets inside the lab html
            lab_txt = open(src_f, encoding="utf-8").read()
            for sub in set(re.findall(r'\b(?:src|href)="((?!https?:|mailto:|data:|#)[^"]+)"', lab_txt)):
                sub_src = os.path.normpath(os.path.join(os.path.dirname(src_f), sub))
                sub_dst = os.path.normpath(os.path.join(os.path.dirname(dst_f), sub))
                if os.path.exists(sub_src) and not os.path.exists(sub_dst):
                    os.makedirs(os.path.dirname(sub_dst), exist_ok=True)
                    shutil.copy2(sub_src, sub_dst)
    if need_lab_css and os.path.exists(os.path.join(HTMLDIR, "web", "book.css")):
        shutil.copy2(os.path.join(HTMLDIR, "web", "book.css"), os.path.join(out_dir, "web", "book.css"))

    # 8. Also copy static figure PNG/PDF/SVG companions for semantic chXX and referenced assets into figures/
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    ref_stems = {os.path.splitext(os.path.basename(r))[0] for r in assets}
    comp_files = set(glob.glob(os.path.join(ROOT, "figures", sem_ch + "-*")))
    for st in ref_stems:
        comp_files.update(glob.glob(os.path.join(ROOT, "figures", st + ".*")))
    for f in sorted(comp_files):
        if os.path.isfile(f):
            shutil.copy2(f, os.path.join(out_dir, "figures", os.path.basename(f)))

    # Write both index.html and chNN.html
    for name in ("index.html", ch + ".html"):
        open(os.path.join(out_dir, name), "w", encoding="utf-8").write(html)

    # 9. Verify zero broken relative links or missing #anchors inside the bundle
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    for h in sorted(set(re.findall(r'\b(?:href|src)="((?!https?:|mailto:|data:)[^"]*)"', html))):
        path, _, frag = h.partition("#")
        if not path:
            if frag and frag not in ids:
                sys.exit("blog bundle broken #anchor: #%s" % frag)
        else:
            tgt = os.path.normpath(os.path.join(out_dir, path))
            if not os.path.exists(tgt):
                sys.exit("blog bundle missing relative target: %s" % h)

    # 10. Create deterministic dist/blog/chNN.zip
    if os.path.exists(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(out_dir):
            dirs.sort()
            for fn in sorted(files):
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, os.path.join(DIST, "blog"))
                zi = zipfile.ZipInfo(arc, date_time=(2026, 12, 9, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                with open(full, "rb") as fh:
                    zf.writestr(zi, fh.read())

    print("blog bundle ready: %s (%d assets) -> %s (%d bytes)" % (out_dir, len(assets), zip_path, os.path.getsize(zip_path)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ch", nargs="?", default="04")
    a = ap.parse_args()
    build_bundle(a.ch)
