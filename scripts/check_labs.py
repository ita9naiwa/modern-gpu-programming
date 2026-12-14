#!/usr/bin/env python3
"""check_labs.py -- headless-Chromium check of every interactive lab in dist/html (works from file://).

  python3 scripts/check_labs.py [DIST_HTML_DIR] [--widths 1280,390]

Static (no browser): no <iframe> in any page has a height attribute, a style with height, or scrolling other than "no".
Browser, for every lab iframe of every chapter page at every width:
  * the frame got its height from the lab (html/nav.js);
  * inside the frame scrollHeight <= clientHeight and scrollWidth <= clientWidth (no inner scrollbar);
  * the last card of the lab (last visible element of .lab-box) ends inside the frame (nothing clipped);
  * the lab produced no console error / uncaught exception and has content (controls, cards).
Needs the python package playwright and a Chromium (PLAYWRIGHT_BROWSERS_PATH); exit 2 when it is not available.
Exit 0 = all good, 1 = a lab failed.
"""
import glob, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
widths = [1280, 390]
for a in sys.argv[1:]:
    if a.startswith("--widths"):
        widths = [int(x) for x in a.split("=", 1)[1].split(",")]
D = os.path.abspath(args[0]) if args else os.path.join(ROOT, "dist", "html")
fails, nlabs = [], 0


def static_check():
    n = 0
    for f in sorted(glob.glob(os.path.join(D, "**", "*.html"), recursive=True)):
        if os.sep + "web" + os.sep in f:
            continue
        t = open(f, encoding="utf-8").read()
        for m in re.finditer(r'<iframe\b(?:"[^"]*"|[^">])*>', t):
            tag = m.group(0)
            n += 1
            rel = os.path.relpath(f, D)
            if re.search(r"\sheight\s*=", tag) or re.search(r'style\s*=\s*"[^"]*height', tag):
                fails.append("%s: <iframe> with a fixed height: %s" % (rel, tag[:120]))
            if not re.search(r'scrolling\s*=\s*"no"', tag):
                fails.append("%s: <iframe> may scroll (no scrolling=\"no\"): %s" % (rel, tag[:120]))
    print("static: %d iframes checked" % n)


JS = """() => {
  const de = document.documentElement, b = document.body;
  const box = document.querySelector('.lab-box') || b;
  const els = [...box.querySelectorAll('*')].filter(e => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e);
      return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && s.position !== 'fixed'; });
  const lastBottom = Math.max(box.getBoundingClientRect().bottom, ...els.map(e => e.getBoundingClientRect().bottom));
  return { sh: de.scrollHeight, ch: de.clientHeight, sw: de.scrollWidth, cw: de.clientWidth, bsh: b.scrollHeight,
           lastBottom: Math.ceil(lastBottom), innerH: window.innerHeight, n: els.length,
           controls: box.querySelectorAll('input,select,button,canvas,svg,table').length };
}"""


def browser_check():
    global nlabs
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed: browser check not run")
        return 2
    # Legacy chapter URLs immediately redirect, destroying the page context.
    pages = sorted(glob.glob(os.path.join(D, "chapters", "ch[0-9][0-9].html")))
    if not pages:
        raise RuntimeError("No chapter pages in " + D)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("LABCHECK_CHROMIUM"),
                              args=["--allow-file-access-from-files", "--no-sandbox"])
        for f in pages:
            for w in widths:
                pg = b.new_page(viewport={"width": w, "height": 900})
                errs = []
                pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
                pg.on("pageerror", lambda e: errs.append("uncaught: " + str(e)))
                pg.goto("file://" + os.path.abspath(f))
                for k, el in enumerate(pg.query_selector_all("iframe.lab-frame")):
                    el.scroll_into_view_if_needed()
                    for _ in range(50):
                        if el.get_attribute("data-lab-sized"):
                            break
                        pg.wait_for_timeout(100)
                    pg.wait_for_timeout(400)
                    name = "%s %s @%d" % (os.path.basename(f), el.get_attribute("data-lab"), w)
                    nlabs += 1
                    if not el.get_attribute("data-lab-sized"):
                        fails.append(name + ": the frame never received a height from the lab")
                        continue
                    fr = el.content_frame()
                    r = fr.evaluate(JS)
                    fh = el.bounding_box()["height"]
                    ok = r["sh"] <= r["ch"] and r["sw"] <= r["cw"] and r["lastBottom"] <= r["ch"] and r["n"] > 5 and r["controls"] > 0
                    print(("ok   " if ok else "FAIL ") + name, "frame h=%d scrollH=%d clientH=%d scrollW=%d clientW=%d lastBottom=%d elements=%d" % (
                        fh, r["sh"], r["ch"], r["sw"], r["cw"], r["lastBottom"], r["n"]))
                    if not ok:
                        fails.append("%s: scrollH %d > clientH %d, or scrollW %d > clientW %d, or last card bottom %d beyond the frame, or empty lab (%s)" % (
                            name, r["sh"], r["ch"], r["sw"], r["cw"], r["lastBottom"], r))
                    if r["lastBottom"] < r["ch"] - 60:
                        fails.append("%s: frame is %d px taller than the lab content (blank space)" % (name, r["ch"] - r["lastBottom"]))
                if errs:
                    fails.append("%s @%d: console errors: %s" % (os.path.basename(f), w, errs[:3]))
                pg.close()
        b.close()
    return 0


if __name__ == "__main__":
    static_check()
    rc = browser_check()
    print("%d lab views checked, %d failure(s)" % (nlabs, len(fails)))
    for x in fails:
        print("FAIL:", x)
    sys.exit(1 if fails else rc)
