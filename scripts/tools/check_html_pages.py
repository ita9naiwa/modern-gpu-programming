#!/usr/bin/env python3
"""check_html_pages.py DIST_HTML REPO -- page audit over dist/html: raw TeX, hero-meta, Rule 28 duplicate Unicode+LaTeX math, drills with collapsible solutions, sidebar completeness, assets (exits non-zero on any defect)"""
import glob, html as htmlmod, os, re, sys
H = sys.argv[1]
pages = sorted(glob.glob(H + "/*.html") + glob.glob(H + "/chapters/*.html"))
bad = []
ch_tex = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(sys.argv[2], "chapters/ch*.tex")))
SUBSUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉−", "01234567890123456789-")
UNI_MATH_CH = re.compile(r"[α-ωΑ-Ω·×≤≥≈≠±⌊⌋⌈⌉∞∑∏⁰-⁹₀-₉]")
def strip(t):
    t = re.sub(r"<(pre|code|script|style|annotation)\b.*?</\1>", "", t, flags=re.S)
    return re.sub(r"<[^>]+>", "", t)
def _norm_math(s):
    s = htmlmod.unescape(s).translate(SUBSUP)
    s = re.sub(r"[\s·×⋅*(),]", "", s)
    return s
def check_dup_math(rel, html_text):
    """Rule 28: flag Unicode math immediately followed by (<math>same</math>) or <math>same</math>."""
    cleaned = re.sub(r"<(pre|code|script|style)\b.*?</\1>", " ", html_text, flags=re.S)
    for m in re.finditer(r"([^<>]{1,60}?)(\(\s*)?<math\b[^>]*>(.*?)</math>(\s*\))?", cleaned, flags=re.S):
        has_parens = bool(m.group(2) and m.group(4))
        if bool(m.group(2)) != bool(m.group(4)):
            continue
        pre_txt = htmlmod.unescape(m.group(1))
        m_inner = re.sub(r"<[^>]+>", "", re.sub(r"<annotation\b.*?</annotation>", "", m.group(3), flags=re.S))
        nm = _norm_math(m_inner)
        if len(nm) < 2:
            continue
        # Take trailing math-like phrase (after last sentence/clause separator)
        tail = re.split(r"[:;,.!?]|\b(?:for|where|with|and|or|if|when|as|in|of|to|by|at|from|is|are)\b", pre_txt)[-1].strip()
        # Strip one trailing word such as 'reads' in '2·K·M·N reads ($2KMN$)'
        tail_cand = [tail, re.sub(r"\s+[A-Za-z]{2,}\s*$", "", tail).strip()] if has_parens else [tail]
        for tc in tail_cand:
            if tc and UNI_MATH_CH.search(tc) and _norm_math(tc) == nm:
                sep = " (" + m_inner.strip() + ")" if has_parens else " " + m_inner.strip()
                bad.append((rel, "duplicate math (Rule 28)", (tc + sep)[:100]))
                break
for p in pages:
    rel = os.path.relpath(p, H); t = open(p, encoding="utf-8").read(); s = strip(t)
    for m in re.finditer(r".{0,40}(?:\\(?:begin|end|frac|texttt|textbf|emph|label|ref|xref|section|item|operatorname|text|mathrm|sum|cdot|times|lceil|lfloor)\b|\$[^$\s][^$]{0,40}\$|\\\(|\\\[).{0,40}", s):
        bad.append((rel, "raw TeX", m.group(0).strip()[:100]))
    check_dup_math(rel, t)
    if "hero-meta" in t: bad.append((rel, "hero-meta", ""))
    for m in re.finditer(r'(?:src|href)="(web/[^"#]*|figures/[^"#]*)"', t):
        if not os.path.exists(os.path.join(os.path.dirname(p), m.group(1))) and not os.path.exists(os.path.join(H, m.group(1))):
            bad.append((rel, "missing asset", m.group(1)))
    npr = len(re.findall(r'<div class="practice[ "]', t)); nsol = len(re.findall(r'<details class="solution"', t))
    if rel.startswith('chapters/') and nsol < npr: bad.append((rel, "practice blocks %d > collapsible solutions %d" % (npr, nsol), ""))
    if "<summary" in t and re.search(r'<details class="solution" open', t): bad.append((rel, "solution open by default", ""))
idx = open(H + "/index.html", encoding="utf-8").read()
for c in ch_tex:
    for p in pages:
        if "/chapters/" in p:
            t = open(p, encoding="utf-8").read(); sb = re.search(r'<aside class="sidebar".*?</aside>', t, re.S)
            if not sb or ("chapters/%s.html" % c) not in sb.group(0) and ("%s.html" % c) not in sb.group(0):
                bad.append((os.path.relpath(p, H), "sidebar lacks " + c, ""))
print("pages: %d, chapters in tex: %d" % (len(pages), len(ch_tex)))
for b in bad: print("DEFECT", *b, sep=" | ")
print("defects: %d" % len(bad))
if bad:
    sys.exit(1)
