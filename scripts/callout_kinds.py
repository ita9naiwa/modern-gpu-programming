#!/usr/bin/env python3
"""callout_kinds.py -- write html/callout-kinds.json: the colour kind (info, tip, warn, danger, deep) the native
edition gives each callout, keyed by "chNN|normalised title" and by the bare normalised title (most common kind).
The LaTeX \\begin{callout}{Title} has no kind argument; scripts/pandoc_filter.lua looks the kind up here
and falls back to title keywords.  Usage: python3 scripts/callout_kinds.py [SRC_DIR]"""
import collections, glob, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "gpu-programming-bible-en"
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
book_txt = re.sub(r"(?m)^\s*%.*$", "", (ROOT / "book.tex").read_text(encoding="utf-8"))
sem_to_new = {}
for idx, rel in enumerate(re.findall(r"^\s*\\input\{(chapters/[^}]+)\}", book_txt, re.M), 1):
    p = ROOT / (rel if rel.endswith(".tex") else rel + ".tex")
    if p.is_file():
        m_sem = re.search(r"\\chapter(?:\[[^\]]*\])?\{.*?\}\s*\\label\{(ch\d\d)\}", p.read_text(encoding="utf-8")[:4096], re.S)
        sem_to_new[m_sem.group(1) if m_sem else p.stem] = "ch%02d" % idx
per, bare = {}, collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(str(SRC / "chapters" / "ch*.html"))) + [str(SRC / n) for n in ("cheatsheet.html", "exercises.html")]:
    raw_ch = Path(f).name[:4]
    ch = sem_to_new.get(raw_ch, raw_ch)
    s = open(f, encoding="utf-8").read()
    for m in re.finditer(r'<div class="callout callout-(info|tip|warn|danger|deep)\b[^"]*"[^>]*>\s*<div class="callout-title">(.*?)</div>', s, re.S):
        t = norm(re.sub(r"<[^>]+>", "", m.group(2)))
        per.setdefault("%s|%s" % (ch, t), m.group(1)); bare[t][m.group(1)] += 1
out = dict(per)
for t, c in bare.items():
    out[t] = c.most_common(1)[0][0]
(ROOT / "html" / "callout-kinds.json").write_text(json.dumps(out, indent=0, sort_keys=True) + "\n", encoding="utf-8")
print(len(per), "chapter titles,", len(bare), "bare titles")
