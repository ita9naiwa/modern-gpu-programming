#!/usr/bin/env python3
"""register_ch1517_gifs.py -- add the six ch15-ch17 animations (make_ch1517_gifs.py) to figures/manifest.json and web/manifest.json (idempotent)."""
import json, os, re


def plain(t):
    t = t.replace("{,}", ",").replace("\\tau", "tau").replace("\\_", "_").replace("\\%", "%").replace("$", "")
    for _ in range(3):
        t = re.sub(r"\\(?:texttt|text)\{([^{}]*)\}", r"\1", t)
    return t

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G = "scripts/make_ch1517_gifs.py"
ITEMS = [
 ("ch15-moe-permute", "ch15", "key frame: padded offsets",
  r"Token permutation of the worked example ($T = 512$, $K = 2$, $E = 8$, $\text{tile\_M} = 128$): the counts $m_e$, their exclusive prefix sum, the counts rounded up to 128, the padded offsets, and the sentinel slots that fill $M_{\text{post\_pad}} = 1{,}536$ rows against the static bound $M_{\text{alloc}} = 2{,}040$. The HTML edition animates the steps."),
 ("ch15-grouped-tiles", "ch15", "key frame: expert 0 tiles",
  r"The 12 tiles of the same example as the grouped-GEMM tile list \texttt{expert\_ids[$\tau$]}: blue rows are real, rose rows are sentinel padding, and expert 1 ($m_1 = 0$) owns no tile. The HTML edition animates the steps."),
 ("ch16-wave-streamk", "ch16", "key frame: Stream-K phase 2",
  r"Wave quantization for $T = 160$ tiles on 148 SMs with $K_{\text{iters}} = 128$: whole-tile scheduling needs two waves and leaves 136 SMs idle in wave 2 (54.05\%), while two-phase Stream-K splits the 1,536 remaining $K$-slices over all SMs (138 or 139 iterations each, 99.55\%). The HTML edition animates the steps."),
 ("ch17-triton-stages", "ch17", "key frame: TTGIR",
  r"The Triton lowering chain Python AST, TTIR, TTGIR, LLIR, PTX, SASS and the \texttt{cc.asm} key that dumps each stage. The HTML edition animates the steps."),
 ("ch17-cli-lowering", "ch17", "key frame: ptxas with the -O0 comparison",
  r"Experiment 3: one 29-line scale-bias MLIR kernel lowered by hand through \texttt{mlir-opt} (35 lines), \texttt{mlir-translate} (58), \texttt{opt -O3} (57), \texttt{llc} (56) and \texttt{ptxas} (40 SASS instructions, 18 registers), against 144 instructions and 30 registers at \texttt{-O0}. The HTML edition animates the steps."),
]
fp, wp = [os.path.join(ROOT, p) for p in ("figures/manifest.json", "web/manifest.json")]
fm, wm = json.load(open(fp, encoding="utf-8")), json.load(open(wp, encoding="utf-8"))
for name, ch, frame, cap in ITEMS:
    fm[name] = {"chapter": ch, "kind": "gif", "caption": plain(cap),
                "source": {"file": "chapters/%s.tex" % ch, "generator": G}, "frame": frame, "web": "web/%s.gif" % name,
                "static": {"pdf": "figures/%s.pdf" % name, "png": "figures/%s.png" % name, "svg": None}}
    wm[name] = {"type": "gif", "file": "web/%s.gif" % name}
for p, d in ((fp, fm), (wp, wm)):
    open(p, "w", encoding="utf-8").write(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
with open(os.environ.get("INSERTIONS_OUT", os.devnull), "w", encoding="utf-8") as f:
    for name, ch, frame, cap in ITEMS:
        f.write("%s: \\dualfigureunnumbered{%s}{%s}\n" % (ch, name, cap))
