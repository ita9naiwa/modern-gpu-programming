#!/usr/bin/env python3
"""html2tex_draft.py SRC_CHAPTER.html OUT.tex  -- first draft of a chapter in the book's LaTeX vocabulary.

A *starting point* for chapter rows, not a finished conversion: it knows the element/class
vocabulary of the English HTML chapters (see CONVERTING.md, table "HTML -> LaTeX") and writes
only macros/environments defined in preamble.tex.  Always read the result, fix what it flags
(lines starting with "%% CHECK"), then run scripts/check_preservation.py.
It never edits the source; it prints a report of what it dropped to stderr.
"""
import html, re, sys
from html.parser import HTMLParser

VOID = {"br", "img", "meta", "link", "input", "hr"}


class Node:
    def __init__(self, tag, attrs, parent=None):
        self.tag, self.attrs, self.parent, self.kids = tag, dict(attrs), parent, []

    def cls(self):
        return (self.attrs.get("class") or "").split()

    def text(self):
        if self.tag == "#t":
            return self.attrs["s"]
        return "".join(k.text() for k in self.kids)


class P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root", [])
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs, self.cur)
        self.cur.kids.append(n)
        if tag not in VOID:
            self.cur = n

    def handle_startendtag(self, tag, attrs):
        self.cur.kids.append(Node(tag, attrs, self.cur))

    def handle_endtag(self, tag):
        n = self.cur
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None and n.parent is not None:
            self.cur = n.parent

    def handle_data(self, d):
        self.cur.kids.append(Node("#t", [("s", d)], self.cur))


SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+"))
SUPRE = re.compile("([A-Za-z0-9.)]*?)([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)")
ESC = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "%": r"\%",
       "#": r"\#", "_": r"\_", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
report = {"dropped_links": [], "checks": [], "ids": {}}


def esc(s):
    return "".join(ESC.get(c, c) for c in s)


def typo(s):
    s = s.replace(" ", "~")
    s = re.sub(r"(^|[\s(\[{—])\"", "\\1“", s)
    s = s.replace('"', "”")
    s = re.sub(r"(\w)'", "\\1’", s)
    s = re.sub(r"(^|[\s(\[“])'", "\\1‘", s)
    return s


def supify(s):
    """unicode superscript runs -> math ($2^{20}$)"""
    def f(m):
        base, sup = m.group(1), "".join(SUP[c] for c in m.group(2))
        if not base:
            return "$^{%s}$" % sup
        return "$%s^{%s}$" % (base, sup)
    return SUPRE.sub(f, s)


class Conv:
    def __init__(self, chnum):
        self.ch = chnum  # "01"
        self.fig = 0
        self.sec = 0
        self.sub = 0
        self.out = []
        self.numlab = {}

    # -------- inline
    def inline(self, n):
        if n.tag == "#t":
            t = re.sub(r"\s+", " ", n.attrs["s"])
            return supify(typo(esc(t))) if False else self._text(t)
        tag = n.tag
        inner = lambda: "".join(self.inline(k) for k in n.kids)
        if tag in ("strong", "b"):
            return "\\textbf{%s}" % inner()
        if tag in ("em", "i"):
            return "\\emph{%s}" % inner()
        if tag == "code":
            if any(k.tag == "sup" for k in n.kids):
                return self.code_with_sup(n)
            return "\\texttt{%s}" % esc(n.text().replace(" ", " "))
        if tag == "sup":
            return self._sup(inner(), n)
        if tag == "sub":
            return "\\textsubscript{%s}" % inner()
        if tag == "br":
            return "\\\\\n"
        if tag == "a":
            return self.link(n, inner())
        if tag in ("script", "style", "svg", "button", "input", "select", "label"):
            return ""
        return inner()

    def code_with_sup(self, n):
        """<code>n = 2<sup>28</sup></code> -> \\texttt{n = }$2^{28}$"""
        parts = []
        for k in n.kids:
            if k.tag == "sup":
                m = re.search(r"(\d+)$", parts[-1]) if parts else None
                base = m.group(1) if m else ""
                if m:
                    parts[-1] = parts[-1][:m.start()]
                parts.append("\x00MATH$%s^{%s}$\x00" % (base, k.text()))
            else:
                parts.append(k.text().replace("\u00a0", " "))
        return "".join(("\\texttt{%s}" % esc(p)) if not p.startswith("\x00MATH") and p else p[5:-1] for p in parts)

    def _text(self, t):
        t = esc(t)
        t = typo(t)
        return t

    def _sup(self, s, n):
        return "\x00SUP{%s}\x00" % s

    def link(self, n, inner):
        href = n.attrs.get("href", "")
        txt = n.text().strip()
        if href.startswith("#"):
            lab = "ch%s:%s" % (self.ch, href[1:])
            m = re.fullmatch(r"(section|Section|sections)\s+([\d.]+[a-z]?)", txt)
            if m:
                return "%s~\\ref{%s}" % (m.group(1), lab)
            return "\\hyperref[%s]{%s}" % (lab, inner)
        m = re.match(r"(ch(\d\d))_[a-z0-9_]+\.html(?:#(.+))?$", href)
        if m:
            lab = "ch%s:%s" % (m.group(2), m.group(3)) if m.group(3) else "ch%s" % m.group(2)
            return "\\xref{%s}{%s}" % (lab, inner)
        if href.startswith("http"):
            u = href.replace("\\", "").replace("#", "\\#").replace("%", "\\%").replace("&", "\\&")
            return "\\href{%s}{%s}" % (u, inner)
        report["dropped_links"].append(href)
        return inner

    def fix_sup(self, s):
        """turn \x00SUP{x}\x00 into math attached to the base token before it"""
        def rep(m):
            base, sup = m.group(1), m.group(2)
            if base:
                return "$%s^{%s}$" % (base, sup)
            return "\\textsuperscript{%s}" % sup
        s = re.sub(r"((?:\d[\d,.]*|[A-Za-z]\w*|\))?)\x00SUP\{(.*?)\}\x00", rep, s)
        return s

    def para_text(self, n):
        s = "".join(self.inline(k) for k in n.kids)
        s = self.fix_sup(s)
        s = supify(s)
        s = re.sub(r"(\d+)\\textasciicircum\{\}(-?\d+)", r"$\1^{\2}$", s)   # literal 2^26 in the source -> math
        s = re.sub(r"[ \t]+", " ", s).strip()
        s = re.sub(r" *\\\\\n *", "\\\\\\\\\n", s)
        # one sentence per line
        s = re.sub(r"(?<=[a-z)\]\d%}][.!?])\s+(?=[A-Z\\$(“])", "\n", s)
        return s

    # -------- blocks
    def w(self, s=""):
        self.out.append(s)

    def blocks(self, kids):
        pend = []
        def flush():
            if pend:
                tmp = Node("p", [])
                tmp.kids = list(pend)
                t = self.para_text(tmp)
                if t:
                    self.w(t); self.w()
                pend.clear()
        for k in kids:
            if k.tag == "#t":
                if k.attrs["s"].strip():
                    pend.append(k)
                continue
            if k.tag in ("strong", "em", "code", "a", "span", "sup", "sub", "b", "i", "br") and self.is_inline_run(k):
                pend.append(k); continue
            flush()
            self.block(k)
        flush()

    def is_inline_run(self, k):
        return True

    def block(self, n):
        t, c = n.tag, n.cls()
        if t in ("aside", "script", "style", "head", "meta", "link", "title", "svg"):
            return
        if t == "p":
            tx = self.para_text(n)
            if not tx:
                return
            if "mini-note" in c:
                self.w("\\begin{mininote}"); self.w(tx); self.w("\\end{mininote}"); self.w()
            else:
                self.w(tx); self.w()
        elif t == "h1":
            title = re.sub(r"^Chapter\s+\d+\s*[·:.-]\s*", "", n.text().strip())
            self.w("\\chapter{%s}\\label{ch%s}" % (self.para_text(self.wrap(title)), self.ch)); self.w()
        elif t == "h2":
            self.heading2(n)
        elif t == "h3":
            self.heading3(n)
        elif t == "h4":
            self.w("\\subsubsection*{%s}" % self.para_text(n)); self.w()
        elif t in ("ul", "ol"):
            env = "itemize" if t == "ul" else "enumerate"
            self.w("\\begin{%s}" % env)
            for li in n.kids:
                if li.tag != "li":
                    continue
                self.w("\\item " + self.li(li))
            self.w("\\end{%s}" % env); self.w()
        elif t == "table":
            self.table(n)
        elif t == "pre":
            self.code(n, "")
        elif t == "figure":
            self.figure(n)
        elif t == "details":
            self.details(n)
        elif t == "header" and "chapter-hero" in c:
            self.hero(n)
        elif t == "div":
            self.div(n)
        elif t in ("main", "body", "html", "root", "section", "article"):
            self.blocks(n.kids)
        else:
            self.blocks(n.kids)

    def wrap(self, s):
        n = Node("p", [])
        n.kids = [Node("#t", [("s", s)])]
        return n

    def li(self, li):
        parts, nested = [], []
        inl = []
        for k in li.kids:
            if k.tag in ("ul", "ol"):
                nested.append(k)
            elif k.tag == "p":
                inl.append(k)
            else:
                parts.append(k)
        tmp = Node("p", [])
        tmp.kids = parts
        s = self.para_text(tmp)
        for p in inl:
            s += ("\n\n" if s else "") + self.para_text(p)
        sub = Conv(self.ch)
        for k in nested:
            sub.block(k)
        if sub.out:
            s += "\n" + "\n".join(sub.out).strip()
        return s

    def heading2(self, n):
        self.sec += 1; self.sub = 0
        title = self.para_text(n)
        m = re.match(r"(\d+)\.\s+(.*)", title, re.S)
        idv = n.attrs.get("id")
        if m and int(m.group(1)) == self.sec:
            self.w("\\section{%s}%s" % (m.group(2), self.lab(idv)))
            if idv: self.numlab[str(self.sec)] = "ch%s:%s" % (self.ch, idv)
        else:
            self.w("\\section*{%s}%s" % (title, self.lab(idv)))
            self.w("\\addcontentsline{toc}{section}{%s}" % title)
            report["checks"].append("h2 numbering differs from counter: " + title)
        self.w()

    def heading3(self, n):
        title = self.para_text(n)
        idv = n.attrs.get("id")
        if idv and idv.startswith("practice"):
            return
        m = re.match(r"(\d+)\.(\d+)\s+(.*)", title, re.S)
        if m and int(m.group(1)) == self.sec and int(m.group(2)) == self.sub + 1:
            self.sub += 1
            if not idv:
                idv = re.sub(r"[^a-z0-9]+", "-", re.sub(r"\\\w+|[{}$]", "", m.group(3)).lower()).strip("-")[:36]
            self.w("\\subsection{%s}%s" % (m.group(3), self.lab(idv)))
            if idv: self.numlab["%d.%d" % (self.sec, self.sub)] = "ch%s:%s" % (self.ch, idv)
        else:
            self.w("\\subsection*{%s}%s" % (title, self.lab(idv)))
        self.w()

    def lab(self, idv):
        if not idv:
            return ""
        return "\\label{ch%s:%s}" % (self.ch, idv)

    def hero(self, n):
        meta, lead = [], None
        for k in self.walk(n):
            if k.tag == "span" and "badge" in k.cls():
                meta.append(k.text().strip())
        for k in n.kids:
            if k.tag == "h1":
                self.block(k)
        # chapter-top metadata line retired (T185): not emitted
        for k in n.kids:
            if k.tag == "p" and "lead" in k.cls():
                self.w("\\begin{chapterlead}"); self.w(self.para_text(k)); self.w("\\end{chapterlead}"); self.w()

    def walk(self, n):
        for k in n.kids:
            yield k
            yield from self.walk(k)

    def div(self, n):
        c = n.cls()
        if "objectives-box" in c:
            self.w("\\begin{objectives}")
            items = []
            for k in n.kids:
                if k.tag == "strong":
                    self.w("\\textbf{%s}\\par" % self.para_text(k))
                elif "objective-item" in k.cls():
                    items.append(k)
            self.w("\\begin{itemize}")
            for it in items:
                self.w("\\item " + self.para_text(it))
            self.w("\\end{itemize}"); self.w("\\end{objectives}"); self.w()
        elif "callout" in c:
            title = ""
            body = []
            for k in n.kids:
                if "callout-title" in k.cls():
                    title = self.para_text(k)
                else:
                    body.append(k)
            self.w("\\begin{callout}{%s}" % title)
            self.blocks(body)
            self.w("\\end{callout}"); self.w()
        elif "code-block" in c:
            self.codeblock(n)
        elif "table-wrap" in c:
            self.w("\\begin{tablewrap}")
            for k in n.kids:
                if k.tag == "table":
                    self.table(k, inwrap=True)
            self.w("\\end{tablewrap}"); self.w()
        elif "formula" in c:
            self.w("\\begin{formula}"); self.w(self.para_text(n).replace("\n", "\n")); self.w("\\end{formula}"); self.w()
        elif "quiz-box" in c:
            self.quiz(n)
        elif "lab-box" in c:
            self.fig += 1
            title = ""
            for k in self.walk(n):
                if "lab-title" in k.cls():
                    title = self.para_text(k)
            self.w("\\duallab{ch%s-fig%02d}{%s}" % (self.ch, self.fig, title)); self.w()
            report["checks"].append("lab-box -> ch%s-fig%02d (interactive lab, web/ file + static figure needed)" % (self.ch, self.fig))
        elif "ref-list" in c:
            self.w("\\begin{refcards}")
            for a in n.kids:
                if a.tag != "a":
                    continue
                g = lambda cl: next((self.para_text(k) for k in a.kids if cl in k.cls()), "")
                self.w("\\refcard{%s}{%s}{%s}{%s}" % (a.attrs.get("href", "").replace("#", "\\#").replace("%", "\\%"), g("ref-card-org"), g("ref-card-title"), g("ref-card-desc")))
            self.w("\\end{refcards}"); self.w()
        elif "card" in c and any(k.tag == "h3" and (k.attrs.get("id") or "").startswith("practice") for k in n.kids):
            self.practice(n)
        elif "code-tabs" in c:
            for panel in n.kids:
                if "tab-panel" in panel.cls():
                    self.blocks(panel.kids)
        elif "tab-bar" in c or "chapter-footer" in c or n.attrs.get("id") == "chapter-footer-slot":
            return
        else:
            self.blocks(n.kids)

    def practice(self, n):
        h = next(k for k in n.kids if k.tag == "h3")
        badge = next((k for k in self.walk(h) if "badge" in k.cls()), None)
        stars = badge.text().count("★") if badge else 1
        title = re.sub(r"\s+", " ", "".join(self.inline(k) for k in h.kids if k is not badge and not (k.tag == "span" and "badge" in k.cls()))).strip()
        title = self.fix_sup(title)
        self.w("\\begin{practice}{%d}{%s}" % (stars, title))
        rest = [k for k in n.kids if k is not h]
        self.blocks(rest)
        self.w("\\end{practice}"); self.w()

    def details(self, n):
        summ = next((k for k in n.kids if k.tag == "summary"), None)
        body = [k for k in n.kids if k is not summ]
        st = summ.text().strip() if summ else ""
        if "solution" not in st.lower():
            report["checks"].append("details with summary %r mapped to solution env" % st)
        self.w("\\begin{solution}")
        self.blocks(body)
        self.w("\\end{solution}"); self.w()

    def quiz(self, n):
        q = next((k for k in n.kids if "quiz-q" in k.cls()), None)
        self.w("\\begin{quiz}{%s}" % self.para_text(q))
        opts = [k for k in self.walk(n) if "quiz-opt" in k.cls()]
        for o in opts:
            ok = o.attrs.get("data-correct") == "true"
            ex = o.attrs.get("data-explain", "")
            exn = Node("p", []); exn.kids = [Node("#t", [("s", ex)])]
            self.w("\\%s{%s}{%s}" % ("correct" if ok else "incorrect", self.para_text(o), self.para_text(exn)))
        self.w("\\end{quiz}"); self.w()

    def figure(self, n):
        self.fig += 1
        cap = next((k for k in n.kids if k.tag == "figcaption"), None)
        ct = ""
        if cap:
            ct = self.para_text(cap)
            ct = re.sub(r"^\\textbf\{Figure\s*\d+\.?\}\s*", "", ct)
        self.w("\\dualfigure{ch%s-fig%02d}{%s}" % (self.ch, self.fig, ct)); self.w()
        report["checks"].append("figure %d: needs figures/ch%s-fig%02d.png (+ web/ entry if animated)" % (self.fig, self.ch, self.fig))

    def codeblock(self, n):
        hdr = next((k for k in n.kids if "code-header" in k.cls()), None)
        title = ""
        if hdr:
            sp = next((k for k in hdr.kids if k.tag == "span"), None)
            title = sp.text().strip() if sp else ""
        pre = next((k for k in self.walk(n) if k.tag == "pre"), None)
        self.code(pre, title)

    def code(self, pre, title):
        txt = pre.text().replace(" ", " ").rstrip("\n").expandtabs(4)
        lang = ""
        tl = title.lower()
        if re.search(r"\.cu\b|cuda|c\+\+", tl):
            lang = "C++"
        elif re.search(r"\.py\b|python|triton|pytorch", tl):
            lang = "Python"
        elif re.search(r"shell|bash|\.sh\b|\$", tl):
            lang = "bash"
        opts = []
        if lang:
            opts.append("language=%s" % lang)
        if title:
            opts.append("title={%s}" % esc(title))
        self.w("\\begin{lstlisting}" + ("[%s]" % ",".join(opts) if opts else ""))
        self.w(txt)
        self.w("\\end{lstlisting}"); self.w()

    def table(self, t, inwrap=False):
        rows = []
        head = 0
        for sec in t.kids:
            if sec.tag in ("thead", "tbody", "tfoot"):
                for tr in sec.kids:
                    if tr.tag == "tr":
                        rows.append((sec.tag, tr))
                        if sec.tag == "thead":
                            head += 1
            elif sec.tag == "tr":
                rows.append(("tbody", sec))
        cells = [[c for c in tr.kids if c.tag in ("td", "th")] for _, tr in rows]
        ncol = max(sum(int(c.attrs.get("colspan", 1)) for c in r) for r in cells)
        texts = [[self.para_text(c).replace("\n", " ") for c in r] for r in cells]
        # column spec
        spec = []
        for j in range(ncol):
            col = [r[j] for r in texts if j < len(r) and len(r) == ncol]
            raw = [re.sub(r"[\\${}^_]", "", x) for x in col]
            numeric = all(re.fullmatch(r"[\d.,~\s\-–×÷%+±≈<>≥≤≫≪µ]*[\d.,%]*", x.strip()) or x.strip() in ("–", "—", "") for x in raw[1:] or raw)
            long_ = max((len(x) for x in raw), default=0)
            spec.append(("p" if long_ > 38 else ("r" if numeric and j > 0 else "l"), long_))
        tw = sum(min(l, 70) for k, l in spec if k == "p") or 1
        cols = []
        for k, l in spec:
            if k == "p":
                cols.append(">{\\raggedright\\arraybackslash}p{%.2f\\linewidth}" % (0.9 * min(l, 70) / tw * min(1.0, 0.18 * sum(1 for kk, _ in spec if kk == "p") + 0.2)))
            else:
                cols.append(k)
        self.w("\\begin{tabular}{%s}" % "".join(cols))
        self.w("\\toprule")
        done_head = False
        for (kind, tr), r, ts in zip(rows, cells, texts):
            if kind != "thead" and not done_head and head:
                self.w("\\midrule"); done_head = True
            parts = []
            for c, tx in zip(r, ts):
                cs = int(c.attrs.get("colspan", 1))
                if c.tag == "th":
                    tx = "\\textbf{%s}" % tx
                if cs > 1:
                    tx = "\\multicolumn{%d}{l}{%s}" % (cs, tx)
                parts.append(tx)
            self.w(" & ".join(parts) + " \\\\")
        self.w("\\bottomrule")
        self.w("\\end{tabular}")
        if not inwrap:
            self.w()


def main():
    src, dst = sys.argv[1:3]
    m = re.search(r"ch(\d\d)_", src)
    ch = m.group(1) if m else "00"
    raw = open(src, encoding="utf-8").read()
    p = P()
    p.feed(raw)
    body = None
    def find(n):
        if n.tag == "body":
            return n
        for k in n.kids:
            r = find(k)
            if r:
                return r
    body = find(p.root) or p.root
    cv = Conv(ch)
    cv.blocks(body.kids)
    text = "\n".join(cv.out)
    text = re.sub(r"\n{3,}", "\n\n", text) + "\n"
    def secref(m):
        lab = cv.numlab.get(m.group(2))
        return "%s~\\ref{%s}" % (m.group(1), lab) if lab else m.group(0)
    parts = re.split(r"(\\begin\{lstlisting\}.*?\\end\{lstlisting\})", text, flags=re.S)
    text = "".join(p if i % 2 else re.sub(r"(?<![\\{\w])([Ss]ection)\s+(\d+(?:\.\d+)?)(?![\d.]*[a-z\d]|\.\d|\})", secref, p) for i, p in enumerate(parts))
    open(dst, "w", encoding="utf-8").write("%% Draft written by scripts/html2tex_draft.py from %s; hand-edited afterwards.\n" % src.split("/")[-1] + text)
    sys.stderr.write("dropped local links: %s\n" % sorted(set(report["dropped_links"])))
    for c in report["checks"]:
        sys.stderr.write("CHECK: %s\n" % c)


if __name__ == "__main__":
    main()
