#!/usr/bin/env python3
"""check_preservation.py SRC_HTML TEX  -- proof that a chapter .tex keeps everything of its source HTML.

Exit 0 only if, for the source chapter,
  1. every number (digits, thousands commas, decimals, exponents) occurs in the .tex at least as often,
  2. every code block (<pre>) occurs in the .tex as a lstlisting with the same text (whitespace-insensitive),
  3. every heading (h1-h4) occurs in the .tex (numbering restored from \\section order),
  4. every text block (paragraph, list item, table cell, caption, callout title, quiz option and
     explanation, ...) occurs in the .tex (letters and digits only, case-insensitive),
otherwise exit 1 and list what is missing.  \\ref values are computed from \\section/\\subsection/\\dualfigure
order, so a wrong "section N" is also found.  Not compared (documented in CONVERTING.md): scripts, styles, SVG
figures, the interactive lab-box (it lives in web/), UI-only text (copy buttons, tab labels, "Show solution").

  check_preservation.py --self-test    runs the fixture at the bottom of this file
  check_preservation.py SRC TEX --report FILE   also writes the report to FILE
"""
import html as htmlmod
import unicodedata
import re
import sys
from html.parser import HTMLParser

SUPMAP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+"))
NUMRE = re.compile(r"\^-\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*")   # a negative exponent ^-N is one token
SKIP = {"script", "style", "svg", "pre", "aside", "head", "title", "summary", "select", "option", "label", "input", "textarea"}
BLOCK = {"p", "li", "td", "th", "h1", "h2", "h3", "h4", "figcaption", "div", "dt", "dd", "blockquote"}
DEEP = {"li", "td", "th"}
VOID = {"br", "img", "meta", "link", "input", "hr"}


SUPLETTER = {"ᵏ": "k", "ⁿ": "n", "ⁱ": "i", "ᵀ": "T", "ᵃ": "a", "ʲ": "j"}
SUBMAP = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
          "ᵢ": "i", "ⱼ": "j", "ₖ": "k", "ₙ": "n", "ₐ": "a", "ₓ": "x"}
# Greek letters and math symbols: the same name on both sides (source glyph and LaTeX macro)
GREEK = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu",
         "nu", "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega"]
GREEK_CAP = ["Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega"]
MATHSYM = {"in": "∈", "circ": "∘", "cup": "∪", "odot": "⊙", "ell": "ℓ"}
SYMNAME = {}
def _greek(case, n):
    uname = "LAMDA" if n.lower() == "lambda" else n.upper()   # Unicode spells lambda as LAMDA
    return unicodedata.lookup("GREEK %s LETTER %s" % (case, uname))


for n in GREEK:
    SYMNAME[_greek("SMALL", n)] = n
for n in GREEK_CAP:
    SYMNAME[_greek("CAPITAL", n)] = n
for n, ch in MATHSYM.items():
    SYMNAME[ch] = n
SYMNAME["\u2124"] = "Z"   # ℤ in the source is \mathbb{Z} in the .tex
SYMNAME["\u1E7C"] = "V"   # Ṽ in the source is V with a tilde; \tilde{V} in the .tex gives V
TEXSYM = {n: c for c, n in SYMNAME.items() if c != "\u1E7C"}

# Headings renamed on purpose in the .tex (CARBON-CONVENTIONS no-analogy rule): chapter -> {source heading: tex title}.
# A source heading listed here counts as present when the new title is in the .tex.  Add an entry only when the
# section is clearly the same one (same position, same label, same content).
HEADING_RENAMES = {
    "06": {"1. Intuition: a bank with 32 windows":            # \label{ch06:intuition}, still section 1
           "Shared memory bank organization: 32 four-byte banks"},
}


OPNAMES = ["max", "min", "exp", "log", "ln", "sin", "cos", "tan", "sup", "lim", "det", "gcd", "argmax", "argmin"]
SYM = dict(TEXSYM, times="×", div="÷", ge="≥", geq="≥", le="≤", leq="≤", approx="≈", cdot="·",
           to="→", rightarrow="→", pm="±", lfloor="⌊", rfloor="⌋", lceil="⌈", rceil="⌉",
           tilde="", hat="", bar="", textasciicircum="^", sum="Σ", Sigma="Σ", infty="∞", **{o: o for o in OPNAMES})


def sup_unicode(s):
    s = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + "".join(SUPMAP[c] for c in m.group(0)), s)
    s = re.sub("[ᵏⁿⁱᵀᵃʲ]", lambda m: "^" + SUPLETTER[m.group(0)], s)
    return re.sub("[" + "".join(SUBMAP) + "]+", lambda m: "_" + "".join(SUBMAP[c] for c in m.group(0)), s)   # run of subscripts: one token


class Src(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []        # (tag, cls, skip, buf, pre_buf)
        self.blocks = []       # (plain, marked, tag)
        self.headings = []
        self.code = []
        self.skip_depth = 0
        self.sup = 0
        self.in_pre = None

    def _skipping(self):
        return any(f[2] for f in self.stack)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = (a.get("class") or "").split()
        # hero-meta: the chapter-top metadata line, retired from the LaTeX edition (T185), so it is not preserved
        skip = tag in SKIP or "lab-box" in cls or "tab-bar" in cls or "copy-btn" in cls or "sidebar" in cls or "hero-meta" in cls \
            or (tag == "button" and "quiz-opt" not in cls) or a.get("id") == "chapter-footer-slot"
        if tag == "pre":
            self.in_pre = []
        if tag == "sup":
            self.sup += 1
        if tag in VOID:
            return
        if tag in BLOCK and not skip:
            # a nested block (list in a callout, paragraph in a div): the parent's text so far is its own block,
            # so the text before and after the list is compared separately
            for f in reversed(self.stack):
                if f[0] in BLOCK or (f[0] == "button" and "quiz-opt" in f[1]):
                    if f[3] and not any(x[2] for x in self.stack):
                        self.add_block(f[3], f[0], tag_is_heading=f[0] in ("h1", "h2", "h3", "h4"))
                        f[3] = []
                    break
        self.stack.append([tag, cls, skip, [], a])
        if "quiz-opt" in cls and a.get("data-explain"):
            # the page inserts data-explain with innerHTML: it is markup (<sup>9</sup> is a superscript), not text;
            # a tag starts with a letter ("Swizzle<2,4,3>" stays text)
            parts = re.split(r"<sup>(.*?)</sup>", a["data-explain"], flags=re.S)
            self.add_block([(re.sub(r"</?[A-Za-z][^>]*>", "", x), k % 2 == 1) for k, x in enumerate(parts) if x], "div")

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                break
        else:
            return
        while len(self.stack) > i:
            f = self.stack.pop()
            t = f[0]
            if t == "pre":
                self.code.append("".join(self.in_pre or []))
                self.in_pre = None
            if t == "sup":
                self.sup -= 1
            if t in BLOCK or (t == "button" and "quiz-opt" in f[1]):
                if not any(x[2] for x in self.stack) and not f[2]:
                    self.add_block(f[3], t, tag_is_heading=t in ("h1", "h2", "h3", "h4"))

    def add_block(self, buf, tag, tag_is_heading=False):
        if isinstance(buf, str):
            buf = [(buf, False)]
        plain = "".join(b[0] for b in buf)
        marked = "".join(("^" + b[0]) if b[1] else b[0] for b in buf)
        plain = htmlmod.unescape(plain)
        if not re.search(r"\w", plain):
            return
        self.blocks.append((plain, sup_unicode(marked), tag))
        if tag_is_heading:
            self.headings.append(plain)

    def handle_data(self, d):
        if self.in_pre is not None:
            self.in_pre.append(d)
        if self._skipping():
            return
        piece = (d, self.sup > 0)
        # text goes to the nearest block frame only (nested blocks are checked on their own)
        for f in reversed(self.stack):
            if f[0] in BLOCK or (f[0] == "button" and "quiz-opt" in f[1]):
                f[3].append(piece)
                break


def norm_letters(s):
    s = s.replace("\u00a0", " ")
    s = sup_unicode(s).replace("\u1d40", "T")
    s = "".join(str(unicodedata.numeric(c)).rstrip("0").rstrip(".") if "\u2460" <= c <= "\u2473" else c for c in s)  # circled digits
    # coarse math: Greek letters and math symbols (source glyph vs \alpha / \sum / \varepsilon ...) are ignored on
    # both sides; only the letters and digits around them are compared.  Z (blackboard) and V (tilde) stay letters.
    s = s.replace("\u03a3", "sum").replace("\u2211", "sum").replace("\u221e", "inf")   # Σ and ∞ read as the words sum / inf
    s = "".join(SYMNAME[c] if c in ("\u2124", "\u1E7C") else "" if (c in SYMNAME or "\u0370" <= c <= "\u03ff"
                or "\u1f00" <= c <= "\u1fff" or "\u2100" <= c <= "\u214f") else c for c in s)
    return "".join(c.lower() for c in s if c.isalnum())


def norm_ws(s):
    return re.sub(r"\s+", " ", s.replace("\u00a0", " ")).strip()


# ---------------------------------------------------------------- tex side
def brace_arg(t, i):
    """t[i] must be '{': return (content, index after the closing brace)"""
    d = 0
    j = i
    while j < len(t):
        c = t[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
            if d == 0:
                return t[i + 1:j], j + 1
        j += 1
    return t[i + 1:], len(t)


def skip_ws(t, i):
    while i < len(t) and t[i] in " \t\n":
        i += 1
    return i


def heading_text(title):
    """\\xref{label}{text} inside a heading title: keep the text"""
    return re.sub(r"\\xref\{[^}]*\}\{([^}]*)\}", r"\1", title)


def strip_comments(t):
    """drop % comments but keep lstlisting bodies untouched"""
    parts = re.split(r"(\\begin\{lstlisting\}.*?\\end\{lstlisting\})", t, flags=re.S)
    return "".join(p if i % 2 else re.sub(r"(?<!\\)%.*", "", p) for i, p in enumerate(parts))


def tex_listings(t):
    out = []
    for m in re.finditer(r"\\begin\{lstlisting\}(?:\[(?:[^\]{}]|\{[^}]*\})*\])?\n?(.*?)\\end\{lstlisting\}", t, re.S):
        out.append(m.group(1))
    return out


def strip_links(t):
    """\\xref{label}{text} and \\hyperref[label]{text} become text; \\ref{label} becomes a placeholder.
    Done before the walk, so references inside any argument (titles, captions, refcards, callouts) resolve."""
    out, i = [], 0
    while True:
        m = re.compile(r"\\(xref|hyperref)(\[[^\]]*\])?\{").search(t, i)
        if not m:
            out.append(t[i:])
            break
        out.append(t[i:m.start()])
        if m.group(1) == "xref":
            _, j = brace_arg(t, m.end() - 1)
            text, j = brace_arg(t, skip_ws(t, j))
        else:
            j = m.end() - 1
            text, j = brace_arg(t, j)
        out.append(text)
        i = j
    t = "".join(out)
    # inside math, an unbraced subscript $x_i$ / $\\log_2 N$ means x_{i} / log_{2}
    parts = re.split(r"(\\begin\{lstlisting\}.*?\\end\{lstlisting\})", t, flags=re.S)
    for i in range(0, len(parts), 2):   # prose only: listings are verbatim
        parts[i] = re.sub(r"(?<!\\)\$([^$]*)\$", lambda m: "$" + re.sub(r"_(\w)", r"_{\1}", m.group(1)) + "$", parts[i])
    t = "".join(parts)
    # \texttt{0101}$_{2}$ (base subscript after a code span) reads as one token, like 0101₂ in the source
    t = re.sub(r"\\(texttt|textbf|textit)\{([^{}]*)\}\$_\{(\w+)\}\$", lambda m: "\\%s{%s_{%s}}" % m.groups(), t)
    return re.sub(r"\\ref\{([^{}]*)\}", lambda m: "\x01REF{%s}\x01" % m.group(1), t)


def expand(t, chap_no=None):
    """tex -> plain text with numbers of sections, figures and practices, \\ref resolved"""
    t = strip_links(strip_comments(t))
    t = re.sub(r"\\begin\{lstlisting\}(\[(?:[^\]{}]|\{[^}]*\})*\])?.*?\\end\{lstlisting\}",
               lambda m: " " + (re.search(r"title=\{([^}]*)\}", m.group(1) or "") or [None, ""])[1] + " ", t, flags=re.S)
    labels = {}
    sec = sub = fig = prac = 0
    out = []
    i = 0
    n = len(t)
    pending_label_target = None
    chap_label = None
    while i < n:
        m = re.compile(r"\\([A-Za-z]+)(\*?)").search(t, i)
        if not m:
            out.append(t[i:])
            break
        out.append(t[i:m.start()])
        name, star = m.group(1), m.group(2)
        j = m.end()
        if name in ("chapter", "section", "subsection", "subsubsection"):
            j2 = skip_ws(t, j)
            if j2 < n and t[j2] == "[":
                j2 = t.index("]", j2) + 1
            if j2 < n and t[j2] == "{":
                title, j = brace_arg(t, j2)
                title = heading_text(title)
                if name == "chapter":
                    sec = sub = fig = prac = 0
                    num = chap_no
                    lm = re.match(r"\s*\\label\{ch(\d\d)\}", t[j:])
                    if lm:
                        num = lm.group(1)
                    out.append("Chapter %s · %s " % (num or "", title))
                    pending_label_target = num or ""
                elif name == "section" and not star:
                    sec += 1; sub = 0
                    out.append("%d. %s " % (sec, title)); pending_label_target = str(sec)
                elif name == "subsection" and not star:
                    sub += 1
                    out.append("%d.%d %s " % (sec, sub, title)); pending_label_target = "%d.%d" % (sec, sub)
                else:
                    out.append(title + " "); pending_label_target = None
                i = j
                continue
        elif name == "label":
            j2 = skip_ws(t, j)
            lab, j = brace_arg(t, j2)
            if pending_label_target is not None:
                labels.setdefault(lab, pending_label_target)
            i = j
            continue
        elif name == "dualfigureunnumbered":
            j2 = skip_ws(t, j); fid, j = brace_arg(t, j2)
            j2 = skip_ws(t, j); cap, j = brace_arg(t, j2)
            out.append("%s " % cap)
            i = j
            continue
        elif name in ("dualfigure", "duallab"):
            j2 = skip_ws(t, j); fid, j = brace_arg(t, j2)
            j2 = skip_ws(t, j); cap, j = brace_arg(t, j2)
            fig += 1
            labels[fid] = str(fig)
            out.append("Figure %d. %s%s " % (fig, cap, " (static view of the default state; the interactive version is in the HTML edition)" if name == "duallab" else ""))
            i = j
            continue
        elif name == "begin":
            j2 = skip_ws(t, j); env, j = brace_arg(t, j2)
            if env == "practice":
                j2 = skip_ws(t, j); k, j = brace_arg(t, j2)
                j2 = skip_ws(t, j); title, j = brace_arg(t, j2)
                prac += 1
                out.append("Practice %d · %s %s " % (prac, "★" * int(k or 1), title))
                pending_label_target = str(prac)
            elif env == "practicelabel":
                j2 = skip_ws(t, j); title, j = brace_arg(t, j2)
                out.append("%s " % title)
                pending_label_target = None
            elif env == "practiceletter":
                j2 = skip_ws(t, j); letter, j = brace_arg(t, j2)
                j2 = skip_ws(t, j); k, j = brace_arg(t, j2)
                j2 = skip_ws(t, j); title, j = brace_arg(t, j2)
                out.append("Practice %s · %s %s " % (letter, "★" * int(k or 1), title))
                pending_label_target = None
            elif env in ("tabular", "tabularx"):
                j2 = skip_ws(t, j)
                if j2 < n and t[j2] == "{":
                    _, j = brace_arg(t, j2)
            elif env in ("callout", "workedexample", "quiz"):
                j2 = skip_ws(t, j)
                if j2 < n and t[j2] == "{":
                    title, j = brace_arg(t, j2)
                    out.append((("Worked example: " if env == "workedexample" else "") + title) + " ")
            i = j
            continue
        elif name in ("xref",):
            j2 = skip_ws(t, j); _, j = brace_arg(t, j2)
            i = j
            continue
        elif name == "hyperref":
            j2 = skip_ws(t, j)
            if t[j2] == "[":
                j2 = t.index("]", j2) + 1
            i = j2
            continue
        elif name == "href":
            j2 = skip_ws(t, j); _, j = brace_arg(t, j2)
            i = j
            continue
        elif name in ("includegraphics", "addcontentsline"):
            j2 = skip_ws(t, j)
            while j2 < n and t[j2] in "[{":
                if t[j2] == "[":
                    j2 = t.index("]", j2) + 1
                else:
                    _, j2 = brace_arg(t, j2)
            i = j2
            continue
        elif name == "refcard":
            args = []
            for _ in range(4):
                j2 = skip_ws(t, j); a, j = brace_arg(t, j2); args.append(a)
            args = [re.sub(r"\\ref\{([^}]*)\}", lambda m: "\x01REF{%s}\x01" % m.group(1), a) for a in args]
            out.append(" ".join(args[1:]) + " ")
            i = j
            continue
        elif name == "ref":
            j2 = skip_ws(t, j); lab, j = brace_arg(t, j2)
            out.append("\x01REF{%s}\x01" % lab)
            i = j
            continue
        # any other command: keep its arguments (text), drop its name
        sym = SYM
        out.append(sym.get(name, "^" if name == "textsuperscript" else "_" if name == "textsubscript" else " "))
        i = j
    s = "".join(out)
    s = re.sub(r"\x01REF\{([^}]*)\}\x01", lambda m: labels.get(m.group(1), "??"), s)
    s = re.sub(r"\\([&%$#_{}])", r"\1", s)
    s = s.replace("\\\\", " ").replace("~", " ").replace("\\,", " ").replace("\\ ", " ")
    s = re.sub(r"\^\{([^}]*)\}", r"^\1", s)
    s = re.sub(r"_\{([^}]*)\}", r"_\1", s)
    s = re.sub(r"\\([A-Za-z]+)\*?", lambda m: SYM.get(m.group(1), " "), s)   # commands left inside titles
    s = s.replace("$", "").replace("{", " ").replace("}", " ").replace("&", " ")
    return s


def numbers(s):
    from collections import Counter
    # coarse: exponents and subscripts count as numbers of their own; the sign of an exponent is kept (10^-6 != 10^6),
    # so 10⁻⁶, $10^{-6}$, e^{3−3} and 0101₂ / \texttt{0101}$_{2}$ give the same tokens on both sides
    s = sup_unicode(s).replace("\u2212", "-")
    s = re.sub(r"\^\{([^{}]*)\}", r"^\1", s)           # literal e^{-2.7} in the source
    s = re.sub(r"\^[\s{}]*-", "^-", s)                  # \textasciicircum{}-1
    s = re.sub(r"_|\^(?!-)", " ", s)                      # other markers and plain minus signs are ignored
    return Counter(NUMRE.findall(s))


def check(src_html, tex_text, chap_no=None):
    p = Src()
    p.feed(src_html)
    p.close()
    prose_diet = any(l.lstrip().startswith("% PROSE-DIET") for l in tex_text.splitlines()[:5])
    if chap_no:
        for k, (plain, marked, tag) in enumerate(p.blocks):
            fig = lambda x: re.sub(r"Figure %d-(\d+)" % int(chap_no), r"Figure \1", x)   # 'Figure C-N' equals 'Figure N'
            p.blocks[k] = (fig(plain), fig(marked), tag)
    text = expand(tex_text, chap_no)
    tex_norm = norm_letters(text)
    missing = {"numbers": [], "code blocks": [], "headings": [], "text blocks": []}
    # numbers
    src_nums = numbers(" ".join(b[1] for b in p.blocks))
    tex_nums = numbers(text)
    for k, c in sorted(src_nums.items()):
        # Under % PROSE-DIET (CARBON-CONVENTIONS rules 19-20), duplicate prose mentions (e.g. "32 cooks",
        # duplicate A6000 disclaimers, redundant arithmetic restatements) are cut while every distinct number,
        # table, worked example, solution, code block, and heading stays intact (verified by check_diet.py).
        need = 1 if prose_diet else c
        if tex_nums.get(k, 0) < need:
            missing["numbers"].append("%s (source %d x, tex %d x)" % (k, c, tex_nums.get(k, 0)))
    # code
    tex_code = {norm_ws(c) for c in tex_listings(strip_comments(tex_text))}
    for c in p.code:
        if norm_ws(c) and norm_ws(c) not in tex_code:
            missing["code blocks"].append(norm_ws(c)[:100])
    # headings (under % PROSE-DIET + inline-drills rule 25, moving single-concept practices changes their
    # running number while keeping stars + title intact)
    tex_prac_titles = {norm_letters("★" * int(k or 1) + " " + heading_text(t))
                       for k, t in re.findall(r"\\begin\{practice\}\{([^}]*)\}\{([^}]*)\}", strip_comments(tex_text))}
    for h in p.headings:
        if norm_letters(h) not in tex_norm:
            mp = re.match(r"^Practice\s+\d+\s*·\s*(★+\s+.*)$", h) if prose_diet else None
            if mp and norm_letters(mp.group(1)) in tex_prac_titles:
                continue
            new = HEADING_RENAMES.get(chap_no, {}).get(h)
            if new and norm_letters(new) in tex_norm:
                continue
            missing["headings"].append(h)
    # text blocks (CARBON-CONVENTIONS rule 19 replaces verbatim prose preservation for % PROSE-DIET chapters;
    # numbers, code blocks, and headings remain enforced here, and scripts/check_diet.py checks environments/labels)
    if not prose_diet:
        seen = set()
        for plain, _, tag in p.blocks:
            n = norm_letters(plain)
            if n and n not in seen:
                seen.add(n)
                if n not in tex_norm:
                    missing["text blocks"].append(norm_ws(plain)[:140])
    return missing, p


def report(missing, p):
    lines = []
    ok = True
    for k, v in missing.items():
        if v:
            ok = False
            lines.append("MISSING %s (%d):" % (k, len(v)))
            lines += ["  - " + x for x in v[:60]]
            if len(v) > 60:
                lines.append("  ... %d more" % (len(v) - 60))
    lines.append("source: %d text blocks, %d headings, %d code blocks, %d distinct numbers"
                 % (len(p.blocks), len(p.headings), len(p.code), len(numbers(" ".join(b[1] for b in p.blocks)))))
    lines.append("PRESERVATION " + ("OK" if ok else "FAILED"))
    return ok, "\n".join(lines)


FIX_HTML = """<html><body><h1>Chapter 07 · Tiny</h1>
<h2 id="a">1. First</h2><p>Takes 2<sup>26</sup> bytes, i.e. 67,108,864 B at 6.5 TB/s, see <a href="#b">section 2</a>, eps 10<sup>−6</sup>.</p>
<h2 id="b">2. Second</h2><div class="code-block"><pre><code>int x = 1;   // 42
</code></pre></div>
<table><tr><th>k</th><td>3.14</td></tr></table>
<figure><figcaption><strong>Figure 1.</strong> A cap.</figcaption></figure></body></html>"""
FIX_TEX = r"""\chapter{Tiny}\label{ch07}
\section{First}\label{ch07:a}
Takes $2^{26}$ bytes, i.e. 67,108,864 B at 6.5 TB/s, see section~\ref{ch07:b}, eps $10^{-6}$.
\section{Second}\label{ch07:b}
\begin{lstlisting}[language=C++]
int x = 1;   // 42
\end{lstlisting}
\begin{tabular}{ll}\toprule k & 3.14 \\\bottomrule\end{tabular}
\dualfigure{ch07-fig01}{A cap.}
"""


def self_test():
    ok, _ = report(*check(FIX_HTML, FIX_TEX))
    assert ok, "fixture must pass"
    bad = {
        "exponent sign flipped": FIX_TEX.replace("10^{-6}", "10^{6}"),
        "number": FIX_TEX.replace("67,108,864", "67108864"),
        "exponent": FIX_TEX.replace("2^{26}", "2^{25}"),
        "code": FIX_TEX.replace("int x = 1;", "int x = 2;"),
        "heading": FIX_TEX.replace("\\section{Second}", "\\section{Third}"),
        "wrong ref": FIX_TEX.replace("section~\\ref{ch07:b}", "section~\\ref{ch07:a}"),
        "dropped paragraph": FIX_TEX.replace("see section~\\ref{ch07:b}, eps $10^{-6}$.", ""),
    }
    for name, tex in bad.items():
        ok, _ = report(*check(FIX_HTML, tex))
        assert not ok, "fixture with a broken %s must fail" % name
    diet_ok = "% PROSE-DIET\n" + FIX_TEX.replace("Takes $2^{26}$ bytes, i.e. 67,108,864 B at 6.5 TB/s, see section~\\ref{ch07:b}, eps $10^{-6}$.",
                                                 "$2^{26}$ = 67,108,864 B at 6.5 TB/s (section~\\ref{ch07:b}), $\\varepsilon = 10^{-6}$.")
    assert report(*check(FIX_HTML, diet_ok))[0], "PROSE-DIET fixture keeping numbers/code/headings must pass"
    assert not report(*check(FIX_HTML, diet_ok.replace("6.5", "7.5")))[0], "PROSE-DIET fixture losing a number must fail"
    assert not report(*check(FIX_HTML, diet_ok.replace("int x = 1;", "int x = 2;")))[0], "PROSE-DIET fixture changing code must fail"
    print("check_preservation self-test: ok (1 passing fixture, %d failing fixtures detected)" % len(bad))


WAIVER_MAX = 10
KINDS = {"number": "numbers", "text": "text blocks", "heading": "headings", "code": "code blocks"}


def load_waivers(path):
    """chapters/waivers/chNN.txt: one waiver per line, 'kind | key | reason'; '#' lines and blank lines ignored.
    kind: number (key = the token, e.g. 1.1), text / heading / code (key = start of the reported item).
    At most WAIVER_MAX lines; a reason is required."""
    import os
    if not os.path.isfile(path):
        return [], []
    ws, errs = [], []
    for k, line in enumerate(open(path, encoding="utf-8").read().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [x.strip() for x in line.split("|", 2)]
        if len(parts) != 3 or parts[0] not in KINDS or not parts[1] or not parts[2]:
            errs.append("%s:%d: waiver must be 'kind | key | reason' with kind in %s" % (path, k, "/".join(KINDS)))
        else:
            ws.append((parts[0], parts[1], parts[2]))
    if len(ws) > WAIVER_MAX:
        errs.append("%s: %d waivers, at most %d allowed per chapter" % (path, len(ws), WAIVER_MAX))
    return ws, errs


def apply_waivers(missing, waivers):
    """remove waived items from `missing`; returns (waived lines, unused waivers)"""
    used, waived = set(), []
    for n, (kind, key, reason) in enumerate(waivers):
        lst = missing[KINDS[kind]]
        for it in list(lst):
            hit = it.split(" (source")[0] == key if kind == "number" else norm_ws(it).startswith(key)
            if hit:
                lst.remove(it)
                used.add(n)
                waived.append("WAIVED %s: %s -- %s" % (kind, it[:100], reason))
    return waived, [w for n, w in enumerate(waivers) if n not in used]


def main(argv):
    if "--self-test" in argv:
        self_test()
        return 0
    if len(argv) < 3:
        print(__doc__)
        return 2
    src, tex = argv[1], argv[2]
    import os
    if not os.path.isfile(src):
        print("ERROR: source chapter file is missing: %s -- the preservation check cannot run without it "
              "(check the SRC path / that the source tree is checked out)" % src)
        return 1
    if not os.path.isfile(tex):
        print("ERROR: .tex file is missing: %s" % tex)
        return 1
    tex_text = open(tex, encoding="utf-8").read()
    base = os.path.splitext(os.path.basename(tex))[0]
    lm = re.search(r"\\chapter(?:\[[^\]]*\])?\{.*?\}\s*\\label\{ch(\d\d)\}", tex_text, re.S)
    m = lm or re.search(r"ch(\d\d)", base)
    sem_base = ("ch" + lm.group(1)) if lm else base
    waivers_dir = os.path.join(os.path.dirname(os.path.abspath(tex)), "waivers")
    waiver_path = os.path.join(waivers_dir, sem_base + ".txt")
    if not os.path.isfile(waiver_path):
        waiver_path = os.path.join(waivers_dir, base + ".txt")
    waivers, werrs = load_waivers(waiver_path)
    missing, p = check(open(src, encoding="utf-8").read(), tex_text, m.group(1) if m else None)
    waived, unused = apply_waivers(missing, waivers)
    ok, text = report(missing, p)
    extra = list(werrs) + ["UNUSED waiver (nothing matches, delete it): %s | %s" % (w[0], w[1]) for w in unused]
    if extra:
        ok = False
        text = "\n".join(extra) + "\n" + text.replace("PRESERVATION OK", "PRESERVATION FAILED")
    if waived:
        text = "\n".join(waived) + "\n" + text
    print(text)
    if "--report" in argv:
        open(argv[argv.index("--report") + 1], "w").write(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
