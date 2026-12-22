"""Map the Pandoc Markdown nodes used by the book to its existing print macros.

The web book and EPUB never go through this file. Never write to the source
directory. Unsupported nodes must fail here rather than disappear from print.
"""
import json
import re
import subprocess
from pathlib import Path

ESCAPE = str.maketrans({
    **{ch: "\\" + ch for ch in "%&_#$}{"},
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}", "\u00a0": "~",
})


def literal(text):
    return text.translate(ESCAPE)


def label(name):
    return r"\label{" + name + "}" if name else ""


def inline(nodes):
    return "".join(render(node) for node in nodes)


def body(nodes):
    return "\n\n".join(render(node) for node in nodes)


def env(kind, contents, args=""):
    return "\\begin{" + kind + "}" + args + "\n" + contents + "\n\\end{" + kind + "}"


def table(c, widths=None):
    _, _, cols, head, bodies, foot = c
    widths = widths or [0] * len(cols)
    if len(widths) != len(cols):
        raise ValueError("Table width count differs from column count")
    aligns = {"AlignLeft": "l", "AlignRight": "r", "AlignCenter": "c", "AlignDefault": "l"}
    spec = "".join(r">{\raggedright\arraybackslash}p{%.3f\linewidth}" % (w / 100) if w else aligns[a["t"]]
                   for w, (a, _) in zip(widths, cols))
    rows = [r"\toprule"]
    def append(group):
        for _, cells in group:
            if any((cell[2], cell[3]) != (1, 1) for cell in cells):
                raise ValueError("Use a rectangular pipe table for print")
            rendered = [body(cell[4]).replace("\n", " ") for cell in cells]
            # A leading [A] after a row break would be a TeX spacing option.
            if rendered[0].startswith("["):
                rendered[0] = "{" + rendered[0] + "}"
            rows.append(" & ".join(rendered) + r" \\")
    append(head[1])
    if head[1]:
        rows.append(r"\midrule")
    for _, _, headers, data in bodies:
        append(headers)
        append(data)
    append(foot[1])
    rows.append(r"\bottomrule")
    return env("tablewrap", env("tabular", "\n".join(rows), "{" + spec + "}"))


def div(c):
    (name, classes, attrs), blocks = c
    kind = classes[0]
    attrs = dict(attrs)
    if kind == "lab-source":
        if blocks:
            raise ValueError("lab-source must be empty")
        start, stop = attrs["lines"].split("-")
        url = ("https://github.com/ita9naiwa/modern-gpu-programming/blob/main/"
               + attrs["file"] + "#L" + start + "-L" + stop)
        return r"\href{" + literal(url) + "}{" + literal(attrs["title"]) + "}"
    if kind == "tablewrap":
        if len(blocks) != 1 or blocks[0]["t"] != "Table":
            raise ValueError("Expected one pipe table in tablewrap")
        return table(blocks[0]["c"], [int(w) for w in attrs.get("widths", "").split(",") if w])
    if kind == "quiz":
        # Put every alternative before any feedback so paper readers can
        # cover the discussion and solve the same problem as web readers.
        choices, reasons = [], []
        for block in blocks[1:]:
            (_, types, _), parts = block["c"]
            assert len(parts) == 2 and types[0] in ("quizcorrect", "quizwrong")
            choices.append(r"\item " + render(parts[0]))
            why = body(parts[1:])
            verdict = "Correct" if types[0] == "quizcorrect" else "Incorrect"
            if verdict == "Correct":
                why = re.sub(r"^Correct[.:]\s*", "", why)
            reasons.append(r"\item \textit{" + verdict + ".} " + why)
        prompt = "{" + render(blocks[0]) + "}"
        return (env("quiz", "\n".join(choices), prompt) + "\n"
                + env("discussion", "\n".join(reasons)))
    if kind in ("checkpoint", "revisit"):
        title = "{" + render(blocks[0]) + "}"
        return env("callout", body(blocks[1:]), title + r"\phantomsection" + label(name))
    if kind == "refentry":
        return r"\item " + body(blocks)
    args = ""
    if kind in ("practiceletter", "practice"):
        if kind == "practiceletter":
            args += "{" + literal(attrs["letter"]) + "}"
        args += "{%d}" % int(attrs.get("stars", 1))
    if kind in ("practice", "practiceletter", "practicelabel", "workedexample", "callout"):
        args += "{" + " ".join(render(blocks[0]).splitlines()) + "}"
        blocks = blocks[1:]
    result = env(kind, body(blocks), args + label(name))
    if kind == "practice" and "number" in attrs:
        # The workbook reprints selected exercises. Keep the source number
        # visible without resetting hyperref's unique destination counter.
        return (r"\begingroup\renewcommand{\thepractice}{%d}" % int(attrs["number"])
                + "\n" + result + "\n" + r"\endgroup")
    return result


def render(node):
    t = node["t"]
    c = node.get("c")
    if t == "Str":
        return literal(c)
    if t in ("SoftBreak", "Space", "LineBreak"):
        return {"SoftBreak": "\n", "Space": " ", "LineBreak": r"\\" + "\n"}[t]
    if t in ("Para", "Plain"):
        return inline(c)
    if t in ("Emph", "Strong", "Subscript", "Superscript"):
        cmd = {"Emph": "emph", "Strong": "textbf", "Subscript": "textsubscript", "Superscript": "textsuperscript"}[t]
        return "\\" + cmd + "{" + inline(c) + "}"
    if t == "Code":
        return r"\texttt{" + literal(c[1]) + "}"
    if t == "Math":
        if c[0]["t"] == "InlineMath":
            return "$" + c[1].replace("✓", r"\checkmark") + "$"
        if re.match(r"\\begin\{(?:equation|align)\*?\}", c[1]):
            return c[1]
        return r"\[" + c[1] + r"\]"
    if t == "Span":
        if "br" in c[0][1]:
            return r"\newline "
        return label(c[0][0]) + inline(c[1])
    if t == "Link":
        target = c[2][0]
        # The optional print edition omits the three online walkthroughs.
        for prefix, slug in (("#kr-", "rmsnorm"), ("#km-", "matmul"), ("#kf-", "fa4")):
            if target == "#kernel-" + slug or target.startswith(prefix):
                target = "https://ita9naiwa.github.io/gpu-bible/kernels/" + slug + ".html" + target
                break
        if target.startswith("#"):
            if not c[1]:
                return r"\ref{" + target[1:] + "}"
            link = r"\xref{" + target[1:] + "}{" + inline(c[1]) + "}"
            if "withpage" in c[0][1]:
                link += r" (p.~\pageref{" + target[1:] + "})"
            return link
        return r"\href{" + literal(target) + "}{" + inline(c[1]) + "}"
    if t == "Header":
        level, (name, classes, _), content = c
        if not name and level == 2 and "unnumbered" in classes:
            return r"\medskip\noindent\textbf{" + inline(content) + r"}\par\nopagebreak"
        cmd = ("chapter", "section", "subsection", "subsubsection")[level-1]
        star = "*" if "unnumbered" in classes else ""
        text = inline(content)
        toc = r"\addcontentsline{toc}{section}{" + text + "}" if star and level == 2 else ""
        # With titlesec, a starred heading can inherit the previous section's
        # or listing's PDF destination. Put the anchor on the heading itself.
        anchor = r"\phantomsection " if star and name else ""
        return "\\" + cmd + star + "{" + anchor + text + "}" + label(name) + toc
    if t == "Div":
        return div(c)
    if t == "Figure":
        (name, _, _), caption, blocks = c
        fid = Path(blocks[0]["c"][0]["c"][2][0]).stem
        if name and name != fid:
            raise ValueError("Numbered figures need a matching file stem: " + name)
        cmd = "duallab" if MANIFEST.get(fid, {}).get("type") == "lab" else "dualfigure"
        return "\\" + (cmd if name else "dualfigureunnumbered") + "{" + fid + "}{" + body(caption[1]) + "}"
    if t == "CodeBlock":
        (_, classes, attrs), code = c
        opts = []
        for lang, name in {"cpp": "C++", "python": "Python", "bash": "bash"}.items():
            if lang in classes:
                opts.append("language=" + name)
        # A terminal table can have an unbreakable full-width rule.
        if "text" in classes and re.search(r"(?m)^[=-]{90,}\s*$", code):
            opts.append(r"basicstyle=\ttfamily\fontsize{7}{8.5}\selectfont,basewidth=3.675pt")
        if "title" in dict(attrs):
            opts.append("title={" + literal(dict(attrs)["title"]) + "}")
        listing = env("lstlisting", code, "[" + ",".join(opts) + "]" if opts else "")
        # A short loop and its final store should fit on the same page.
        lines = code.splitlines()
        if ("title" not in dict(attrs) and "full-code" not in classes
                and 1 < len(lines) <= 12 and max(map(len, lines)) <= 128):
            return (r"\bibblockbreak\noindent\begin{minipage}{\linewidth}" + "\n"
                    + listing + "\n" + r"\end{minipage}\bibblockbreak")
        return listing
    if t in ("BulletList", "OrderedList"):
        items = c if t == "BulletList" else c[1]
        return env("itemize" if t == "BulletList" else "enumerate",
                   "\n".join(r"\item " + body(item) for item in items))
    if t == "Table":
        return table(c)
    if t == "BlockQuote":
        return env("quote", body(c))
    raise ValueError("Unsupported print node %s: %s" % (t, str(c)[:100]))


MANIFEST = json.loads((Path(__file__).resolve().parents[1] / "web/manifest.json").read_text())


def generate(sources, targets, reader):
    """One parse for the whole book, then one generated file per top-level heading."""
    root = Path(__file__).resolve().parents[1]
    sources = [str(root / "preface.md"), *sources]
    targets = [str(root / "dist/print/preface.tex"), *targets]
    includes = re.findall(r"(?m)^\\input\{(dist/print/[^}]+)\}", (root / "book.tex").read_text())
    if targets != [str(root / (path + ".tex")) for path in includes]:
        raise ValueError("PDF template inputs must match the Markdown files in reading order")
    raw = subprocess.check_output(["pandoc", "-f", reader, "-t", "json", *sources])
    chapters = []
    for block in json.loads(raw)["blocks"]:
        if block["t"] == "Header" and block["c"][0] == 1:
            chapters.append([])
        if not chapters:
            raise ValueError("The book must start with a level-one heading")
        chapters[-1].append(block)
    if len(chapters) != len(sources):
        raise ValueError("Each Markdown file must contain exactly one chapter heading")
    for chapter, target in zip(chapters, targets):
        path = Path(target)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(body(chapter) + "\n", encoding="utf-8")
