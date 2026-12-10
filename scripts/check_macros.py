#!/usr/bin/env python3
"""check_macros.py -- every command that html/pandoc-macros.tex defines must also exist in preamble.tex,
and every command/environment used in chapters/ and appendices/ must be defined in preamble.tex
or be standard LaTeX from the allowed list below; plus source lints (wrong-chapter \\ref, raw HTML tags,
row break inside a table cell). Exit 1 with a list otherwise."""
import glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda p: open(p, encoding="utf-8").read()
pre = rd(os.path.join(ROOT, "preamble.tex"))
pan = rd(os.path.join(ROOT, "html", "pandoc-macros.tex"))
defcmd = lambda t: set(re.findall(r"\\(?:re)?newcommand\{\\(\w+)\}", t))
defenv = lambda t: {a or b for a, b in re.findall(r"\\(?:re)?newenvironment\{(\w+)\}|\\NewEnviron\{(\w+)\}", t)}
bad = []
for c in defcmd(pan) - defcmd(pre):
    bad.append("pandoc-macros.tex defines \\%s which preamble.tex does not" % c)
ALLOWED_CMDS = set("""chapter section subsection subsubsection label ref hyperref href textbf textit emph texttt textsf
textsuperscript textsubscript item par ensuremath begin end toprule midrule bottomrule cmidrule multicolumn
dualfigure dualfigureunnumbered xref stars correct incorrect refcard textbackslash raggedright arraybackslash linewidth
times div cdot le ge approx leq geq lfloor rfloor lceil rceil sqrt frac text mathrm mathsf mathbf operatorname
max min log sum prod cdots ldots dots to rightarrow left right quad qquad hline lt gt pm ll gg neq
lceil mathit tfrac dfrac binom bigl bigr Bigl Bigr in infty mu alpha beta lambda sigma delta Delta pi theta
textasciitilde textasciicircum addcontentsline underline url footnote textcircled ge ne
ceil floor ln exp sin cos tan mid cdotp bmod pmod ` ' - ; , ! : space ~""".split())
# Standard LaTeX / amsmath / amssymb / array commands (whitelist): greek, operators, relations, arrows, accents,
# spacing, fonts, sizes, breaks.  Anything else must be defined in preamble.tex.
STANDARD = set("""alpha beta gamma epsilon varepsilon zeta eta vartheta iota kappa nu xi rho varrho tau upsilon phi varphi chi psi omega
Gamma Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega ell hbar partial nabla infty emptyset forall exists neg
circ bullet oplus ominus otimes oslash odot cup cap setminus subset subseteq supset supseteq notin ni land lor wedge vee
mapsto leftarrow rightarrow Rightarrow Leftarrow Leftrightarrow leftrightarrow longrightarrow Longrightarrow uparrow downarrow
equiv sim simeq propto cong perp parallel angle checkmark ast star dagger ddagger
arg gcd lcm det dim lim limsup liminf sup inf argmax argmin deg hom ker Pr sinh cosh tanh arcsin arccos arctan
mathbb mathcal mathfrak mathbin mathrel mathop mathord boldsymbol tilde hat bar vec dot ddot widetilde widehat overline
overbrace underbrace overset underset stackrel substack limits nolimits displaystyle textstyle scriptstyle
tiny scriptsize footnotesize small normalsize large Large LARGE huge Huge bfseries itshape mdseries upshape scshape rmfamily sffamily ttfamily
noindent medskip bigskip smallskip newline linebreak newpage pagebreak clearpage vspace hspace vfill hfill centering
thinspace enspace negthinspace setcounter addtocounter stepcounter refstepcounter value arabic roman Roman
textrm textnormal textsc textup textmd textless textgreater textbar textunderscore textellipsis textdegree textmu
textpm texttimes textperthousand textendash textemdash ldots vdots ddots hdots dotsc dotsb dotsm
big Big bigg Bigg biggl biggr Biggl Biggr langle rangle lvert rvert lVert rVert vert Vert
cline noalign phantom hphantom vphantom makebox mbox parbox raisebox rule colorbox textcolor color
nonumber notag tag intertext shortintertext lbrace rbrace backslash""".split())
ALLOWED_CMDS |= STANDARD
ALLOWED_ENVS = set("""document itemize enumerate description tabular lstlisting equation equation* align align* gather gather*
cases matrix pmatrix bmatrix array""".split()) | defenv(pre) | defenv(pan)
for p in sorted(glob.glob(os.path.join(ROOT, "chapters", "*.tex")) + glob.glob(os.path.join(ROOT, "appendices", "*.tex"))):
    t = re.sub(r"(?m)^\s*%.*$", "", rd(p))
    t = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", t, flags=re.S)
    for c in sorted(set(re.findall(r"\\([A-Za-z]+)", t))):
        if c not in ALLOWED_CMDS and c not in defcmd(pre):
            bad.append("%s: command \\%s is not defined in preamble.tex (ask the scaffold owner)" % (os.path.relpath(p, ROOT), c))
    for e in sorted(set(re.findall(r"\\begin\{([^}]+)\}", t))):
        if e not in ALLOWED_ENVS:
            bad.append("%s: environment %s is not defined in preamble.tex" % (os.path.relpath(p, ROOT), e))
# Source lints (independent audit, T167): defects that the build and the preservation check cannot see.
#  * "chapter N ... section~\ref{chM:...}" with N != book.tex chapter position of chM: wrong chapter link;
#    write \xref{chN:label}{section K} instead.
#  * raw HTML tags left in the text (they print literally).
#  * "\\" inside a table row followed by more text: it ends the row; a line break inside a cell is \newline.
book_txt = re.sub(r"(?m)^\s*%.*$", "", rd(os.path.join(ROOT, "book.tex")))
book_chaps = re.findall(r"^\s*\\input\{(chapters/[^}]+)\}", book_txt, re.M)
sem_to_ch, label_to_ch = {}, {}
for idx, rel_ch in enumerate(book_chaps, 1):
    ch_path = os.path.join(ROOT, rel_ch if rel_ch.endswith(".tex") else rel_ch + ".tex")
    if not os.path.exists(ch_path):
        continue
    ch_txt = re.sub(r"(?m)^\s*%.*$", "", rd(ch_path))
    ch_txt = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", ch_txt, flags=re.S)
    m_sem = re.search(r"\\chapter(?:\[[^\]]*\])?\{.*?\}\s*\\label\{(ch\d\d)\}", ch_txt, re.S)
    sem = m_sem.group(1) if m_sem else os.path.splitext(os.path.basename(ch_path))[0]
    sem_to_ch[sem] = idx
    for lb in re.findall(r"\\label\{(ch\d\d(?::[^}]+)?)\}", ch_txt):
        label_to_ch[lb] = idx
def _target_ch(lbl):
    return label_to_ch.get(lbl) or sem_to_ch.get(lbl.split(":")[0])
XREF_A = re.compile(r"(?i)(?<![{\[/\w])(?:chapter\s*0?(\d+)|ch\s+0?(\d+)|ch0?(\d+)(?![:\-_]))\b(?!(?:[^.;&]*?,\s*(?:and|while|whereas)\s))[^.;&]{0,60}?(?:sections?|practice|quick drills?)~\\ref\{(ch\d\d:[^}]+)\}")
XREF_B = re.compile(r"(?i)(?:sections?|practice|quick drills?)~\\ref\{(ch\d\d:[^}]*)\}[^.;&]{0,25}?\b(?:of|in) (?:chapter|ch)\s*0?(\d+)")
XREF_EXT_A = re.compile(r"(?i)(?<![{\[/\w])(?:chapter\s*0?(\d+)|ch\s+0?(\d+)|ch0?(\d+)(?![:\-_]))\b(?!(?:[^{.);&]*?(?:,\s+|\b(?:and|or|while|whereas)\b)))[^{.);&]{0,75}?\\xref\{(ch\d\d(?::[^}]*)?)\}\{((?:[^{}]|\{[^{}]*\})*)\}")
XREF_EXT_B = re.compile(r"(?i)\\xref\{(ch\d\d(?::[^}]*)?)\}\{(?:[^{}]|\{[^{}]*\})*\}[^.;&]{0,20}?\b(?:of|in)\s+(?:chapter\s*0?(\d+)|ch\s*0?(\d+)(?![:\-_]))\b")
XREF_MACRO = re.compile(r"\\xref\{(ch\d\d(?::[^}]*)?)\}\{((?:[^{}]|\{[^{}]*\})*)\}")
HTML_TAG = re.compile(r"</?(?:sup|sub|br|code|em|strong|span|div|p|b|i|a)(?:\s[^>]*)?/?>")
for p in sorted(glob.glob(os.path.join(ROOT, "chapters", "*.tex")) + glob.glob(os.path.join(ROOT, "appendices", "*.tex"))):
    rel = os.path.relpath(p, ROOT); inlst = False
    for i, line in enumerate(rd(p).split("\n"), 1):
        if line.startswith("\\begin{lstlisting"): inlst = True
        if line.startswith("\\end{lstlisting"): inlst = False; continue
        if inlst or line.lstrip().startswith("%"): continue
        t = re.sub(r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}", "", line)
        for m in XREF_A.finditer(t):
            ch_n = int(m.group(1) or m.group(2) or m.group(3))
            tgt_n = _target_ch(m.group(4))
            if tgt_n is not None and ch_n != tgt_n:
                bad.append("%s:%d: 'chapter %d ... \\ref{%s}' links to chapter %d (mismatch); update chapter number or use \\xref" % (rel, i, ch_n, m.group(4), tgt_n))
        for m in XREF_B.finditer(t):
            ch_n = int(m.group(2))
            tgt_n = _target_ch(m.group(1))
            if tgt_n is not None and ch_n != tgt_n:
                bad.append("%s:%d: '\\ref{%s} of chapter %d' links to chapter %d (mismatch); update chapter number or use \\xref" % (rel, i, m.group(1), ch_n, tgt_n))
        for m in XREF_EXT_A.finditer(t):
            ch_n = int(m.group(1) or m.group(2) or m.group(3))
            tgt_n = _target_ch(m.group(4))
            if tgt_n is not None and ch_n != tgt_n:
                bad.append("%s:%d: 'chapter %d ... \\xref{%s}' links to chapter %d (mismatch)" % (rel, i, ch_n, m.group(4), tgt_n))
        for m in XREF_EXT_B.finditer(t):
            ch_n = int(m.group(2) or m.group(3))
            tgt_n = _target_ch(m.group(1))
            if tgt_n is not None and ch_n != tgt_n:
                bad.append("%s:%d: '\\xref{%s} of chapter %d' links to chapter %d (mismatch)" % (rel, i, m.group(1), ch_n, tgt_n))
        for m in XREF_MACRO.finditer(line):
            tgt_n = _target_ch(m.group(1))
            if tgt_n is not None:
                vis = re.sub(r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}", "", m.group(2))
                for mv in re.finditer(r"(?i)\b(?:chapter\s*0?(\d+)|ch\s*0?(\d+)(?![:\-_]))\b", vis):
                    vn = int(mv.group(1) or mv.group(2))
                    if vn != tgt_n:
                        bad.append("%s:%d: '\\xref{%s}{%s}' displays chapter %d but target is in chapter %d" % (rel, i, m.group(1), m.group(2), vn, tgt_n))
        if HTML_TAG.search(t):
            bad.append("%s:%d: raw HTML tag %s" % (rel, i, HTML_TAG.search(t).group(0)))
        if "&" in line and re.search(r"\\\\\s*\S", line.rstrip()[:-2] if line.rstrip().endswith("\\\\") else line):
            bad.append("%s:%d: '\\\\' inside a table row ends the row; use \\newline for a line break in a cell" % (rel, i))
if bad:
    print("\n".join(bad)); sys.exit(1)
print("check_macros: ok")
