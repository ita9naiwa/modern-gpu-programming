# CONVERTING.md: how one chapter was converted from the HTML book

Historical procedure (all chapters are converted). `SRC` = a checkout of the original English HTML book. Run from the repository root.

Source: the English HTML chapter `chapters/chNN_*.html` of the source book (`SRC`, read-only).
Target: `chapters/chNN.tex` (appendices: `appendices/NAME.tex`). `chapters/ch01.tex` is the finished reference: copy its patterns.

## 0. Rules in one screen

1. Only markup changes. No prose rewrite, no summary, no number change, no dropped example, table, code block, practice problem, solution or reference.
2. Use only the macros and environments of `preamble.tex` (list in section 2). Never define a macro or `\usepackage` in a chapter.
3. One sentence or clause per source line. Real math (`$2^{26}$`, `$\lfloor x\rfloor$` or the Unicode character), `booktabs` tables, `\label`/`\ref`, `\href`.
4. No Hangul. Units as in the source (KiB/MiB/GiB for capacities, SI for rates).
5. Done = `make chapter CH=NN` has 0 errors **and** `python3 scripts/check_preservation.py SRC/chapters/chNN_*.html chapters/chNN.tex` prints `PRESERVATION OK` **and** `make check` has no macro error.
6. Save the check output as an artifact of your row.

## 1. Fast start

```
python3 scripts/tools/html2tex_draft.py SRC/chapters/chNN_xxx.html chapters/chNN.tex   # draft, prints CHECK lines
make chapter CH=NN                                                               # standalone compile
python3 scripts/check_preservation.py SRC/chapters/chNN_xxx.html chapters/chNN.tex
```

`scripts/tools/html2tex_draft.py` knows the vocabulary below and produces a draft that already passes for ch01. It is a starting point:
read the whole `.tex`, fix what looks wrong, and look at the PDF. The first line of a stub is `%% STUB`; **delete that line** (and the sentence below the `\chapter` line) when you replace the stub, because the build treats stubs specially. Keep the `\chapter{...}\label{chNN}` line.

## 2. Element mapping (HTML -> LaTeX)

| HTML | LaTeX |
|---|---|
| `<h1>Chapter NN · Title` | `\chapter{Title}\label{chNN}` (the "Chapter NN ·" prefix is generated) |
| `.hero-meta .badge` x n | no output (retired, T185: no chapter-top metadata line; the chapter opens with `chapterlead`) |
| `p.lead` | `\begin{chapterlead} ... \end{chapterlead}` |
| `.objectives-box` | `\begin{objectives}\textbf{After this chapter you can}\par \begin{itemize}\item ... \end{itemize}\end{objectives}` |
| `<h2 id="x">N. Title` | `\section{Title}\label{chNN:x}` (number is automatic; it must equal N, otherwise use `\section*{N. Title}\addcontentsline{toc}{section}{N. Title}`) |
| `<h3>N.M Title` | `\subsection{Title}\label{chNN:x}`; if the number is not the next automatic one (for example `5.1a`) or absent: `\subsection*{5.1a Title}` with the number kept in the text |
| `<h4>` | `\subsubsection*{Title}` |
| `<p>` | text, blank line between paragraphs |
| `p.mini-note` | `\begin{mininote} ... \end{mininote}` |
| `<strong>`, `<em>` | `\textbf{}`, `\emph{}` |
| `<code>` | `\texttt{}`; escape `\_ \# \% \& \$ \{ \}`; with an exponent: `\texttt{n = }$2^{28}$` |
| `<sup>`, `<sub>`, `10⁹`, a literal `2^26` | `$10^{9}$`, `$2^{26}$`, `$x_{i}$`; Unicode super/subscripts become math |
| `× ÷ µ · – — ≥ ≤ ≈ ⌊ ⌋ ⌈ ⌉ → ★ ① √` | keep the Unicode character (the preamble maps the ones the text font lacks); `$\ge$` etc. is also fine |
| `<a href="#id">section 4</a>` | `section~\ref{chNN:id}` (the number is checked) ; other link text: `\hyperref[chNN:id]{text}` |
| `<a href="chMM_x.html#id">10</a>` | `\xref{chMM:id}{10}` (see 3 for labels that do not exist yet) |
| plain text "chapter M, section K" (no link) | `chapter M, \xref{chMM:label}{section K}`: never `section~\ref{chNN:...}` of this chapter (`make check` rejects it) |
| `<a href="https://...">` | `\href{https://...}{text}` (escape `#` `%` `&` in the URL) |
| `<a href="../labs/x.py">`, `exercises.html#..` (local files) | keep the link text only, as `\texttt{labs/x.py}` if it was code |
| `<ul>`, `<ol>`, `<li>` | `itemize`, `enumerate`, `\item` |
| `div.callout` (all variants: info, tip, warn, danger, deep) + `.callout-title` | `\begin{callout}{Title} ... \end{callout}` (variants do not exist in the print look) |
| a callout titled as a worked example | `\begin{workedexample}{Title} ... \end{workedexample}` (prints "Worked example: Title") |
| `div.code-block` / `div.code-tabs` | `\begin{lstlisting}[language=C++,title={file.cu · header text}] ... \end{lstlisting}`; tabs become consecutive listings; `language` is `C++` (also for `.cu`), `Python`, `bash` or omitted; escape `_ & # %` in the title with a backslash; the body is verbatim (do not escape) |
| `div.table-wrap > table` | `\begin{tablewrap}\begin{tabular}{l r r}\toprule \textbf{H} & ... \\ \midrule ... \\ \bottomrule\end{tabular}\end{tablewrap}`; `r` for numeric columns, `>{\raggedright\arraybackslash}p{0.3\linewidth}` for long text; `\multicolumn` for `colspan` |
| `div.formula` | `\begin{formula} line one \\ line two \end{formula}`; a gap `&nbsp;&nbsp;` between two formulas on one line is `\quad` |
| `<br>` inside a table cell | `\newline` (the cell must be a `p` column); `\\` would end the row (`make check` rejects it) |
| `data-explain` with `<sup>` | the same math as in text (`$10^{9}$`); no HTML tag may stay in a `.tex` file (`make check` rejects it) |
| `<figure>` with `<svg>` or `<img>` | `\dualfigure{chNN-figKK}{caption}` (caption without the leading "Figure N."; the number is automatic) |
| `div.lab-box` (interactive JS lab) | `\duallab{chNN-figKK}{lab title}` (PDF/EPUB get a static image, HTML the live lab) |
| `div.card` with `h3` "Practice N · ★★" | `\begin{practice}{2}{Title} ... \end{practice}` (the argument is the number of stars; N is counted automatically); a card whose own label is "Practice 3" (appendix workbook): `\begin{practiceletter}{3}{2}{Title}` so the printed number is the source's |
| `<details><summary>Show solution</summary>` | `\begin{solution} ... \end{solution}` (inside the `practice`) |
| `div.quiz-box`, `.quiz-q`, `button.quiz-opt` | `\begin{quiz}{Q1. question} \correct{option}{explanation} \incorrect{option}{explanation} ... \end{quiz}` (explanation = `data-explain`) |
| `div.ref-list > a.ref-card` | `\begin{refcards} \refcard{url}{organisation}{title}{description} ... \end{refcards}` |
| `div.grid-2`, `div.card` (not a practice), `div.hub-section` | transparent: write their content as paragraphs |
| quote marks `"x"`, `'` | `“x”`, `’` (typographic characters) |

Not converted, on purpose (the check ignores them): scripts and styles, the sidebar, copy buttons, tab labels, "Show solution", chapter footer slot, the text inside SVG figures and inside `lab-box`.
A heading, paragraph or number that the check reports as missing is a real omission, not a tool problem.

## 3. Figures, labs, labels

* Figure id: `chNN-figKK` (NN chapter, KK two digits, in order of appearance in the chapter: 01, 02, ...). The lab counts as a figure.
* You **only call the macro**. The figures row owns `figures/chNN-figKK.png` (static; a `.pdf` with the same name is used in the PDF if present) and `web/manifest.json` with the HTML alternative:
  `{"ch01-fig03": {"type": "gif", "file": "web/ch01-fig03.gif"}, "ch01-fig04": {"type": "lab", "file": "web/ch01-fig04.html", "height": 1250}}`.
* **The file may not exist yet.** Call `\dualfigure{ch05-fig02}{caption}` anyway. The PDF shows a boxed "Figure ch05-fig02 is pending" and the log gets `PENDING-FIGURE ch05-fig02`.
  `make chapter CH=05` only warns. `make all` (`make pdf|epub|html`) **fails** until `figures/ch05-fig02.png` exists. Never write `\includegraphics` yourself.
* Labels: `chNN` (chapter), `chNN:slug` (sections; slug = the HTML `id`, or a short slug of the title), `chNN-figKK` (figures). Cross-chapter links always use `\xref{chMM:slug}{text}`; the target label is created by chapter MM's own row from its HTML `id`, so use exactly the source `id`.
* While chapter MM is still a stub, a link to it only warns. Once the stub line `%% STUB` is gone, an undefined label is an error.
* Figure references in prose: `Figure~\ref{chNN-figKK}` (prints "Figure 3": the counter is per chapter).

## 4. Checks you run

```
make chapter CH=NN        # standalone compile, dist/standalone/standalone-chNN.pdf; errors: undefined own labels, missing glyphs, LaTeX errors
python3 scripts/check_preservation.py SRC/chapters/chNN_*.html chapters/chNN.tex [--report ART/preservation_chNN.txt]
make check SRC=SRC        # macro parity, self-test, and the preservation of every non-stub chapter
```

`check_preservation.py` exits 1 and lists what is missing: numbers (with source and tex counts), code blocks, headings, and text blocks. It also recomputes `\ref` numbers from the order of `\section`, `\subsection` and figures, so a wrong "section 5" is found.
If the source itself is wrong (a typo, a broken sentence), convert it as is and list it in your artifacts `src_defects.md`.

## 5. What you never touch

`book.tex`, `preamble.tex`, `html/`, `epub/`, `Makefile`, `scripts/`, `figures/`, `web/`, other chapters' files, and SRC (read-only).
Need a macro that does not exist, or a case this document does not cover? Do not invent a private variant: send the scaffold owner or the orchestrator a message (`da inbox send`) or `da ask`, and meanwhile write the smallest standard construct (a plain paragraph) and mark it with a `% TODO macro:` comment.
Chapter rows never run `git push --force`, never rewrite another row's file, and do not change `\usepackage` lines.

## 6. How the three outputs differ (for your information)

* PDF: `tectonic` reads `book.tex` and `preamble.tex`.
* EPUB and HTML: `pandoc` reads `html/pandoc-macros.tex` followed by all chapter files. Environments become `<div class="envname">`; `scripts/pandoc_filter.lua` numbers headings (chapter, `N.`, `N.M`) and figures, resolves `\ref`, makes `solution` a collapsible `<details>` (HTML), adds the code-block title bar, and swaps a figure for its GIF or live lab from `web/manifest.json` (HTML only).
* Supported by both: the commands and environments of `preamble.tex`, `tabular` with `booktabs`, `lstlisting`, `itemize`/`enumerate`, math in `$...$` and `equation`/`align`. Anything else must be added to `preamble.tex`, `html/pandoc-macros.tex` and `scripts/pandoc_filter.lua` together by the scaffold owner (`scripts/check_macros.py` complains when a command is used but not defined).

## Preservation waivers

`scripts/check_preservation.py SRC TEX` reads `waivers/<name>.txt` next to the `.tex` file (`chapters/waivers/ch12.txt`,
`appendices/waivers/exercises.txt`). One line per legitimate UI-only or source-defect difference, at most 10 lines:
`kind | key | reason` with kind `number` (key = the token), `text`, `heading` or `code` (key = start of the reported
item). A waiver that matches nothing is an error. A missing SRC file is a hard error (exit 1). Math is compared
coarsely: Greek letters and math symbols are ignored, `Σ`=`\sum`, `∞`=`\infty`, sub/superscripts count as separate numbers,
`Figure C-N` equals `Figure N`.
