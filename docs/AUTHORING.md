# Authoring notes: practice blocks, figures, editing a chapter

Reference for people who edit chapters or figures. For building and checking the book start with the top-level `README.md`;
where this file and the README differ, the README is current. Commands are run from the repository root.

## Environment

* Linux x86_64, Python 3.8+ (build and checks: standard library only), no root.
* `tectonic` 0.17.0 (musl build for older glibc, `x86_64-unknown-linux-musl`) and `pandoc` 3.14 in `~/.local/bin` or on `PATH`.
  Release binaries: <https://github.com/tectonic-typesetting/tectonic/releases>, <https://github.com/jgm/pandoc/releases>.
* The first `tectonic` run downloads its TeX bundle (about 50 MB) into `~/.cache/tectonic`; later runs are offline.
  There is no shell-escape and no `minted`; code uses `listings`.
* Fonts: TeX Gyre Termes/Heros and Latin Modern come from the tectonic bundle (PDF). The HTML ships Latin Modern as
  `web/fonts/*.woff2` (GUST Font License, text in `web/fonts/GUST-FONT-LICENSE.txt`); no CDN, the HTML works offline.

## Practice blocks, inline drills, solutions

* `practice` / `practiceletter` / `practicelabel` + `solution` are the only environments; there is no separate drill environment.
  A `practice` block that sits in a normal chapter section renders as a compact **Quick Drill** (PDF: left-bar block; HTML:
  card with a thin accent bar, single column). Inside the `Practice problems` section (starred or not, any case) and in the
  appendices it keeps the full-width ruled style and the label "Practice N".
  Context is decided by the nearest preceding `\section`/`\chapter` heading (`preamble.tex` flag `\ifgbe@endsec`; `pandoc_filter.lua` `end_sec`).
* `solution` is a collapsed `<details><summary>Solution</summary>` in HTML and EPUB (no JS; epubcheck 4.2.6 accepts it), and a
  run-in "Solution" list item after the problem in the PDF.
* Numbers: one counter per chapter, in document order, shared by Quick Drills and end problems. Moving a block renumbers the
  blocks it passes. Quote a practice with `\label{chNN:pr-name}` placed right after `\begin{practice}` and `Practice~\ref{chNN:pr-name}`
  (resolved in PDF, HTML and EPUB), not as a typed number.
* `make check` runs `scripts/check_practice.py`: per chapter, practice blocks in the end section / inline / total; fails only
  when a practice block has no `solution`.

## ch05 hierarchy widget and figure

* `web/ch05-hierarchy-lab.html`: click-to-inspect widget for the six (4,8) layouts of Cecka, Figure 3 (own file; the older
  `web/ch05-fig07.html` is a free-form layout playground with a text input, not a preset bar). HTML only; PDF/EPUB show `figures/ch05-hierarchy.pdf/.png`.
* `labs/ch05_hierarchy_oracle.py` writes `labs/ch05_hierarchy_oracle.json` (i -> (m,n) -> nested coordinate -> offset, 6 x 32; cosize per layout).
  `scripts/check_hierarchy.js` asserts that the widget's JS reproduces it (192 cases); `make check` runs both (`--check` fails if the JSON is stale).
* `python3 scripts/make_ch05_hierarchy_fig.py` regenerates the figure from the JSON (deterministic; needs Pillow and reportlab).

## Animated figures for chapters 1-3

`python3 scripts/make_ch0123_gifs.py` regenerates, deterministically (Pillow + DejaVu; every number is computed from the chapter's
own formulas and asserted against the chapter's tables), nine GIFs in `web/` and their key frames `figures/<id>.pdf/.png`:
`ch01-divergence ch01-latency-hiding ch02-thread-index ch02-grid-stride ch02-shfl-reduce ch02-scan-hillis-steele ch02-scan-blelloch
ch03-cp-async ch03-mbarrier` (listed in both manifests). Use them in a chapter with `\dualfigureunnumbered{<id>}{caption}`, as for ch04-gemm-access.

## Layout

```
book.tex            master file (PDF)
preamble.tex        every macro and environment of the PDF target (defined once)
html/               pandoc-macros.tex (pandoc's view of the macros), template.html, book.css
epub/               epub.css, metadata.yaml
chapters/ch01..17.tex, appendices/{cheatsheet,references,exercises}.tex
figures/            chNN-figKK.png (static figures, PDF and EPUB; optional .pdf is preferred in the PDF)
web/                manifest.json (HTML-only alternatives: GIFs, interactive labs), fonts/
scripts/            build_all.py (entry point), pandoc_filter.lua, check_*.py, make_*.py (figures); tools/ = one-off helpers
```

HTML layout (`dist/html/`): `index.html` (title and contents), `chapters/ch01.html` to `ch14.html`, `cheatsheet.html`,
`references.html`, `exercises.html`, plus `book.css`, `nav.js`, `web/` (labs, GIFs, fonts), `figures/`. Each page has a collapsible chapter list
(left; the current chapter shows its sections), previous/next links, and works from `file://`. The book is converted by one pandoc run and then
cut at the chapter headings, so numbers and cross-chapter links equal the PDF's. Math is MathML (no JavaScript, no network).

Look: black ink on white, serif headings, hairline rules, booktabs tables, plain monospace code, hyperlinked contents.
HTML: wide single column, Latin Modern headings, sans-serif body.

## Glyph coverage

`preamble.tex` maps every non-ASCII code point used by the book (text, `\texttt`, `lstlisting`); the
glyphs missing from the text fonts come from the system font DejaVu Sans Mono (needed on the build host).
`\checkmark` works in text and math mode. Check: build a file that uses a glyph and confirm that the
tectonic log has no `Missing character` line (`make pdf` fails on one).

## Install the tools (no root)

1. `tectonic` and `pandoc`: download the release binaries (links above) into `~/.local/bin`; add it to `PATH`.
2. DejaVu Sans Mono (`/usr/share/fonts/truetype/dejavu/`): normally installed with the OS; see Glyph coverage.
3. Optional checks: Java 8+ and `epubcheck` (<https://github.com/w3c/epubcheck/releases>, unzip anywhere:
   `java -jar epubcheck.jar dist/gpu-engineering-bible.epub`), `node` for `node --check` on the lab scripts,
   `pytest` for `exercises/`.

## Edit a chapter

Open `chapters/chNN.tex`. Use only the environments and macros defined in `preamble.tex`. Rules:

* One sentence or clause per source line. Tables use `booktabs` inside `tablewrap`. Code goes in `lstlisting`.
* Inline code is `\texttt{...}`; write `\_` for an underscore (the build allows a line break after it).
  Do not put a very long unbroken line in a listing: listings cannot break a run of one character (`=====`);
  give such a listing a smaller font, e.g. `\begin{lstlisting}[basicstyle=\ttfamily\fontsize{6.5}{8}\selectfont]`.
* Check one chapter: `make chapter CH=NN`, then `python3 scripts/check_preservation.py SRC/chapters/chNN_*.html chapters/chNN.tex`.
* Rebuild everything: `make all`. It must end with `0 error(s)`.

## Animated figures of ch07 to ch10

Ten animated GIFs (`web/*.gif`, HTML edition) with static key frames (`figures/*.pdf/.png`, PDF and EPUB):
`ch07-stage-timeline`, `ch07-persistent-waves`, `ch07-pipelinestate-carry`, `ch08-mcast-masks`, `ch08-tmem-lifecycle`,
`ch09-loop-order`, `ch10-triton-row`, `ch10-compile-guards`; and the GIFs `ch09-fig03` (ping-pong) and `ch09-fig05` (block-sparse loop),
which animate the existing static figures of those ids.
One generator per chapter (`scripts/make_ch07_gifs.py` ... `make_ch10_gifs.py`, shared helpers in `scripts/anim_common.py`; Pillow and the DejaVu fonts only,
no randomness). Every index, mask, byte count and time step is computed from the chapter's own formula and asserted against the numbers printed in the chapter.

Check (environment as above; about 20 s): regenerate into a scratch directory, compare byte for byte with the committed files, then run the figure checker.

    for c in 07 08 09 10; do python3 scripts/make_ch${c}_gifs.py --out-dir /tmp/figs-check; done
    for f in $(cd /tmp/figs-check && ls web/*.gif figures/*.png figures/*.pdf); do cmp /tmp/figs-check/$f $f; done
    python3 scripts/check_figures.py

## Animated figures of ch11 to ch14

Ten animated GIFs (`web/*.gif`, HTML edition) with static key frames (`figures/*.pdf/.png`, PDF and EPUB, three key frames stacked):
`ch11-fp-order`, `ch11-tree-reduce`, `ch12-pp-schedule`, `ch12-continuous-batching`, `ch12-paged-kv`, `ch13-2cta`, `ch13-k4-pipeline`,
`ch13-swizzle`, `ch14-tile-add`, `ch14-load-paths`. Use one with `\dualfigureunnumbered{<id>}{caption}` right under the paragraph that explains the motion.
One generator per chapter (`scripts/make_ch11_gifs.py` ... `make_ch14_gifs.py`, shared helpers in `scripts/gifkit.py`; Pillow and the DejaVu fonts only,
no randomness). Every cell, index, byte count and time step is computed from the chapter's own formula and asserted against the numbers printed in the chapter
(the ch12 1F1B grid is simulated and must equal the 22-slot table of the text).

Check (environment as above; about 15 s): regenerate into a scratch directory, compare byte for byte with the committed files, then run the figure checker.

    for c in 11 12 13 14; do python3 scripts/make_ch${c}_gifs.py --out-dir /tmp/figs-check14; done
    for f in $(cd /tmp/figs-check14 && ls web/*.gif figures/*.png figures/*.pdf); do cmp /tmp/figs-check14/$f $f; done
    python3 scripts/check_figures.py

## Add a figure

1. Put the static image in `figures/chNN-figKK.png` (or `.pdf`; the PDF build prefers it).
2. In the chapter call `\dualfigure{chNN-figKK}{caption}`, or `\dualfigureunnumbered{...}` for a figure with no number,
   or `\duallab{...}` for an interactive lab.
3. For an animated GIF or interactive lab in the HTML edition, put the file in `web/` and add its id to `web/manifest.json`.
4. `python3 scripts/check_figures.py` must pass; `make all` fails on a missing static file.

## Differences from the HTML edition

* (Historical, from the 14-chapter edition.) Two tests in `exercises/test_solutions.py` (lines 180 and 193) read the original HTML book and are skipped here; a third (line 204) is
  skipped because it waits for `exercises.html`. Result: 493 passed, 3 skipped.
* PDF and EPUB show the static figures; the HTML edition shows the animated GIFs and the interactive labs for the same figure ids.
* A lettered practice problem ("Practice A") is written `\begin{practiceletter}{A}{stars}{title}`.
