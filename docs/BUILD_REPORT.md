# Build report (historical snapshot)

> Snapshot of 2026-12-08 for the 14-chapter edition. The book has since grown to 17 chapters; the current build and check commands are in the top-level `README.md` (`make check` now skips the preservation check when `SRC` is not given). Numbers below are not updated.

Date: 2026-12-08 (revised after review). Built from a clean `git clone`; `make all` exits 0 in about 50 s; `make check SRC=...` exits 0.

## Tools

| tool | version |
|---|---|
| tectonic (XeTeX, no shell-escape) | 0.17.0 |
| pandoc | 3.14 |
| python | 3.10.12 |
| node (`--check`, lab smoke) | 22.23.4 |
| java / epubcheck | OpenJDK 1.8.0_502 / epubcheck 4.2.6 (the last release that runs on Java 8; checks EPUB 3.2 rules) |
| pytest | 493 passed, 3 skipped (`exercises/`) |
| pypdfium2 5.15.2 | page rendering and the off-page text check (outside the repo) |

## Commands

```
make all                                   # PDF + EPUB + HTML; "0 error(s), 0 warning(s)"
python3 scripts/build_all.py check --src ../gpu-programming-bible-en   # macros, self-test, 14 chapters
python3 scripts/check_preservation.py SRC/{cheatsheet,references,exercises}.html appendices/*.tex
python3 scripts/check_figures.py
java -jar epubcheck.jar dist/gpu-engineering-bible.epub
```

## Results

| output | result |
|---|---|
| PDF | 1446 pages (7.5 x 9.25 in); 0 errors, 0 undefined references, 0 missing figures, 0 `Missing character`, 0 hyperref "already defined" warnings, 0 "annotation out of page" warnings; 494 TOC entries |
| text off the page and overlap | 0 of 1446 pages have text outside the page in x or y (`offpage.py`). 0 pages have overlapping glyphs on one line (`overlap2.py`: any two glyphs whose boxes overlap in x and share a line by vertical overlap, so monospace and serif glyphs are compared; ligatures excluded). The cross-cell gap scan (`tight.py`, gap under 1 pt between glyphs of different cells) flags 2 pages: p.672, a false positive inside a displayed formula, and p.449, where "Swizzle<" in the wrapped ch06 TMA-mode table ends 0.22 pt before the next column (no overlap). The older `overlap.py` (same rounded y only) also reports 0 but is weaker. Dashes (`dash.py`): 499 em dashes, 201 en dashes, 2 literal `---` (both in one code listing, p.1102). Renders: `artifacts/pages_tables/` |
| EPUB | epubcheck 4.2.6: 0 fatals, 0 errors, 0 warnings, 0 infos |
| HTML | multi-page: `index.html`, 14 chapter pages, 3 appendix pages (largest: exercises.html 763 KB, ch14.html 429 KB; every page is under 1 MB, enforced by `make check`); 3495 same-page anchors, 442 cross-page anchored links and 523 file/asset references resolve; 17 labs and 14 GIFs present; 18 scripts pass `node --check`; no external font or script URL |
| preservation | `make check`: 14 chapters + cheatsheet + references + exercises, 17 of 17 "PRESERVATION OK" |
| figures | check_figures.py: PASS |
| Hangul | none (grep) |
| pytest | 493 passed, 3 skipped (see README, Differences) |
| `% TODO macro` markers | 0 in chapters/ and appendices/ |

HTML typography (ruling 15), from `html/book.css` (copied to `dist/html/book.css`):

* `h1, h2, h3, h4 { font-family: "Latin Modern Roman", "Latin Modern", ... serif }`, fonts loaded by `@font-face` from `web/fonts/lmroman10-*.woff2` (local files; no CDN).
* `body { font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Helvetica, Arial, sans-serif; font-size: 17px; line-height: 1.8 }`.
* `main.book { max-width: 62rem; margin: 0 auto }`: one wide column.
* Layout: a fixed 18 rem chapter list on the left (collapsible; a button replaces it on screens under 1000 px), the text column to its right.

## What was fixed

* EPUB: pandoc left MathML in `nav.xhtml` without `properties="mathml"` (epubcheck OPF-014). `build_all.py` adds it.
* Inline `\texttt` with long identifiers ran off the page: the preamble allows a break after `_ . / : , = -` and sets `\emergencystretch`.
* Listings: the `literate` option was removed (it leaked into the TOC when a page broke inside a listing); `columns=fixed`.
  Two ch01 log listings with 100-character `=====` lines are set at 6.5 pt (listings cannot break a run of one character).
* Tall tables: `tablewrap` measures the table. If it fits one page after scaling to the text width it stays a scaled box; otherwise it becomes
  a `longtable`, or, when it is also wider than the text, an `xltabular` whose columns are rewritten from the measured natural widths:
  a narrow `l/c/r` column keeps its natural width; a wide `l/c/r` column and any `p` column wider than 8 % of the text width become X
  columns weighted by their width (weight limited to 14 to 20 % of the text width); `\tabcolsep` 2.5 pt, `\scriptsize`.
  Before: 12 pages with rows below the page edge. After: none, and no column runs into the next.
* Line breaking inside long tokens (XeTeX inter-character tokens, see `preamble.tex`): after `_ / : = - . ,` before a letter; in monospace text,
  and in the tables that are broken across pages, also between the break characters `_ / : = - . , ( ) [ ] + * ; < > ' "`, before a digit after
  `_ / : = -`, and (monospace only) between a lower-case and an upper-case letter. Never between two hyphens (so `--` and `---` stay dashes),
  never before a digit after `.` or `,` (`3.14`, `1,024`), and no break after an opening bracket outside monospace text.
* `\theHpractice` added: practice anchors are unique across chapters (151 warnings before, 0 now).
* `practiceletter` environment for "Practice A" and "Practice B" in ch13 (the two `% TODO macro` markers are gone); filter and preservation check know it.
* HTML is now a multi-page book (ruling 16). `make check` also checks the appendices, fails without SRC, and checks every HTML page.

## HTML build and checks

* One pandoc run converts the whole book (shared template, shared Lua filter), then `build_pages` cuts the result at the chapter headings. This is not
  one pandoc run per .tex file: numbering and cross-file references need whole-book state, and cutting the single result keeps section, figure and table
  numbers identical to the PDF's. Cross-page links are rewritten from an id-to-page map.
* Math is MathML (no JavaScript, no network); the sidebar is `<details>` plus `nav.js` (about 0.5 KB), the list can be hidden on wide screens too.
* `make check` fails if a page is missing, a page is over 1.1 MB, any link or asset (file or `#anchor`) is broken, a lab script does not parse
  (`node --check`), a preservation check fails, or SRC is missing.

## Known limits

* DejaVu Sans Mono must be installed on the build host (some symbols come from it); tectonic prints a "may not be reproducible" warning.
* epubcheck 4.2.6, not 5.x (Java 8 only on this host). The XHTML is pandoc output.
* The HTML pages were opened in headless Chromium by the independent audit (below): all 18 pages, 17 labs render with no console error. The
  controls of the labs were not exercised (no clicks), so the interactive behaviour itself is not verified.
* All 1450 pages of the pre-audit PDF were rendered and looked at (independent audit, below); after the fixes, the fixed spots and the
  automatic page checks were rerun, not a second full visual pass.
* A listing line that is one long run of the same character would still run off the page; none remains.
* `Overfull` lines in the log: 17 (13 hbox, 4 vbox; 4 are cells of the wrapped 12-column ch06 TMA-mode table, which end at most 0.2 pt from the next column, no overlap). The page checks above, not this count, are the test.

## Independent audit (T167)

An independent pass over the source, all 1450 rendered PDF pages (contact sheets, zoom on suspects), the EPUB XHTML, and every HTML page
in headless Chromium (screenshots, console, image and iframe loads, fonts), plus a side-by-side read of ch05, ch09 and ch14 against SRC.
Full list with file:line or page, severity and outcome: task artifacts `audit.md`.

| | found | fixed | left |
|---|---|---|---|
| BLOCKING | 7 | 7 | 0 |
| NIT | 33 | 12 | 21 (reason per item in `audit.md`) |

Fixed (all at the pattern level where there was one):

* Raw HTML `<sup>` printed literally in the ch12 quiz (PDF, EPUB, HTML): now `$10^{9}$`. The preservation check reads `data-explain` as
  the markup it is (the page inserts it with `innerHTML`).
* `\\` inside a table cell (a source `<br>`) ended the row: the ch01 spec table and ch14 Tables 10.2/10.3 had cells spilled into the
  wrong columns. Now `\newline`.
* 15 cross references "chapter M, section K" pointed at section K of the current chapter (same printed number, wrong link): now
  `\xref{chMM:...}{section K}`. ch01 (2), ch02, ch03 (2), ch04 (4), ch05 (2), ch08 (3), ch09, ch10, ch11.
* Tables: a short table that would shrink below 80 % now wraps its wide columns (tabularx, same weighting as the tall-and-wide case) when
  that gives larger type; a table of many mid-width columns gets a second try with a lower threshold (0.06 instead of 0.14 of the text
  width). Tables under 6.4 pt effective size: 38 before (smallest 3.2 pt), 0 after (smallest 6.4 pt).
  Latent bug fixed on the way: the column measurement re-expanded the spec on every column, so only the last `l/c/r` column was measured.
* Formula blocks: the source's `&nbsp;&nbsp;` gaps were lost, so separate formulas ran together on one line ("... ⌉ lower bound on ...");
  restored as `\quad` in 19 blocks (ch01, ch02, ch04-ch09, ch12).
* Running heads truncated to one line (long chapter titles wrapped onto two lines on even pages).
* A title stays with what follows: Solution, callout and worked-example titles, and a mininote right after a heading.
  Titles stranded at the page foot: 18 before, 1 after; exercise section openers stranded: 6 before, 0 after.
* Exercises: three cards labelled "Practice 2/3/4" printed a second, different counter number ("Practice 2 · Practice 3 · ..."):
  now `practiceletter` with the source label. ch13: 11 "Measured on B300 / Concept N / ..." lines were glued with no space.
* Look: callout bar is a 0.8 pt hairline (was framed's 3 pt), listings use the natural Latin Modern Mono advance (0.525 em; 0.6 em
  letter-spaced the code), headings ragged right without hyphenation, no dot leaders in the TOC at any level.
* HTML: MathML uses a local Latin Modern Math (`web/fonts/latinmodern-math.woff2`, GUST license): without a math font, math italic
  letters such as alpha were drawn as empty boxes.
* Appendices: one sentence per source line (1888 line splits, whitespace only).
* `make check` gains source lints (`scripts/check_macros.py`): wrong-chapter `\ref`, raw HTML tags, `\\` inside a table row.
  Run on the pre-audit sources they report all 32 instances above.

Left (main ones): figure labels that are small or cross a box edge in some static figures (made by `scripts/make_figures.py` from the source
SVG and GIF key frames with DejaVu Sans, which is wider than the browser font the source was drawn for; text is intact); one subsection followed by a framed callout at a page foot (p.846; `framed` splits on its own); empty
`\textbf{}`/`\texttt{}` that mirror empty tags in SRC.


## HTML edition: labs, palette, cards, sidebar (T180)
* Labs are `<iframe class="lab-frame" data-lab=ID scrolling="no">` with no height attribute or style. The copies of `web/chNN-figKK.html` in `dist/html/web` get a snippet (`build_all.py`, `LAB_AUTOSIZE`) that posts the content height with `postMessage` (ResizeObserver; works from `file://`); `html/nav.js` sets the matching iframe's height. Inlining was rejected: the labs rely on the native `web/book.css` whose global rules would clash with the page's. `scripts/make_figures.py` writes each lab page with its chapter's `<style>` and its sibling labs hidden; `--labs-only` regenerates just those pages.
* Palette: the `:root` variables at the top of `html/book.css` are the native edition's light theme. Callouts get `callout-info|tip|warn|danger|deep` from `html/callout-kinds.json` (`scripts/callout_kinds.py`). No dark mode.
* Figures: HTML shows the native coloured SVG `web/color/<id>.svg` (`scripts/color_svgs.py`); `scripts/color_figures.py` renders the same files with Chromium to `figures/<id>.pdf/.png/.svg` so PDF and EPUB are coloured too (GIF key frames stay inverted grey).
* Sidebar: short titles from `html/short-titles.json` (the native edition's), grouped by Part; a chapter without an entry gets its long title cut at the first `:`/`(`. The main column is a 3-column grid (`minmax(40px,1fr) minmax(0,62rem) minmax(40px,1fr)`), centred beside the sidebar.
* Checks in `make check`: `scripts/check_labs.py` (no fixed-height/scrolling iframe; every lab at 1280 and 390 px: scrollHeight <= clientHeight, no horizontal overflow, last card inside the frame, no console error; needs python playwright + Chromium, `LABCHECK_PY=/path/to/python`), no sidebar entry over 60 characters, the centring rule in `book.css`.

## Carbon C Pass C1: 7-item B300 deepening batch (T173, 2026-12-09)
* **Environment**: NVIDIA B300 SXM6 PC (SM103, 148 SMs, 2.032 GHz max SM clock, 1100 W cap), driver `580.178.04`, CUDA `13.4` (`nvcc 13.4.92`), Nsight Compute `2025.3.1`, Python `3.13.5`, PyTorch `2.13.0+cu130`, Triton `3.7.1` (`~/.local/envs/carbon-b300`).
* **Slurm jobs**: `7247929` (`gpu-bible-t173-py`, COMPLETED 0:0), `7248093` (`gpu-bible-t173-cuda2`, items 1–4 COMPLETED), and `srun` `gpu-bible-t173-ncu5` (item 5 `ch11_ncu_clock_and_stalls_b300` COMPLETED 0:0).
* **Chapters deepened (6 chapters, 7 measured B300 items)**:
  * `ch01`: Occupancy × ILP surface (`6.946 TB/s` at ILP=4, 62.5% occ vs `6.459 TB/s` at ILP=1, 100% occ), P-way divergence (`1.00x`–`26.88x`), and 148-SM wave-quantization staircase (`148 -> 149` CTAs = `1.87x` cliff) — `labs/ch01_littles_law_waves_b300.cu`, `labs/pass_c1_evidence/ch01_littles_law_waves_b300.log`.
  * `ch03`: SM103 `clock64()` dependent latencies (`FFMA`/`IMAD` 23, `SHFL.DOWN` 24, `LDS.128` 35, `mbarrier` 62 cycles/op) and 256 MiB copy-engine comparison (`5669.9`–`5843.7 GB/s`) — `labs/ch03_sass_latency_copy_b300.cu`, `labs/pass_c1_evidence/ch03_sass_latency_copy_b300.log`.
  * `ch06`: Hardware `ncu` SMEM wavefront verification across 10 stride/broadcast modes (`303,104` insts; exact `1x`–`32x` wavefront scaling) — `labs/ch06_tma_wavefronts_b300.cu`, `labs/pass_c1_evidence/ch06_tma_wavefronts_b300.log`.
  * `ch09`: Block-sparse FlexAttention crossover vs. dense SDPA (`1.07x`–`2.20x` at `7.5%`–`24.4%` kept blocks on `N=8192, 16384`) — `labs/ch09_block_sparse_b300.py`, `labs/pass_c1_evidence/ch09_block_sparse_b300.log`.
  * `ch10`: Fwd+Bwd fusion (`1.97x`–`2.37x`), RoPE/SwiGLU/AdaLN chains (`5.91x`/`1.50x`/`20.30x`), 1-pass vs. 2-pass Triton RMSNorm spill crossover (`D=32768`: `476.8` vs `74.3 us`, `6.4x`), and Linear+SiLU epilogue fusion — `labs/ch10_fusion_bwd_epilogue_b300.py`, `labs/pass_c1_evidence/ch10_fusion_bwd_epilogue_b300.log`.
  * `ch11`: Fair FP32 determinism overhead (`+0.6%` single-pass fence vs `+6.0%` 2-kernel tree), PyTorch determinism (`+0.3%` mm, `-37.9%` `index_add_`, `+416.9%` SDPA fwd+bwd), and `ncu` clock-lock distortion (`1.74x` on BF16 GEMM) + stall signatures (`short_scoreboard` `24.93% -> 6.53%` on swizzled transpose) — `labs/ch11_det_overhead_fair_b300.cu`, `labs/ch11_det_pytorch_b300.py`, `labs/ch11_ncu_clock_and_stalls_b300.cu`, `labs/pass_c1_evidence/ch11_*_b300.log`.
* **Verification (Rule 26 TURBO HTML-only)**: All 6 modified chapters rendered cleanly to HTML via Pandoc with 0 visible raw TeX, 0 stray `$`, 0 hero-meta, 0 broken internal anchors, and 0 Rule 28 duplicate math pairs.
