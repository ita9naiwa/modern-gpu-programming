# Modern GPU Programming (LaTeX edition)

A book on GPU programming for NVIDIA Blackwell (B300 / SM103): CUDA, PTX, CuTe layouts, TMA and mbarrier pipelines, tcgen05 GEMM,
FlashAttention, Triton, profiling, parallelism, MoE and scheduling. 17 chapters and 3 appendices, written once in LaTeX and built
into three outputs: HTML (multi-page, with a searchable visual index, interactive examples, animated figures and labs), PDF and EPUB.

## Build

```
make help     # list targets
make html     # default and fastest: dist/html/index.html (open it from file://, no server needed)
make pdf      # dist/gpu-engineering-bible.pdf
make epub     # dist/gpu-engineering-bible.epub
make all      # all three (about one minute)
make chapter CH=05   # one chapter alone: dist/standalone/standalone-ch05.pdf
make clean    # remove dist/
```

Every build ends with `N error(s), M warning(s)`; the exit code is non-zero if N > 0. All outputs go to `dist/` (git-ignored).

### Tools

* Linux x86_64, Python 3.8+ (the build and checks use only the standard library), `node` (optional: parses the lab scripts).
* **tectonic 0.17.0** and **pandoc 3.14**, on `PATH` or in `~/.local/bin`, no root needed. Download the release binaries
  (tectonic: the `x86_64-unknown-linux-musl` build) from <https://github.com/tectonic-typesetting/tectonic/releases> and
  <https://github.com/jgm/pandoc/releases>. The first tectonic run fetches its TeX bundle (~50 MB) into `~/.cache/tectonic`.
* DejaVu Sans Mono (`/usr/share/fonts/truetype/dejavu/`) for a few glyphs in the PDF.
* `pip install -r requirements.txt` only for regenerating figures (Pillow, reportlab, cairosvg) and for running `exercises/` and CPU labs
  (numpy, pytest); versions are the ones the book was built with.

## Check

```
make check                        # fast, no outside files: source lints, macro parity, practice/solution check,
                                  # ch05 widget vs oracle, preservation self-test, and (if dist/html exists) the HTML link/asset/lab check
make html && make check           # the full set above, including the HTML checks
make check SRC=/path/to/gpu-programming-bible-en   # preservation vs the original HTML book (historical: the deepened chapters now differ, 16 known failures)
make visuals                      # regenerate interactive snapshots with Node and Playwright (see below)
make figures                      # regenerate the animated figures (GIF/PNG are byte-identical; PDFs differ by timestamp) and run scripts/check_figures.py
python3 -m pytest -q exercises    # exercise solutions (CPU)
```

## Labs (CPU vs B300)

`labs/` holds the code behind the chapters. `labs/README.md` has the table: file, chapter, where it runs, command, expected output.
* **CPU labs** (Python, `labs/ch*_cpu.py` and the simulators) run anywhere; the one-line loop at the top of `labs/README.md` runs them all.
* **B300 labs** (`*_b300.cu`, `*_b300.py`, CuTe DSL, Triton) need an NVIDIA B300 with CUDA 13 (`nvcc -arch=sm_103a`) and, for the Python ones,
  `nvidia-cutlass-dsl`, PyTorch and Triton. Measured outputs from the B300 are kept next to them in `labs/*_evidence/`.

## Layout

| path | content |
|---|---|
| `book.tex`, `preamble.tex` | master file; every macro and environment (defined once) |
| `chapters/` | `ch01.tex` to `ch17.tex` |
| `appendices/` | cheatsheet, references, exercises |
| `figures/` | static figures (PNG/PDF/SVG) for PDF and EPUB, `manifest.json` |
| `web/` | HTML-only extras: animated GIFs, interactive labs, fonts, coloured SVGs |
| `html/`, `epub/` | pandoc template, CSS, macros and metadata for the HTML and EPUB builds |
| `labs/` | runnable CPU and B300 code and evidence |
| `exercises/` | problems, solutions and pytest tests |
| `colab/` | Colab notebooks |
| `scripts/` | `build_all.py` (the single build/check entry point; the Makefile calls it), `check_*.py`, `make_*.py` (figure generators), `pandoc_filter.lua`; `scripts/tools/` one-off helpers (HTML-to-TeX draft, blog bundle, diet check, manifest registration) |
| `docs/` | `AUTHORING.md` (practice blocks, figures, editing rules), `CONVERTING.md`, `BUILD_REPORT.md` (historical), `PHASE2-PLAN.md` |

Editing rules and how to add a figure: `docs/AUTHORING.md`. Use only the macros defined in `preamble.tex`; do not add a package in a chapter.

### Interactive examples

Open `dist/html/visuals.html` to browse by question or chapter. The reader runs
offline. Without JavaScript it shows the same examples as the EPUB. Each
original numbered diagram linked to an example remains under **Full diagram**.

* Edit a scene in `web/visuals/cNN-*.js`. The shared drawing helpers, web viewer
  and print renderer use the same geometry. Choose a representative initial
  setting and a zero-based `printStep` for a multi-step diagram.
* Register its title and file in `web/manifest.json`, list the static assets in
  `figures/manifest.json`, and add an unnumbered figure with a standalone caption
  to the chapter. With `full` set, place the original numbered figure immediately
  after it. The visual index uses chapter order.
* For snapshot regeneration only, install Playwright in the Node environment
  and run `npx playwright install chromium` or set `PLAYWRIGHT_CHANNEL=chrome`
  for an installed Chrome. Use `node scripts/render_visuals.cjs c11-rescale`
  for one figure or `make visuals` for all. Keep the PNG and PDF in version
  control. A normal build reads these files directly.
* `make html && make check` verifies links and exercises all control combinations
  with Node. Check legibility at mobile width and in the print snapshot too.
