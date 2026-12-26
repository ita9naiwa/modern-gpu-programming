# Modern GPU Programming

A causal attention head must keep the future out of the first prediction. Run [one complete head](labs/ch01/one_head.py) on two tokens, then change the second token. Both times the first output is `3.13049`. Trace that answer through normalization, a matrix multiplication and a masked weighted average. Then follow each operation into CuTe Python and compare the kernels on an NVIDIA B300.

## Choose a kernel

Each [kernel chapter](kernels/) contains its own text, Python examples, exercises, checks and CuTe implementation. Start with any one of them. You can run all three traces and their `check.py` files with standard Python.

| Chapter | Question | Run from the repository root |
|---|---|---|
| [RMSNorm](kernels/rmsnorm/) | Why does a 4 at the end of the row change the first output? | `python3 kernels/rmsnorm/trace.py` |
| [Matmul](kernels/matmul/) | Where does the first 30 wait for the next 14? | `python3 kernels/matmul/trace.py` |
| [FlashAttention-4](kernels/fa4/) | Can key 130 affect query 129 if we raise its score to 1,000? | `python3 kernels/fa4/trace.py --future 1000` |

Open a chapter in the [web book](https://ita9naiwa.github.io/gpu-bible/#kernel-path) to read the source beside the explanation. **Download chapter** gives you the complete chapter and its code. Unzip it and open `index.html` in that chapter’s folder. Only the optional upstream FA4 files need a connection.

## Look up a concept

The 17 numbered chapters cover individual techniques. Their [labs](labs/README.md#chapter-reference) pair a short Python calculation with a CuTe program and [exercises](exercises/README.md).

For example, where does thread 3 find its third value? Change the distance between successive loads.

```bash
python3 labs/ch02/lab.py
python3 labs/ch02/lab.py --stride 1
```

The thread reads slots `[9, 11, 13, 15]` in the first run and `[12, 13, 14, 15]` in the second. See [Chapter 2](chapters/ch02.md) for the calculation.

The source uses Pandoc Markdown. See [Authoring](docs/AUTHORING.md) for the markup and [Learning design](docs/LEARNING_DESIGN.md) for how to build an example around a real failure.

## Build

Run the build commands from the root of `modern-gpu-programming`.

```
make help     # list targets
make html     # default and fastest: dist/html/index.html (open it from file://, no server needed)
make epub     # dist/gpu-engineering-bible.epub
make all      # HTML and EPUB
make clean    # remove dist/
```

Every build ends with `N error(s), M warning(s)`. The exit code is non-zero if N > 0. All outputs go to `dist/` (git-ignored).

### Tools

* Use Python 3.9 or later and Pandoc 3.x with Lua support. We tested Pandoc 3.9. On macOS, `brew install pandoc` provides the web and EPUB renderer.
* The original print targets remain opt-in and cover the numbered reference chapters. They require Tectonic and DejaVu Sans Mono.
* The build looks in `.local/bin/` in this checkout, `~/.local/bin/` and `PATH`. Only the print build runs a TeX engine.
* For the full web checks, install Node.js, Python Playwright and Chromium. Set `LABCHECK_PY` to your Playwright Python and, if needed, `LABCHECK_CHROMIUM` to your Chromium executable.
* `requirements.txt` lists the extra Python packages used by figure generators, CPU labs and exercise tests.

## Check

```
make check                        # parse Markdown, check print macros, exercises and solutions,
                                  # Chapter 2 widget vs oracle, preservation self-test, and (if dist/html exists) the HTML link/asset/lab check
make html && make check           # the full set above, including the HTML checks
make check SRC=/path/to/gpu-programming-bible-en   # optional comparison with the historical HTML manuscript
make visuals                      # regenerate interactive snapshots with Node and Playwright (see below)
make figures                      # regenerate the animated figures (GIF/PNG are byte-identical; PDFs differ by timestamp) and run scripts/check_figures.py
python3 -m pytest -q exercises    # exercise solutions (CPU)
```

## Layout

| path | content |
|---|---|
| `preface.md` | opening page for print |
| `book.tex`, `preamble.tex` | PDF template, typography and print environments |
| `kernels/` | Independent chapters with their own manuscripts, code, checks and source guides |
| `chapters/` | Reference chapters `ch01.md` to `ch17.md` |
| `appendices/` | `cheatsheet.md`, `references.md`, `exercises.md` |
| `figures/` | static figures (PNG/PDF/SVG) for PDF and EPUB, `manifest.json` |
| `web/` | HTML-only extras: animated GIFs, interactive labs, fonts, coloured SVGs |
| `html/`, `epub/` | Pandoc template, CSS, navigation and metadata for the HTML and EPUB builds |
| `labs/` | 17 chapter guides with Python and CuTe Python programs |
| `exercises/` | problems, solutions and pytest tests |
| `scripts/` | `build_all.py` (the single build/check entry point; the Makefile calls it), `check_*.py`, `make_*.py` (figure generators), `pandoc_filter.lua` for HTML and EPUB, `print_book.py` for print, `scripts/tools/` one-off helpers (HTML-to-TeX draft, blog bundle, diet check, manifest registration) |
| `docs/` | `AUTHORING.md` (practice blocks, figures, editing rules), `CONVERTING.md` |

`dist/print/` contains generated TeX files. Each print build replaces them with a fresh copy from the Markdown manuscript.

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
