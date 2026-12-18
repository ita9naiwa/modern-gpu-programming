# Modern GPU Programming

Two kernels multiply the same matrices. One warp reads 32 values of A from 32 sectors. After we swap the thread indices, the warp gets what it needs from one sector. Which values do the lanes now share? Start with a single thread and trace the address it reads. By Chapter 7 you can predict the memory requests of the whole warp. Later we follow the same data through an attention layer and across GPUs.

The 17 chapters and three appendices are written in [Pandoc Markdown](https://pandoc.org/MANUAL.html#pandocs-markdown).
[Chapter 1](chapters/ch01.md) shows the source format. See [Authoring](docs/AUTHORING.md) for links, exercises and figures.
One manuscript builds the offline web book, EPUB and print PDF.

## Run the labs

Start with [the 17 chapter guides](labs/README.md). Each pairs an exercise with a standalone Python trace and a CuTe Python kernel. Run from the repository root.

```bash
python3 labs/ch02/lab.py
python3 labs/ch02/lab.py --stride 1
```

Why does thread 3 start at slot 9 in one layout and slot 12 in the other? Check the [complement calculation](labs/ch02/lab.py), then try the [exercises](exercises/problems/ex02_cute_layout.md). On a B300 with the [GPU setup](labs/README.md#gpu-setup), run `python3 labs/ch02/cute.py`.

## Build

Run the build commands from the root of `modern-gpu-programming`.

```
make help     # list targets
make html     # default and fastest: dist/html/index.html (open it from file://, no server needed)
make pdf      # dist/gpu-engineering-bible.pdf
make epub     # dist/gpu-engineering-bible.epub
make all      # all three editions
make chapter CH=05   # one chapter alone: dist/standalone/standalone-ch05.pdf
make clean    # remove dist/
```

Every build ends with `N error(s), M warning(s)`; the exit code is non-zero if N > 0. All outputs go to `dist/` (git-ignored).

### Tools

* Use Python 3.9 or later and Pandoc 3.x with Lua support. We tested Pandoc 3.9. On macOS, `brew install pandoc` provides the web and EPUB renderer.
* PDF and standalone chapters also need Tectonic and DejaVu Sans Mono. Tectonic downloads its TeX bundle on first use.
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
| `chapters/` | `ch01.md` to `ch17.md` |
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
