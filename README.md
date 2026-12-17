# Modern GPU Programming

Two kernels multiply the same matrices. Why does one take twelve times as long on a B300? We start with the addresses read by a single warp, then work through matrix multiplication, attention, inference and the compiler in CuTe Python.

The 17 chapters and three appendices are written in [Pandoc Markdown](https://pandoc.org/MANUAL.html#pandocs-markdown).
[Chapter 1](chapters/ch01.md) shows the source format. See [Authoring](docs/AUTHORING.md) for links, exercises and figures.
One manuscript builds the offline web book, EPUB and print PDF.

## Learn through the labs

Start with the [17 chapter labs](https://github.com/ita9naiwa/gpu-bible-labs). Each needs only Python 3.9 or later. For example, run the same 24-element copy with two layouts.

```bash
git clone https://github.com/ita9naiwa/gpu-bible-labs.git modern-gpu-programming-labs
cd modern-gpu-programming-labs
python3 ch02/lab.py
python3 ch02/lab.py --stride 1
```

Why did thread 3 move its first read from slot 9 to slot 12? Check the [complement calculation](https://ita9naiwa.github.io/gpu-bible/chapters/ch02.html#ch05:complement), then try `--stride 3` and predict its four reads. Each chapter links the short experiment to a longer lab and [practice problems](https://github.com/ita9naiwa/gpu-bible-labs/blob/main/ch02/problems.md).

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

## Labs (CPU vs B300)

`labs/` holds the code behind the chapters. `labs/README.md` has the table: file, chapter, where it runs, command, expected output.
* **CPU labs** (Python, `labs/ch*_cpu.py` and the simulators) run anywhere; the one-line loop at the top of `labs/README.md` runs them all.
* **B300 labs** (`*_b300.cu`, `*_b300.py`, CuTe DSL, Triton) need an NVIDIA B300 with CUDA 13 (`nvcc -arch=sm_103a`) and, for the Python ones,
  `nvidia-cutlass-dsl`, PyTorch and Triton. Measured outputs from the B300 are kept next to them in `labs/*_evidence/`.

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
| `labs/` | runnable CPU and B300 code and evidence |
| `exercises/` | problems, solutions and pytest tests |
| `scripts/` | `build_all.py` (the single build/check entry point; the Makefile calls it), `check_*.py`, `make_*.py` (figure generators), `pandoc_filter.lua` for HTML and EPUB, `print_book.py` for print, `scripts/tools/` one-off helpers (HTML-to-TeX draft, blog bundle, diet check, manifest registration) |
| `docs/` | `AUTHORING.md` (practice blocks, figures, editing rules), `CONVERTING.md`, `BUILD_REPORT.md` (historical), `PHASE2-PLAN.md` |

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
