# Modern GPU Programming

A causal attention head must keep the future out of the first prediction. Run [one complete head](labs/ch01/one_head.py) on two tokens, then change the second token. Both times the first output is `3.13049`. Trace that answer through normalization, a matrix multiplication and a masked weighted average. Then follow each operation into CuTe Python and compare the kernels on an NVIDIA B300.

## Start with a NumPy example

Run `make html` and open `dist/html/index.html`. Choose **Download the NumPy examples** for all three kernels and 17 reference chapters, or **Copy example** above a calculation to get all its steps together. The scripts need only Python and NumPy. From the directory where you unzip the archive, try these three.

```bash
python3 -m pip install numpy
python3 ch01/two_tokens.py
python3 ch06/shared_read.py
python3 ch11/query_129.py
```

The first script changes a future token. The second writes a 6 to a swizzled address and shows how a plain read loses 30 from a dot product. The third perturbs two values and checks which one can influence query 129. Each example checks its answer with assertions. Run `python3 -m pytest -q exercises/test_numpy_examples.py` from the repository root to test the snippets in the manuscript.

## Read one implementation from start to finish

The three [kernel chapters](https://ita9naiwa.github.io/gpu-bible/#kernel-path) include complete Python files. The code reader follows the call across files and highlights the lines corresponding to each explanation. Select a source link in the prose to open the file at that line. The local code is available offline. The optional upstream FA4 source opens from the pinned GitHub revision when selected.

| Read in this order | Predict before running | Code and checks |
|---|---|---|
| [RMSNorm](kernels/rmsnorm.md) | Why does the 4 change the output for the 3? Which thread reads each value? | [One row](labs/ch01/one_row.py) · [Six GPU stages](labs/ch10/rmsnorm.py) · [Lab guide](labs/ch10/) |
| [Matmul](kernels/matmul.md) | Where is the 30 when the next 14 arrives? Which copies can overlap? | [Trace](labs/ch07/trace.py) · [Ten steps](labs/ch07/gemm.py) · [Lab guide](labs/ch07/) |
| [FlashAttention-4](kernels/fa4.md) | Why must key 130 contribute zero to query 129, even with a score of 32? | [Trace](labs/ch11/trace.py) · [Tensor Cores and TMEM](labs/ch11/fa4_simple.py) · [Optimized FA4 and backward](labs/ch11/fa4.py) · [Lab guide](labs/ch11/) |

From the repository root, try [the two-token example](labs/ch01/#trace-two-tokens) with plain Python.

```bash
python3 labs/ch01/one_head.py
```

Now change a number within the first token. The [RMSNorm example](labs/ch01/#change-one-number) shows why the first normalized feature changes from `2.23607` to `1.34164`. The [lab guide](labs/KERNELS.md) continues with the other kernels and their CPU tests. On B300, use the [GPU setup](labs/README.md#gpu-setup).

On the [book home page](https://ita9naiwa.github.io/gpu-bible/), **Trace two tokens** opens the full example. Use the three chapters to follow implementations and the 17 numbered chapters to look up concepts. Each reference heading reached from a kernel links back to the section that uses it. **Download the three labs (ZIP)** includes the [quick start](labs/KERNELS.md), supporting modules and CPU tests.

The three kernel chapters, 17 reference chapters and three appendices are written in [Pandoc Markdown](https://pandoc.org/MANUAL.html#pandocs-markdown).
[Chapter 1](chapters/ch01.md) shows the source format. See [Authoring](docs/AUTHORING.md) for links, exercises and figures and [Learning design](docs/LEARNING_DESIGN.md) for how to build an example around a real failure.
The standard build produces the offline web book and EPUB.

## Run the labs

For a topic such as memory coalescing or multi-GPU communication, use [the 17 chapter guides](labs/README.md#chapter-reference). Each pairs an exercise with a standalone Python trace and a CuTe Python kernel. Why does thread 3 start at slot 9 in one layout and slot 12 in the other? Run from the repository root.

```bash
python3 labs/ch02/lab.py
python3 labs/ch02/lab.py --stride 1
```

Look for `[9, 11, 13, 15]` and `[12, 13, 14, 15]`. Check the [complement calculation](labs/ch02/lab.py), then try the [exercises](exercises/problems/ex02_cute_layout.md). On a B300 with the [GPU setup](labs/README.md#gpu-setup), run `python3 labs/ch02/cute.py`.

Two kernels multiply the same matrices in [Chapter 7](chapters/ch07.md). One warp reads 32 values of A from 32 sectors. After we swap the thread indices, the warp gets what it needs from one sector. Which values do the lanes now share? Run `python3 labs/ch07/lab.py` to check your answer.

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
| `kernels/` | Three implementation chapters with source ranges and explanations in matching JSON files |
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
