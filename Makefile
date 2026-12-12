# Modern GPU Programming -- build entry point. `make help` lists the targets; details in README.md.
PY ?= python3
SRC ?=
B = $(PY) scripts/build_all.py

.DEFAULT_GOAL := html
.PHONY: help html pdf epub all check chapter figures visuals clean

help:  ## show this help
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-9s %s\n", $$1, $$2}'

html:  ## multi-page HTML -> dist/html/index.html (default, fastest)
	$(B) html

pdf:  ## PDF -> dist/gpu-engineering-bible.pdf (tectonic)
	$(B) pdf

epub:  ## EPUB -> dist/gpu-engineering-bible.epub (pandoc)
	$(B) epub

all:  ## PDF + EPUB + HTML
	$(B) all

check:  ## lints, macro parity, preservation self-test, HTML link check (SRC=dir adds the preservation check vs the original HTML book)
	$(B) check $(if $(SRC),--src $(SRC))

chapter:  ## one chapter standalone: make chapter CH=01 -> dist/standalone/
	@test -n "$(CH)" || { echo "usage: make chapter CH=NN"; exit 2; }
	$(B) chapter $(CH)

visuals:  ## rebuild PNG and PDF snapshots of the interactive examples (Node and Playwright)
	node scripts/render_visuals.cjs
	node scripts/check_visuals.cjs

figures:  ## regenerate the animated figures (Pillow, deterministic) and run the figure checker
	@for s in scripts/make_ch01_gifs.py scripts/make_ch02_gifs.py scripts/make_ch03_gifs.py scripts/make_ch04_dbuf_gif.py scripts/make_ch04_tcgen05_fig.py scripts/make_gemm_access_gif.py scripts/make_ch05_layout_gifs.py scripts/make_ch06_bank_gifs.py scripts/make_ch06_swizzle_bits_gif.py scripts/make_ch07_gifs.py scripts/make_ch08_gifs.py scripts/make_ch09_gifs.py scripts/make_ch10_gifs.py scripts/make_ch11_gifs.py scripts/make_ch12_gifs.py scripts/make_ch13_gifs.py scripts/make_ch14_gifs.py scripts/make_ch15_gifs.py scripts/make_ch16_gifs.py scripts/make_ch17_gifs.py; do echo "== $$s"; $(PY) $$s || exit 1; done
	$(PY) scripts/check_figures.py

clean:  ## remove dist/ and temporary build files
	rm -rf dist standalone-*.tex scripts/__pycache__ scripts/tools/__pycache__
