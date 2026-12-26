# Editing Modern GPU Programming

Edit a kernel chapter in `kernels/`, a numbered reference chapter in `chapters/` or an appendix in `appendices/`. Run `make html` from the repository root and open `dist/html/index.html` in a browser. The site works offline. Rebuild before checking a change.

## Writing the first example

Start with a question a kernel author could ask about an actual result. Give the expected output, derive the numbers that expose the mistake, then follow one value through the implementation. Try a second input on which the mistake is harder to see. [Learning design](LEARNING_DESIGN.md) walks through an example and the research behind these choices.

For a kernel chapter, start with the real call, track one output through every live buffer and return to the correctness test. Link the necessary concepts at their first use. Use `[the call](#src-fa4_simple-L217)` to open the source in that chapter’s reader. In the adjacent JSON file each step specifies the Python file stem, first and last line (inclusive), section ID, title and explanation. Match every step to a real source range. Update these ranges and the `.lab-source` blocks together whenever a file changes.

Use a `.checkpoint` with a nested `solution` where a reader can change an input. The numbered chapters also include first-pass links. Keep a `.revisit` with ID `recall-NN` at the start of the self-check. Give the reader enough information to answer on paper. The desktop controls in `web/traces.js` supplement the worked explanation.

## Where each edition comes from

Pandoc reads the chapters and appendices in one pass so links can cross chapter boundaries. The HTML and EPUB editions use `scripts/pandoc_filter.lua`. The web build splits the result into pages and installs the labs, animations and fonts. The page descriptions and reading routes live in `html/short-titles.json`.

The optional legacy print targets use the reference chapters and appendices only. `scripts/print_book.py` converts those sources to TeX under `dist/print/`. Tectonic typesets the result with `book.tex` and `preamble.tex`. The print introduction lives in `preface.md`. The build checks that the PDF template includes every chapter and appendix in order.

## Headings and links

Use one level-one heading per file. Keep the ID when you rename a heading. Chapter filenames give the reading order. Older IDs are stable so that links keep working. For example, Chapter 11 is `ch11.md` and its original ID is `ch09`.

```markdown
# FlashAttention and Block Sparsity {#ch09}

## Online softmax {#ch09:online-softmax}

The [bandwidth estimate](#ch01:roofline) counts the bytes saved.
For the derivation, see section [](#ch09:online-softmax).
```

Use link text to name a calculation or concept. An empty label prints the target number for a numbered section, figure or exercise. Link to unnumbered headings by name. Use the same `#id` form across files. The publisher resolves the page and section. Use ordinary Markdown links for external URLs.

When a later example depends on an earlier result, remind the reader of the one fact needed to keep going. Link the longer derivation. Keep a second example when the shape, hardware or reasoning changes. State which numbers are measurements, which are specifications and which follow from assumptions.

## Equations, listings and tables

Use `$...$` for inline math and `$$...$$` for display math. Use fenced code blocks. An optional title identifies a runnable lab. Leave a blank line before headings, figures, tables and fenced blocks. The reader disables raw HTML and raw TeX outside math.

````markdown
``` {.python title="One thread per element"}
i = bidx * bdim + tidx
```

::: {.tablewrap widths="25,0"}
| Term | Meaning |
|:-----|:--------|
| $S$  | Stages in flight |
:::
````

Use `::: tablewrap` for natural column widths. Explicit widths are percentages of the print line, with zero for a natural-width column. Keep one value per cell. A pipe inside a cell needs escaping.

## Short examples and complete implementations

Start a worked example with the result the caller wants. Use a small input whose values you can follow through the optimized operation. Check both paths against one another, then change one value or one line to show what a faulty kernel would return.

Show a small calculation directly when readers can check it by hand. Use standard Python for downloadable examples. Put full-array comparisons in the relevant reference script and link to the code with `.lab-source`. Give successive parts of one program the same `example` name.

````markdown
``` {.python example="tile_sum"}
x = range(8)
ref = sum(x)
```

Now split the sum after the fourth term.

``` {.python example="tile_sum"}
assert sum(x[:4]) + sum(x[4:]) == ref
```
````

The web reader groups the steps by name within each chapter. **Copy example**, the individual download and the ZIP should all give the same Python program. Include all imports and check the result with an assertion. Run `python3 -m pytest -q exercises/test_worked_examples.py` to test the manuscript code.

Show the few lines that change the result beside the calculation. Define the symbols in those lines and follow one thread, element or counter through them. The argument should make sense with the implementation closed.

To show code from a lab, use an empty block. Include the decorator and the entire function. Line numbers start at one and include both endpoints.

```markdown
::: {.lab-source file="labs/ch04/cute.py" lines="37-57" title="CuTe vector addition kernel and launcher"}
:::
```

The web edition reads the lines at build time and offers the entire file for download. The PDF and EPUB link to those lines. Check the range whenever you edit the lab. For a longer teaching example written in the manuscript, add `.full-code` and a short `summary="..."` to the fenced block. Its contents stay in the PDF and EPUB. An optional `lab="labs/ch04/cute.py"` adds the download. Tell the reader when a listing is a simplified version.

Use the reading order for file names, imports and commands. For example, Chapter 7 uses `ch07` and `ex07`. Keep previously published section IDs, including `#ch04:step1-2`, so existing links still work.

## Callouts, exercises and solutions

The first paragraph in a `callout`, `workedexample`, `practice` or `quiz` is its title. Separate it from the body with a blank line. Use more colons on the outer fence when you nest blocks.

```markdown
:::: {#ch01:tail-example .practice stars="1"}
Which thread writes the last element?

A grid uses 256 threads per block for 257 elements. Which threads pass the bounds check in block 1?

::: solution
Only thread 0 passes. Its index is $1 × 256 + 0 = 256$.
:::
::::
```

Inside a normal section this displays as a Quick Drill. Under `## Practice problems` it displays as a numbered practice problem. Both share a chapter counter. Give each chapter problem a solution. Refer to the example with `[](#ch01:tail-example)`.

The workbook uses `number="7"` to retain the original number of a selected problem. A `practiceletter` uses `letter="A"` and `stars="2"`. A `practicelabel` has only a title. Inside a quiz, use `::: quizcorrect` or `::: quizwrong` for each answer, followed by a blank line and the explanation.

## Figures and labs

```markdown
![A warp reads neighboring addresses.](figures/ch01-fig01.png){#ch01-fig01}
```

For a numbered diagram, match the ID to the file stem. Omit the ID for an unnumbered figure. Store the static PNG and PDF in `figures/` and register them in `figures/manifest.json`. Register any animated or interactive counterpart in `web/manifest.json`. Print and EPUB use the static illustration. The web book loads the interactive version from the same ID. Keep each interactive example immediately before its full diagram when it has one.

Run `python3 scripts/check_figures.py` after changing assets. `make figures` regenerates animations. See the [interactive example workflow](../README.md#interactive-examples) for snapshots.

## Before sharing a change

- `make all` builds HTML and EPUB in `dist/`. Open the affected chapters, follow source links and try the downloads.
- `make check` validates print commands, chapter problems, solutions, interactive figures and the built site's links. With Playwright and Chromium it opens labs at 1280 pixels.
- `SRC` is only for comparing an old HTML manuscript with its conversion. The normal check reports when that optional comparison is skipped.
