# -*- coding: utf-8 -*-
"""Aggregator and cross-checks for the whole ex01 to ex17 set.

    cd <BOOK> && python -m pytest -q exercises/test_solutions.py     # this one file runs everything (basic, practice, cross-checks)
    cd <BOOK> && python -m pytest -q exercises                       # the whole folder (the same set of tests)

This file re-exports the test modules: test_part1.py (ex01 to ex06 basic problems), test_part2.py (ex07 to ex12 basic problems),
test_practice_ch01.py to test_practice_ch14.py (practice problems of each chapter; the ch13 and ch14 files also hold the ex13 and
ex14 basic problems), the extra sets of ch05, ch06 and ch13, and test_b300_constants.py. So this file alone runs all tests.

If you run the whole folder, the same function could be collected twice, once in its own file and once here.
The conftest.py in this folder drops the copy that belongs to this file, so both commands run the same number of tests.

Cross-checks: the files exist and import, the number of tests per set, how the part files split the sets, practice modules
and tests (at least 8 tests per chapter), a practice section and at least 6 solutions per chapter,
no internal test names in solution text, and that the links in exercises.html resolve.
The exit code is 0 only when all tests pass.
"""
import importlib
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent / "dist" / "html"
for p in (HERE, HERE / "solutions"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SLUGS = [
    "ex01_roofline_occupancy", "ex02_coalescing_reduction", "ex03_ptx_proxy", "ex04_gemm_tiling",
    "ex05_cute_layout", "ex06_swizzle_banks", "ex07_mbarrier_pipeline", "ex08_nvfp4_tmem",
    "ex09_online_softmax", "ex10_fusion_traffic", "ex11_ncu_triage", "ex12_parallelism_sizing",
    "ex13_cute_dsl_python", "ex14_python_native_cuda", "ex15_moe_nvfp4_grouped_gemm", "ex16_megakernels_persistent_scheduling",
    "ex17_gpu_compiler_internals",
]
N_CHAPTERS = 17
CIDS = [f"ch{i:02d}" for i in range(1, N_CHAPTERS + 1)]
MIN_PRACTICE_TESTS = 8      # lower bound of practice tests per chapter
MIN_PRACTICE_SOLUTIONS = 6  # minimum across Quick Drills and end problems
SUMMARY = "<summary>Solution</summary>"

# ------------------------------------------------------------------ re-export
import test_b300_constants  # noqa: E402
import test_part1  # noqa: E402
import test_part2  # noqa: E402
import test_pass_d1_b300  # noqa: E402
import test_practice_ch01  # noqa: E402
import test_practice_ch02  # noqa: E402
import test_practice_ch03  # noqa: E402
import test_practice_ch04  # noqa: E402
import test_practice_ch05  # noqa: E402
import test_practice_ch05_extra  # noqa: E402
import test_practice_ch06  # noqa: E402
import test_practice_ch06_extra  # noqa: E402
import test_practice_ch07  # noqa: E402
import test_practice_ch08  # noqa: E402
import test_practice_ch09  # noqa: E402
import test_practice_ch10  # noqa: E402
import test_practice_ch11  # noqa: E402
import test_practice_ch12  # noqa: E402
import test_practice_ch13  # noqa: E402
import test_practice_ch13_extra  # noqa: E402
import test_practice_ch14  # noqa: E402
import test_practice_ch15  # noqa: E402
import test_practice_ch16  # noqa: E402
import test_practice_ch17  # noqa: E402

REEXPORTED = [
    test_b300_constants, test_part1, test_part2, test_pass_d1_b300,
    test_practice_ch01, test_practice_ch02, test_practice_ch03,
    test_practice_ch04, test_practice_ch05, test_practice_ch05_extra,
    test_practice_ch06, test_practice_ch06_extra, test_practice_ch07,
    test_practice_ch08, test_practice_ch09, test_practice_ch10,
    test_practice_ch11, test_practice_ch12, test_practice_ch13,
    test_practice_ch13_extra, test_practice_ch14, test_practice_ch15, test_practice_ch16,
    test_practice_ch17,
]


def _test_functions(mod):
    return {n: getattr(mod, n) for n in dir(mod)
            if n.startswith("test_") and callable(getattr(mod, n))
            and getattr(getattr(mod, n), "__module__", None) == mod.__name__}


_EXPORTED = {}  # (module name, test name) -> name in this file
for _mod in REEXPORTED:
    for _name, _fn in _test_functions(_mod).items():
        _export = _name if _name not in globals() else f"{_name}__{_mod.__name__}"  # two modules may use one test name
        assert _export not in globals(), f"duplicate test name {_export}"
        globals()[_export] = _fn
        _EXPORTED[(_mod.__name__, _name)] = _export
del _mod, _name, _fn, _export


# ------------------------------------------------------------- helpers
def _chapter_file(cid):
    page = BOOK / "chapters" / f"{cid}.html"
    assert page.is_file(), f"{cid}: missing {page}"
    return page


def _practice_section(html):
    """Select the chapter-end set using its stable anchor, independent of file order."""
    m = re.search(r'<section id="ch\d+:practice" class="level2">', html)
    if not m:
        return None
    nxt = re.search(r'<section [^>]*class="level2">', html[m.end():])
    return html[m.start(): m.end() + nxt.start() if nxt else len(html)]


# ------------------------------------------------------------- base sets
def test_all_problem_and_solution_files_exist():
    for s in SLUGS:
        prob, sol = HERE / "problems" / f"{s}.md", HERE / "solutions" / f"{s}.py"
        assert prob.is_file() and prob.stat().st_size > 1500, prob
        assert sol.is_file() and sol.stat().st_size > 1500, sol


def test_every_solution_module_imports():
    for s in SLUGS:
        mod = importlib.import_module(s)
        public = [n for n in dir(mod) if callable(getattr(mod, n)) and not n.startswith("_")
                  and getattr(getattr(mod, n), "__module__", None) == s]
        assert len(public) >= 5, f"{s}: only {len(public)} public functions"


def test_problem_files_are_english_and_structured():
    for s in SLUGS:
        text = (HERE / "problems" / f"{s}.md").read_text(encoding="utf-8")
        assert not re.search(r"[\uac00-\ud7a3]", text), s
        assert len(re.findall(r"^## Problem \d", text, re.M)) >= 6, f"{s}: fewer than 6 problems"
        assert len(re.findall(r"implement|function", text, re.I)) >= 5, f"{s}: problems should name the function to implement"


def test_each_set_has_at_least_five_tests():
    src = (HERE / "test_part1.py").read_text(encoding="utf-8") + (HERE / "test_part2.py").read_text(encoding="utf-8")
    for i in range(1, 13):
        n = len(re.findall(rf"^def test_ex{i:02d}_", src, re.M))
        assert n >= 5, f"ex{i:02d}: only {n} tests"


def test_part_files_split_the_sets():
    for part, sets in (("test_part1.py", range(1, 7)), ("test_part2.py", range(7, 13))):
        src = (HERE / part).read_text(encoding="utf-8")
        found = {int(m) for m in re.findall(r"^def test_ex(\d\d)_", src, re.M)}
        assert found == set(sets), f"{part}: sets {sorted(found)}"


# ------------------------------------------------------------- practice sets
def test_reexport_covers_every_test_module():
    names = {m.__name__ for m in REEXPORTED}
    on_disk = {p.stem for p in HERE.glob("test_*.py")} - {"test_solutions"}
    assert names == on_disk, f"not re-exported: {sorted(on_disk - names)}; stale: {sorted(names - on_disk)}"
    here = sys.modules[__name__]
    for mod in REEXPORTED:
        for name, fn in _test_functions(mod).items():
            assert getattr(here, _EXPORTED[(mod.__name__, name)], None) is fn, f"{mod.__name__}.{name} not re-exported"


def test_practice_modules_and_tests_exist_and_import():
    for cid in CIDS:
        sol = HERE / "solutions" / f"practice_{cid}.py"
        tst = HERE / f"test_practice_{cid}.py"
        assert sol.is_file(), sol
        assert tst.is_file(), tst
        mod = importlib.import_module(f"practice_{cid}")
        public = [n for n in dir(mod) if callable(getattr(mod, n)) and not n.startswith("_")
                  and getattr(getattr(mod, n), "__module__", None) == mod.__name__]
        assert len(public) >= 3, f"practice_{cid}: only {len(public)} public functions"
        importlib.import_module(f"test_practice_{cid}")


def test_each_chapter_has_at_least_eight_practice_tests():
    for cid in CIDS:
        mod = importlib.import_module(f"test_practice_{cid}")
        n = len([n for n in _test_functions(mod) if n.startswith(f"test_practice_{cid}_")])
        assert n >= MIN_PRACTICE_TESTS, f"test_practice_{cid}.py: only {n} practice tests"


def test_every_chapter_has_practice_section_with_solutions():
    if not any((BOOK / 'chapters').glob('ch*.html')):
        pytest.skip('run make html to check the rendered chapters')
    for cid in CIDS:
        html = _chapter_file(cid).read_text(encoding="utf-8")
        sec = _practice_section(html)
        assert sec and "practice problems" in sec[:300].lower(), f"{cid}: missing practice heading"
        assert SUMMARY in sec, f"{cid}: no solutions in the chapter-end set"
        # Some exercises moved next to their worked examples as Quick Drills.
        problems = re.split(r'<div [^>]*class="practice(?: quickdrill)?">', html)[1:]
        assert len(problems) >= MIN_PRACTICE_SOLUTIONS, f"{cid}: only {len(problems)} problems"
        for i, problem in enumerate(problems, 1):
            assert SUMMARY in problem, f"{cid}: problem {i} missing a solution"
        assert html.count("<details") == html.count("</details>"), f"{cid}: unbalanced <details>"


def test_no_internal_test_names_in_solution_prose():
    if not any((BOOK / 'chapters').glob('ch*.html')):
        pytest.skip('run make html to check the rendered chapters')
    pages = [_chapter_file(cid) for cid in CIDS] + [BOOK / "exercises.html"]
    for page in pages:
        if page.exists():
            hits = re.findall(r"test_practice_ch\d+_p\w*", page.read_text(encoding="utf-8"))
            assert not hits, f"{page.name}: {hits[:3]}"


def test_exercises_html_links_resolve():
    page = BOOK / "exercises.html"
    if not page.exists():
        pytest.skip("exercises.html does not exist yet")
    html = page.read_text(encoding="utf-8")
    assert html.count("<details") == html.count("</details>"), "exercises.html: unbalanced <details>"
    ids_here = set(re.findall(r'\sid="([^"]+)"', html))
    assert len(ids_here) == len(re.findall(r'\sid="([^"]+)"', html)), "exercises.html: duplicate id"
    bad = []
    for url in re.findall(r'(?:href|src)="([^"]+)"', html):
        if re.match(r"^(https?:|mailto:|javascript:)", url):
            continue
        rel, _, frag = url.partition("#")
        target = BOOK / rel if rel else page
        if not target.exists():
            bad.append(url)
            continue
        if frag and target.suffix == ".html":
            ids = ids_here if not rel else set(re.findall(r'\sid="([^"]+)"', target.read_text(encoding="utf-8")))
            if frag not in ids:
                bad.append(url)
    assert not bad, bad


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())]))
