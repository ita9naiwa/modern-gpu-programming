"""Run all exercise checks with either command from the book root.

    python -m pytest -q exercises/test_solutions.py
    python -m pytest -q exercises

test_part1.py covers the basic problems in Chapters 1–6 and test_part2.py covers
Chapters 7–12. Chapters 13–17 keep their checks in the chapter practice files.
Chapters 2, 6 and 12 also have extra practice files.

This module re-exports those tests and hardware-constant checks. When pytest collects
the entire directory, conftest.py removes the duplicate copies collected here.
The checks below verify the exercise files, coverage and rendered links.
"""
import base64
import importlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import pytest

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent / "dist" / "html"
for p in (HERE, HERE / "solutions"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SLUGS = [
    "ex01_roofline_occupancy",
    "ex02_cute_layout",
    "ex03_coalescing_reduction",
    "ex04_ptx_proxy",
    "ex05_ncu_triage",
    "ex06_swizzle_banks",
    "ex07_gemm_tiling",
    "ex08_mbarrier_pipeline",
    "ex09_nvfp4_tmem",
    "ex10_fusion_traffic",
    "ex11_online_softmax",
    "ex12_cute_dsl_python",
    "ex13_python_native_cuda",
    "ex14_parallelism_sizing",
    "ex15_moe_nvfp4_grouped_gemm",
    "ex16_megakernels_persistent_scheduling",
    "ex17_gpu_compiler_internals",
]
N_CHAPTERS = 17
CIDS = [f"ch{i:02d}" for i in range(1, N_CHAPTERS + 1)]
MIN_PRACTICE_TESTS = 8      # lower bound of practice tests per chapter
MIN_PRACTICE_SOLUTIONS = 6  # minimum across Quick Drills and end problems
SUMMARY = "<summary>Solution</summary>"

# ------------------------------------------------------------------ re-export
import test_b300_constants  # noqa: E402
import test_fa4_path  # noqa: E402
import test_gemm_path  # noqa: E402
import test_book_labels  # noqa: E402
import test_worked_examples  # noqa: E402
import test_rmsnorm_path  # noqa: E402
import test_part1  # noqa: E402
import test_part2  # noqa: E402
import test_practice_ch01  # noqa: E402
import test_practice_ch02  # noqa: E402
import test_practice_ch02_extra  # noqa: E402
import test_practice_ch03  # noqa: E402
import test_practice_ch04  # noqa: E402
import test_practice_ch05  # noqa: E402
import test_practice_ch06  # noqa: E402
import test_practice_ch06_extra  # noqa: E402
import test_practice_ch07  # noqa: E402
import test_practice_ch08  # noqa: E402
import test_practice_ch09  # noqa: E402
import test_practice_ch10  # noqa: E402
import test_practice_ch11  # noqa: E402
import test_practice_ch12  # noqa: E402
import test_practice_ch12_extra  # noqa: E402
import test_practice_ch13  # noqa: E402
import test_practice_ch14  # noqa: E402
import test_practice_ch15  # noqa: E402
import test_practice_ch16  # noqa: E402
import test_practice_ch17  # noqa: E402

REEXPORTED = [
    test_b300_constants, test_part1, test_part2,
    test_rmsnorm_path, test_gemm_path, test_fa4_path, test_worked_examples, test_book_labels,
    test_practice_ch01,
    test_practice_ch02,
    test_practice_ch02_extra,
    test_practice_ch03,
    test_practice_ch04,
    test_practice_ch05,
    test_practice_ch06,
    test_practice_ch06_extra,
    test_practice_ch07,
    test_practice_ch08,
    test_practice_ch09,
    test_practice_ch10,
    test_practice_ch11,
    test_practice_ch12,
    test_practice_ch12_extra,
    test_practice_ch13,
    test_practice_ch14,
    test_practice_ch15,
    test_practice_ch16,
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


def test_kernel_path_in_both_directions():
    """Each full implementation lives on one page with optional concept links."""
    home = BOOK / "index.html"
    if not home.exists():
        pytest.skip("run make html to check the kernel chapters")
    html = home.read_text(encoding="utf-8")
    overview = html.split('<section id="kernel-path"', 1)[1].split("</section>", 1)[0]
    links = re.findall(r'class="kernel-link" href="([^"]+)"', overview)
    assert links == [f"kernels/{slug}.html" for slug in ("rmsnorm", "matmul", "fa4")]
    route = ["chapters/ch01.html#one-head", *links, "exercises.html#kernel-exercises"]
    for i, link in enumerate(links, 1):
        page = BOOK / link
        text = page.read_text(encoding="utf-8")
        assert f'<section id="kernel-{page.stem}"' in text
        for rel, dest in (("prev", route[i-1]), ("next", route[i+1])):
            actual = re.findall(f'rel="{rel}" href="([^"]+)"', text)
            assert [urljoin(page.as_uri(), a) for a in actual] == [urljoin(home.as_uri(), dest)] * 2
        body = text.split('<main class="book">', 1)[1].split("</main>", 1)[0]
        assert len(re.findall(r'<section [^>]*class="level2', body)) >= 6
        assert len(set(re.findall(r'href="\.\./chapters/ch\d\d.html#[^"]+"', body))) >= 6
        assert 'class="checkpoint"' in body and SUMMARY in body
        assert 'class="implementation"' in body
        assert f'href="../web/{page.stem}.zip" download' in body
        assert "web/reader.js" in text and "web/traces.js" in text
        guide = json.loads(re.search(r'class="guide-data">(.*?)</script>', text, re.S)[1])
        payload = json.loads(re.search(r'id="offline-labs">(.*?)</script>', text, re.S)[1])
        assert set(guide["files"]) == {step[0] for step in guide["steps"]}
        for file in guide["files"].values():
            if "local" in file:
                name = file["local"]
                assert Path(name).parent == Path("kernels", page.stem)
                assert base64.b64decode(payload[name]) == (HERE.parent / name).read_bytes()


def test_every_chapter_has_a_revisit_and_explained_choices():
    if not any((BOOK / "chapters").glob("ch*.html")):
        pytest.skip("run make html to check the self-checks")
    for cid in CIDS:
        html = _chapter_file(cid).read_text(encoding="utf-8")
        recall = f"recall-{cid[2:]}"
        assert f'href="#{recall}"' in html, cid
        marker = f'<div id="{recall}" class="revisit">'
        assert html.count(marker) == 1, cid
        review, *quizzes = html.split(marker, 1)[1].split('<div class="quiz">')
        assert SUMMARY in review and quizzes, cid
        for number, quiz in enumerate(quizzes, 1):
            choices = re.findall(
                r'<details class="quiz-option (correct|wrong)">\s*'
                r'<summary>(.*?)</summary>\s*<p><em>[^<]+</em>(.*?)</p>',
                quiz, re.S,
            )
            assert 3 <= len(choices) == quiz.count('class="quiz-choice"'), (cid, number)
            assert sum(kind == "correct" for kind, _, _ in choices) == 1, (cid, number)
            assert all(label.strip() and why.strip() for _, label, why in choices), (cid, number)


def test_intro_walkthrough_uses_the_actual_functions():
    manuscript = (HERE.parent / "chapters/ch01.md").read_text(encoding="utf-8")
    script = (HERE.parent / "labs/ch01/one_head.py").read_text(encoding="utf-8")
    for name in ("one_head", "causal_attention", "rmsnorm"):
        function = re.search(rf"^def {name}\(.*?\n\n", script, re.M | re.S)
        assert function and function[0].strip() in manuscript, name


def test_offline_chapter_downloads_have_whole_files():
    pages = sorted((BOOK / "chapters").glob("ch??.html"))
    if not pages:
        pytest.skip("run make html to check local lab downloads")
    for page in pages:
        html = page.read_text(encoding="utf-8")
        names = set(re.findall(r'href="\.\./web/listings/([^"]+)\.txt" download=', html))
        if not names:
            continue
        payload = re.search(r'<script type="application/json" id="offline-labs">(.*?)</script>', html)
        assert payload, page.name
        files = json.loads(payload[1])
        assert set(files) == names, page.name
        for name in names:
            assert base64.b64decode(files[name], validate=True) == (HERE.parent / name).read_bytes()


@pytest.mark.parametrize("slug", ["rmsnorm", "matmul", "fa4"])
def test_independent_kernel_download(slug, tmp_path):
    home = BOOK / "index.html"
    if not home.exists():
        pytest.skip("run make html to check chapter downloads")
    assert 'href="web/kernel-labs.zip" download' in home.read_text(encoding="utf-8")
    folder = Path("kernels", slug)
    with zipfile.ZipFile(BOOK / "web" / f"{slug}.zip") as single, \
            zipfile.ZipFile(BOOK / "web/kernel-labs.zip") as combined:
        names = set(single.namelist())
        assert names == {n for n in combined.namelist() if n.startswith(f"{folder}/")}
        assert all(".." not in Path(n).parts for n in names)
        assert {str(folder / name) for name in
                ("README.md", "index.html", f"{slug}.md", "check.py", "trace.py")} <= names
        for path in (HERE.parent / folder).glob("*.py"):
            name = str(folder / path.name)
            assert single.read(name) == combined.read(name) == path.read_bytes()
        single.extractall(tmp_path)
    chapter = tmp_path / folder
    text = (chapter / "index.html").read_text(encoding="utf-8")
    assert "labs/ch" not in text
    for url in re.findall(r'(?:src|href)="([^"]+)"', text):
        if not url.startswith(("#", "https:", "http:", "data:", "mailto:")):
            assert (chapter / url.partition("#")[0]).is_file(), url
    for filename in ("trace.py", "check.py"):
        subprocess.run([sys.executable, "-E", "-S", folder / filename], cwd=tmp_path, check=True)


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
