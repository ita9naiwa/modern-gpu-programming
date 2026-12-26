"""Check visible numbers against file order. Historic anchors survive reordering."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = sorted((ROOT / "chapters").glob("ch??.md"))


def test_chapter_links():
    owners = {anchor: n for n, path in enumerate(CHAPTERS, 1)
              for anchor in re.findall(r"\{#([^\s}]+)", path.read_text())}
    for folder in ("chapters", "kernels", "appendices"):
        for path in (ROOT / folder).rglob("*.md"):
            for number, target in re.findall(
                r"\[Chapter (\d+)\]\(#([^)]+)\)", path.read_text()
            ):
                assert owners.get(target) == int(number), (path.name, number, target)


def test_navigation_titles():
    meta = json.loads((ROOT / "html/short-titles.json").read_text())
    for path in [*CHAPTERS, *(ROOT / "appendices").glob("*.md")]:
        assert path.read_text().startswith(f"# {meta[path.stem]['title']} {{#")
    for kernel in meta["_kernels"]:
        path = ROOT / "kernels" / kernel["slug"] / (kernel["slug"] + ".md")
        assert path.read_text().startswith(f"# {kernel['name']} {{#")


def test_exercise_index():
    appendix = (ROOT / "appendices/exercises.md").read_text()
    for n in range(1, len(CHAPTERS) + 1):
        code = f"ex{n:02}"
        problem, = [p for p in (ROOT / "exercises/problems").glob(code + "_*.md")
                    if "_extra_" not in p.name]
        title = problem.read_text().splitlines()[0].split(" · ", 2)[2]
        label = f"{code} · {title}"
        anchor = re.search(r"^## " + re.escape(label) + r" \{#([^}]+)\}", appendix, re.M)
        assert anchor and f"[{label}](#{anchor[1]})" in appendix, label
