"""Collect the consecutive NumPy steps of each worked example in reading order."""
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r'^``` \{\.python numpy="([a-z][a-z0-9_]*)"[^}]*\}\n(.*?)\n```$', re.M | re.S)


def examples(chapter):
    """Return one standalone Python program per named example, never running it."""
    source = chapter.read_text(encoding="utf-8")
    matches = FENCE.findall(source)
    if len(matches) != source.count('.python numpy='):
        raise ValueError(f"Malformed NumPy fence in {chapter}")
    programs = {}
    for name, code in matches:
        programs.setdefault(name, []).append(code)
    return {name: "\n\n".join(parts) + "\n" for name, parts in programs.items()}


def write_archive(path):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for chapter in sorted((ROOT / "chapters").glob("ch[0-9][0-9].md")):
            for name, code in examples(chapter).items():
                archive.writestr(f"{chapter.stem}/{name}.py", code)
