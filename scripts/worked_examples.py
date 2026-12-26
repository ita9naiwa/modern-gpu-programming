"""Collect the consecutive Python steps of each worked example in reading order."""
from pathlib import Path
import json
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r'^``` \{\.python example="([a-z][a-z0-9_]*)"[^}]*\}\n(.*?)\n```$', re.M | re.S)


def examples(chapter):
    """Return one standalone Python program per named example, never running it."""
    source = chapter.read_text(encoding="utf-8")
    matches = FENCE.findall(source)
    if '.python numpy=' in source or len(matches) != source.count('.python example='):
        raise ValueError(f"Malformed worked example in {chapter}")
    programs = {}
    for name, code in matches:
        programs.setdefault(name, []).append(code)
    return {name: "\n\n".join(parts) + "\n" for name, parts in programs.items()}


def kernel_sources():
    """Use the same chapter order for the reader, the ZIP and its checks."""
    config = json.loads((ROOT / "html/short-titles.json").read_text(encoding="utf-8"))
    return [ROOT / "kernels" / item["slug"] / (item["slug"] + ".md") for item in config["_kernels"]]


def write_archive(path):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        chapters = sorted((ROOT / "chapters").glob("ch[0-9][0-9].md"))
        for chapter in kernel_sources() + chapters:
            for name, code in examples(chapter).items():
                archive.writestr(f"{chapter.stem}/{name}.py", code)
