"""Run the actual snippets in the book, one clean namespace per example."""
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.worked_examples import examples, kernel_sources, write_archive

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = kernel_sources() + sorted((ROOT / "chapters").glob("ch??.md"))
PROGRAMS = {f"{ch.stem}/{name}.py": code
            for ch in CHAPTERS for name, code in examples(ch).items()}


@pytest.mark.parametrize("name", PROGRAMS)
def test_python_example(name, tmp_path):
    code = PROGRAMS[name]
    assert "assert" in code
    script = tmp_path / Path(name).name
    script.write_text(code, encoding="utf-8")
    subprocess.run([sys.executable, "-I", "-S", script], check=True, cwd=tmp_path)


def test_python_download(tmp_path):
    path = tmp_path / "python-examples.zip"
    write_archive(path)
    with ZipFile(path) as archive:
        assert {name: archive.read(name).decode() for name in archive.namelist()} == PROGRAMS
