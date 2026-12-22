"""Run the actual snippets in the book, one clean namespace per example."""
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.numpy_examples import examples, write_archive

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = sorted((ROOT / "kernels").glob("*.md")) + sorted((ROOT / "chapters").glob("ch??.md"))
PROGRAMS = {f"{ch.stem}/{name}.py": code
            for ch in CHAPTERS for name, code in examples(ch).items()}


@pytest.mark.parametrize("name", PROGRAMS)
def test_numpy_example(name):
    code = PROGRAMS[name]
    assert "import numpy as np" in code and "assert" in code
    exec(compile(code, name, "exec"), {"__name__": "__main__"})


def test_numpy_download(tmp_path):
    path = tmp_path / "numpy-examples.zip"
    write_archive(path)
    with ZipFile(path) as archive:
        assert {name: archive.read(name).decode() for name in archive.namelist()} == PROGRAMS
        assert {name.split("/")[0] for name in PROGRAMS} == {ch.stem for ch in CHAPTERS}
