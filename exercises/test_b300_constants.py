# -*- coding: utf-8 -*-
"""Guard for the B300 base of the exercise sets (EN-CONVENTIONS section C9).

The problems, solutions and tests must not present H100 values as B300 values.
A line may carry an H100, H800, A100, or Hopper value only when it is a named comparison.
A line counts as a named comparison when it also names one of those GPUs, or says
"comparison" or "also reported".

Run: `python -m pytest -q exercises/test_b300_constants.py` from the book root.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solutions"))

# Values from EN-CONVENTIONS section C9 (H100 or A100 values that must not appear as B300 values).
BAD_PATTERNS = [
    r"3\.35\s?TB/s",          # H100 HBM bandwidth (use 8 TB/s peak or the exercise assumption of 6.4 TB/s)
    r"\b3,?350\s?GB/s",       # the same value in GB/s
    r"\b989\b",               # H100 BF16 dense TFLOP/s (use 2,250)
    r"\b990\b",               # H100 BF16 value used in an earlier GEMM exercise
    r"\b132\s+SMs?\b",        # H100 SXM SM count (use 148)
    r"\b1\.98\s?GHz",         # H100 boost clock (use 2.032 GHz maximum)
    r"\b1,979\b",             # H100 FP16 sparse or FP8 dense TFLOP/s
    r"\b450\s?GB/s",          # NVLink per direction, H100 NVLink 4 (use 1.8 TB/s bidirectional)
    r"\b700\s?W\b",           # H100 TGP (use the stated B300 power budget)
    r"\b6[67]\s?TFLOP",       # H100 FP32 CUDA-core peak (use 75 TFLOP/s)
    r"\b50\s?MiB\b",          # H100 L2 (use 126 MiB)
    r"\b80\s?GB\b",           # H100 HBM per GPU (use 268.6 GiB)
    r"\b74\.5\s?GiB",         # the same H100 capacity in GiB
]

# A line that names one of these GPUs or a named comparison is allowed to carry a H100 or A100 value.
COMPARISON_WORDS = ("H100", "H800", "A100", "Hopper", "comparison", "also reported")

SKIP_FILES = {"test_b300_constants.py"}


def _scanned_files(root: Path):
    files = sorted((root / "problems").glob("*.md"))
    files += sorted((root / "solutions").glob("*.py"))
    files += sorted(p for p in root.glob("test_*.py") if p.name not in SKIP_FILES)
    return files


def scan(root: Path):
    """Return a list of (file name, line number, text) for every B300 line that carries a C9 value."""
    hits = []
    regexes = [re.compile(p) for p in BAD_PATTERNS]
    for path in _scanned_files(root):
        lines = path.read_text(encoding="utf-8").splitlines()
        for no, line in enumerate(lines, start=1):
            if any(w in line for w in COMPARISON_WORDS):
                continue
            if any(rx.search(line) for rx in regexes):
                hits.append((path.name, no, line.strip()[:160]))
    return hits


def scanned_count(root: Path) -> int:
    return len(_scanned_files(root))


def test_no_h100_values_as_b300_values_in_exercises():
    assert scanned_count(HERE) >= 60, "the scan must read the problem, solution and test files"
    hits = scan(HERE)
    assert not hits, hits


def test_guard_detects_a_planted_h100_value(tmp_path):
    # Non-vacuous check: the same scan must flag a planted C9 value in a copy of the tree.
    (tmp_path / "problems").mkdir()
    (tmp_path / "solutions").mkdir()
    (tmp_path / "problems" / "planted.md").write_text(
        "The B300 bandwidth is 3.35 TB/s in this line.\n"
        "The B300 uses 132 SMs for this count.\n"
        "The H100 bandwidth is 3.35 TB/s in a comparison.\n"
        "The B300 uses 148 SMs and 8 TB/s.\n",
        encoding="utf-8",
    )
    (tmp_path / "solutions" / "planted.py").write_text(
        "PEAK = 989.0  # B300 BF16 peak\n"
        "CAP = 80 GB  # B300 capacity\n",
        encoding="utf-8",
    )
    (tmp_path / "test_planted.py").write_text(
        "X = 1.98 GHz  # B300 clock\n",
        encoding="utf-8",
    )
    hits = scan(tmp_path)
    flagged = {(name, no) for name, no, _ in hits}
    assert ("planted.md", 1) in flagged
    assert ("planted.md", 2) in flagged
    assert ("planted.md", 3) not in flagged      # named comparison, allowed
    assert ("planted.md", 4) not in flagged      # B300 values, allowed
    assert ("planted.py", 1) in flagged
    assert ("planted.py", 2) in flagged
    assert ("test_planted.py", 1) in flagged


def test_b300_base_constants_in_the_solution_modules():
    # Positive check: the modules that carry the B300 base use the section C values.
    e1 = (HERE / "solutions" / "ex01_roofline_occupancy.py").read_text(encoding="utf-8")
    assert "2250" in e1 and "148" in e1 and "2.032" in e1 and "8" in e1
    e5 = (HERE / "solutions" / "ex05_ncu_triage.py").read_text(encoding="utf-8")
    assert "65536" in e5 and "233472" in e5 and "2048" in e5


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())]))
