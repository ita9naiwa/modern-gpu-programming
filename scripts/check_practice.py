#!/usr/bin/env python3
"""check_practice.py -- per-chapter report of practice blocks: inside the chapter-end "Practice problems" section vs
inline (right under the section that teaches the concept, rendered as a "Quick Drill"), and the total.
Fails only when a practice block has no solution (a `solution` environment between this block's \\begin and the next
practice block, section heading, or end of file). The split itself never fails.
Run: python3 -I scripts/check_practice.py [files...]   (default: generated chapters and workbook in dist/print/)
"""
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_preservation as cp  # noqa: E402

TOK = re.compile(r"\\begin\{(practice|practiceletter|practicelabel)\}|\\begin\{solution\}|\\(chapter|section)\*?\s*(?:\[[^\]]*\])?\{([^}]*)\}")


def scan(tex, appendix=False):
    """-> (inline, end, missing_titles); inline = practice blocks outside the end section"""
    t = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", cp.strip_comments(tex), flags=re.S)
    inline = end = 0
    in_end = appendix
    cur = None  # [title_hint, has_solution]
    missing = []

    def close():
        if cur and not cur[1]:
            missing.append(cur[0])
    for m in TOK.finditer(t):
        if m.group(1):
            close()
            if m.group(1) == "practicelabel":  # workbook cards (appendix) carry no stars; still need a solution
                pass
            if in_end:
                end += 1
            else:
                inline += 1
            cur = [t[m.end():m.end() + 60].replace("\n", " ").strip(), False]
        elif m.group(2):
            close()
            cur = None
            if appendix:
                in_end = True
            elif m.group(2) == "chapter":
                in_end = False
            else:
                in_end = m.group(3).strip().lower() == "practice problems"
        elif cur:
            cur[1] = True
    close()
    return inline, end, missing


def main(argv):
    files = argv or sorted(glob.glob(os.path.join(ROOT, "dist", "print", "chapters", "ch*.tex"))) + [os.path.join(ROOT, "dist", "print", "appendices", "exercises.tex")]
    bad = 0
    print("%-8s %6s %6s %6s" % ("chapter", "end", "inline", "total"))
    tot = [0, 0]
    for p in files:
        with open(p, encoding="utf-8") as f:
            inline, end, missing = scan(f.read(), appendix="appendices" in p)
        tot[0] += end
        tot[1] += inline
        print("%-8s %6d %6d %6d" % (os.path.basename(p)[:-4], end, inline, end + inline))
        if "appendices" in p and missing:  # exercise sets: problems whose key lives elsewhere; reported, not failed
            print("note: %s: %d practice blocks without an inline solution (not an error in appendices)" % (os.path.basename(p), len(missing)))
            for m in missing:
                print("  no solution: %s" % m)
            continue
        for m in missing:
            bad += 1
            print("ERROR: %s: practice without solution: %s" % (os.path.basename(p), m))
    print("%-8s %6d %6d %6d" % ("all", tot[0], tot[1], tot[0] + tot[1]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
