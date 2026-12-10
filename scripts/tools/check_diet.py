#!/usr/bin/env python3
"""check_diet.py BASE HEAD [--report FILE] [--strict-numbers]

Compare a chapter .tex before (BASE: path or git rev:path such as 75e531f:chapters/ch04.tex)
and after (HEAD: path or git rev:path) a math / prose-diet upgrade (CARBON-CONVENTIONS rules 18-20).

Asserts (exit 1 on any loss):
  1. Zero distinct number tokens from BASE are lost in HEAD, and inside tables, workedexample, and solution
     environments every number token occurs at least as often in HEAD as in BASE
     (with --strict-numbers, exact chapter-wide multiset equality; full multiset diff is always reported).
  2. Every lstlisting block in BASE occurs byte-for-byte in HEAD.
  3. Every \\label, \\dualfigure, \\dualfigureunnumbered, and \\duallab id in BASE still exists in HEAD.
  4. Counts of tablewrap, tabular, workedexample, practice/practicelabel/practiceletter, solution, and quiz
     environments in HEAD are >= BASE.
Also reports prose word counts before vs after (outside code listings, tables, math, and figure ids) and % delta.
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import check_preservation as cp  # noqa: E402


def read_spec(spec):
    if os.path.isfile(spec):
        return open(spec, encoding="utf-8").read()
    r = subprocess.run(["git", "-C", ROOT, "show", spec], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("cannot read %s: %s" % (spec, r.stderr.strip()))
    return r.stdout


def extract_ids(tex):
    nc = cp.strip_comments(tex)
    no_lst = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", nc, flags=re.S)
    labels = set(re.findall(r"\\label\{([^}]+)\}", no_lst))
    figs = set(re.findall(r"\\(?:dualfigure|dualfigureunnumbered|duallab)\{([^}]+)\}", no_lst))
    return labels, figs


def env_counts(tex):
    nc = cp.strip_comments(tex)
    no_lst = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", nc, flags=re.S)
    envs = re.findall(r"\\begin\{(\w+)\}", no_lst)
    c = {}
    for e in ("tablewrap", "tabular", "workedexample", "solution", "quiz", "callout"):
        c[e] = envs.count(e)
    c["practice_all"] = sum(envs.count(e) for e in ("practice", "practicelabel", "practiceletter"))
    return c


def env_text(tex, env_names):
    nc = cp.strip_comments(tex)
    no_lst = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", nc, flags=re.S)
    pat = r"\\begin\{(?:%s)\}.*?\\end\{(?:%s)\}" % ("|".join(env_names), "|".join(env_names))
    return "\n".join(re.findall(pat, no_lst, flags=re.S))


def prose_words(tex):
    s = cp.strip_comments(tex)
    s = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", " ", s, flags=re.S)
    s = re.sub(r"\\begin\{(?:tablewrap|tabular|xltabular|tabularx|formula|equation\*?|align\*?|gather\*?)\}.*?\\end\{(?:tablewrap|tabular|xltabular|tabularx|formula|equation\*?|align\*?|gather\*?)\}", " ", s, flags=re.S)
    s = re.sub(r"\\\[.*?\\\]", " ", s, flags=re.S)
    s = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", " ", s, flags=re.S)
    s = re.sub(r"\\(?:label|ref|hyperref|dualfigure|dualfigureunnumbered|duallab)\{[^}]*\}", " ", s)
    s = re.sub(r"\\xref\{[^}]*\}\{([^}]*)\}", r" \1 ", s)
    s = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r" \1 ", s)
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    s = re.sub(r"[{}\[\]\\]", " ", s)
    return len(re.findall(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*", s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--report", default=None)
    ap.add_argument("--strict-numbers", action="store_true")
    a = ap.parse_args()

    b_tex = read_spec(a.base)
    h_tex = read_spec(a.head)
    m = re.search(r"ch(\d\d)", a.head) or re.search(r"ch(\d\d)", a.base)
    chap = m.group(1) if m else None

    errs, info = [], []

    # 1. Numbers
    b_nums = cp.numbers(cp.expand(b_tex, chap))
    h_nums = cp.numbers(cp.expand(h_tex, chap))
    vanished_nums, dec_nums, added_nums = [], [], []
    for k in sorted(set(b_nums) | set(h_nums)):
        bc, hc = b_nums.get(k, 0), h_nums.get(k, 0)
        if bc > 0 and hc == 0:
            vanished_nums.append("%s (base %d -> head 0)" % (k, bc))
        elif hc < bc:
            dec_nums.append("%s (%d->%d)" % (k, bc, hc))
        elif hc > bc:
            added_nums.append("%s (%d->%d)" % (k, bc, hc))
    if vanished_nums:
        errs.append("VANISHED distinct numbers (%d): %s" % (len(vanished_nums), ", ".join(vanished_nums[:40])))
    if a.strict_numbers and (dec_nums or added_nums):
        errs.append("MULTISET delta under --strict-numbers: dec=%d, inc=%d" % (len(dec_nums), len(added_nums)))

    def strip_prac_ref_num(s):
        # Under inline-drills (rule 25f), 'Practice N' becomes 'Practice~\ref{...}' which renumbers when drills move
        return re.sub(r"\b(?:Quick\s+Drill|[Pp]ractice(?:\s+problem)?)[~\s]+(?:\d+|\\ref\{[^}]+\})", "Practice", s)

    # Strict multiset preservation inside tables, workedexamples, and solutions
    for label, envs in (("tables", ("tabular", "xltabular", "tabularx")),
                        ("workedexamples", ("workedexample",)),
                        ("solutions", ("solution",))):
        bt = cp.numbers(cp.expand(strip_prac_ref_num(env_text(b_tex, envs)), chap))
        ht = cp.numbers(cp.expand(strip_prac_ref_num(env_text(h_tex, envs)), chap))
        drop = ["%s (%d->%d)" % (k, bt[k], ht.get(k, 0)) for k in sorted(bt) if ht.get(k, 0) < bt[k]]
        if drop:
            errs.append("LOST numbers inside %s (%d): %s" % (label, len(drop), ", ".join(drop[:30])))
        info.append("%s numbers: base=%d distinct (%d total) -> head=%d distinct (%d total), lost=0"
                    % (label, len(bt), sum(bt.values()), len(ht), sum(ht.values())))

    info.insert(0, "chapter numbers: base=%d distinct (%d total) -> head=%d distinct (%d total), vanished=%d, dedup_decreased=%d, added_or_increased=%d"
                % (len(b_nums), sum(b_nums.values()), len(h_nums), sum(h_nums.values()),
                   len(vanished_nums), len(dec_nums), len(added_nums)))
    if dec_nums:
        info.append("multiset dedup decreases (all remain >=1x): " + ", ".join(dec_nums))
    if added_nums:
        info.append("multiset additions/increases: " + ", ".join(added_nums))

    # 2. Byte-exact code blocks
    b_lst = cp.tex_listings(cp.strip_comments(b_tex))
    h_lst = cp.tex_listings(cp.strip_comments(h_tex))
    h_lst_set = set(h_lst)
    missing_code = [blk.splitlines()[0][:80] if blk.splitlines() else "<empty>" for blk in b_lst if blk not in h_lst_set]
    if missing_code:
        errs.append("LOST/ALTERED lstlisting blocks (%d): %s" % (len(missing_code), "; ".join(missing_code)))
    info.append("code blocks (byte-exact): base=%d, head=%d, missing_from_base=%d" % (len(b_lst), len(h_lst), len(missing_code)))

    # 3. Labels and figure macros
    b_lab, b_fig = extract_ids(b_tex)
    h_lab, h_fig = extract_ids(h_tex)
    if b_lab - h_lab:
        errs.append("LOST \\label ids: %s" % ", ".join(sorted(b_lab - h_lab)))
    if b_fig - h_fig:
        errs.append("LOST figure/lab ids: %s" % ", ".join(sorted(b_fig - h_fig)))
    info.append("labels: base=%d -> head=%d (lost=%d); figures/labs: base=%d -> head=%d (lost=%d)"
                % (len(b_lab), len(h_lab), len(b_lab - h_lab), len(b_fig), len(h_fig), len(b_fig - h_fig)))

    # 4. Environment counts
    b_env = env_counts(b_tex)
    h_env = env_counts(h_tex)
    for k in ("tablewrap", "tabular", "workedexample", "practice_all", "solution", "quiz"):
        if h_env[k] < b_env[k]:
            errs.append("LOST %s environments: base %d -> head %d" % (k, b_env[k], h_env[k]))
    info.append("environments (base -> head): " + ", ".join("%s %d->%d" % (k, b_env[k], h_env[k]) for k in sorted(b_env)))

    # 5. Prose word count
    bw, hw = prose_words(b_tex), prose_words(h_tex)
    pct = (hw - bw) * 100.0 / bw if bw else 0.0
    info.append("prose words: %d -> %d (%+.1f%%)" % (bw, hw, pct))

    lines = info + (["ERRORS:"] + ["  - " + e for e in errs] if errs else []) + ["DIET CHECK " + ("FAILED" if errs else "OK")]
    out = "\n".join(lines)
    print(out)
    if a.report:
        open(a.report, "w", encoding="utf-8").write(out + "\n")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
