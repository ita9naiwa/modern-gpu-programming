#!/usr/bin/env python3
"""Chapter 7, step 8. Compare serial and double-buffered schedules for four tiles.

Assume one microsecond per load and two per computation. The serial and
pipelined schedules take 12 and 9 microseconds, respectively.
"""
import argparse
import os
import sys

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, "-B"] + sys.argv)

from gif_common import *

N, TL, TC = 4, 1, 2


def schedules():
    ser = []            # (kind, tile, start, end)
    t = 0
    for i in range(N):
        ser.append(("L", i, t, t + TL)); t += TL
        ser.append(("C", i, t, t + TC)); t += TC
    pipe = [("L", 0, 0, TL)]
    t = TL
    for i in range(N):
        pipe.append(("C", i, t, t + TC))
        if i + 1 < N:
            pipe.append(("L", i + 1, t, t + TL))
        t += TC if TC >= TL else TL
    return ser, pipe


SER, PIPE = schedules()
T_SER = max(e for *_, e in SER)
T_PIPE = max(e for *_, e in PIPE)
assert T_SER == N * (TL + TC) == 12
assert T_PIPE == TL + TC + (N - 1) * max(TL, TC) == 9

X0, U = 120, 40          # time axis origin and px per us
ROWS = {"ser": 84, "load": 170, "comp": 204}
BH = 28


def doing(sched, t):
    """what runs during the us interval (t-1, t]"""
    return [(k, i) for k, i, s, e in sched if s < t <= e]


def label(items):
    if not items:
        return "done"
    return " + ".join(("load %d" if k == "L" else "compute %d") % i for k, i in sorted(items, key=lambda a: a[0] != "C"))


def draw(t):
    p = Panel()
    p.text(14, 8, "Step 8 · Double buffering: overlap load and compute", 19, bold=True)
    p.text(14, 34, "4 tiles, load 1 µs, compute 2 µs", 14, fill=MUTED)
    for u in range(0, 13):
        x = X0 + u * U
        p.line(x, 66, x, 238, GRID, 0.7)
        p.text(x, 246, str(u), 14, fill=MUTED, anchor="ma")
    p.text(X0 + 12 * U + 2, 262, "µs", 14, fill=MUTED, anchor="ra")
    p.text(10, ROWS["ser"] + BH / 2, "single", 14, bold=True, anchor="lm")
    p.text(10, ROWS["ser"] + BH / 2 + 16, "buffer", 14, bold=True, anchor="lm")
    p.text(10, ROWS["load"] + BH / 2 - 8, "2-stage", 14, bold=True, anchor="lm")
    p.text(10, ROWS["load"] + BH / 2 + 8, "load", 14, fill=AMBER, anchor="lm")
    p.text(10, ROWS["comp"] + BH / 2, "compute", 14, fill=BLUE, anchor="lm")
    for sched, rows in ((SER, ("ser", "ser")), (PIPE, ("load", "comp"))):
        for k, i, s, e in sched:
            if s >= t:
                continue
            ee = min(e, t)
            col = AMBER if k == "L" else BLUE
            y = ROWS[rows[0] if k == "L" else rows[1]]
            full = e <= t
            p.rect(X0 + s * U, y, (ee - s) * U, BH, fill=tint(col, 0.75 if full else 0.35), outline=col, width=1.2)
            if full:
                p.text(X0 + (s + ee) / 2 * U, y + BH / 2, ("L%d" if k == "L" else "C%d") % i, 14, bold=True, anchor="mm", fill=col)
    # time cursor
    p.line(X0 + t * U, 62, X0 + t * U, 240, ROSE, 1.8)
    if t >= T_PIPE:
        p.line(X0 + T_PIPE * U, 160, X0 + T_PIPE * U, 236, ROSE, 1.2)
        p.text(X0 + T_PIPE * U - 8, 150, "2-stage: %d µs" % T_PIPE, 14, bold=True, fill=ROSE, anchor="rb")
    if t >= T_SER:
        p.text(X0 + T_SER * U - 8, ROWS["ser"] - 6, "single buffer: %d µs" % T_SER, 14, bold=True, fill=ROSE, anchor="rb")
    # caption: what runs in the last us
    p.text(14, 292, "t = %d µs   single: %s" % (t, label(doing(SER, t))), 14, fill=TEXT)
    p.text(14, 311, "              2-stage: %s" % label(doing(PIPE, t)), 14, fill=TEXT)
    if t >= T_SER:
        p.text(14, 337, "Every load after tile 0 hides behind compute: 9 µs instead of 12 µs.", 14, fill=MUTED)
    else:
        p.text(14, 337, "While tile i is computed from one stage, tile i+1 loads into the other (cp.async).", 14, fill=MUTED)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    ap.add_argument("--frames-dir", default=None)
    a = ap.parse_args()
    panels = [draw(t) for t in range(1, T_SER + 1)]
    write_all("ch04-dbuf-pipeline", panels, [4, len(panels) - 1], a.out_dir, hold_ms=900, last_ms=3000,
              frames_dir=a.frames_dir)


if __name__ == "__main__":
    main()
