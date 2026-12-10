#!/usr/bin/env python3
"""make_ch03_gifs.py -- animated figures for semantic ch03 (New Ch 04: PTX, SASS & Proxy Memory Model).

  python3 scripts/make_ch03_gifs.py [--out-dir DIR] [--only ID ...] [--frames-dir DIR]

Writes deterministically (Pillow + DejaVu only; values computed & asserted from chapter formulas):
  web/<id>.gif                animated loop (HTML edition)
  figures/<id>.png/.pdf       static keyframe / multi-panel storyboard (PDF/EPUB), 5.75 in wide

ids: ch03-cp-async  ch03-mbarrier  ch03-fig04
"""
import argparse
import math
import os
import sys
import time

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 3
LW, LH = 640, 364
BLUE, AMBER, GREEN, ROSE = (30, 64, 175), (180, 83, 9), (21, 128, 61), (190, 18, 60)
TEXT, MUTED, GRID, CELL, WHITE = (26, 26, 26), (75, 85, 99), (226, 232, 240), (243, 244, 246), (255, 255, 255)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
HOLD, HOLD_LAST = 1200, 2800
_fonts = {}


def exact_font(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fonts:
        path = MONO if mono else (BOLD if bold else FONT)
        _fonts[k] = ImageFont.truetype(path, int(round(size * S)))
    return _fonts[k]


def tint(c, a):
    return tuple(int(round(255 - (255 - v) * a)) for v in c)


class Panel:
    def __init__(self):
        self.im = Image.new("RGB", (LW * S, LH * S), WHITE)
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, fill=None, outline=None, width=1.0):
        self.d.rectangle(
            [x * S, y * S, (x + w) * S - 1, (y + h) * S - 1],
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * S))) if outline else 0,
        )

    def line(self, x1, y1, x2, y2, fill=MUTED, width=1.2):
        self.d.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=fill, width=max(1, int(round(width * S))))

    def arrow(self, x1, y1, x2, y2, fill=MUTED, width=1.6):
        self.line(x1, y1, x2, y2, fill, width)
        a = math.atan2(y2 - y1, x2 - x1)
        h = 7
        pts = [
            (x2, y2),
            (x2 - h * math.cos(a - 0.45), y2 - h * math.sin(a - 0.45)),
            (x2 - h * math.cos(a + 0.45), y2 - h * math.sin(a + 0.45)),
        ]
        self.d.polygon([(px * S, py * S) for px, py in pts], fill=fill)


def put_text(p, x, y, s, size=13, fill=TEXT, bold=False, mono=False, anchor="la"):
    p.d.text((x * S, y * S), str(s), font=exact_font(size, bold, mono), fill=fill, anchor=anchor)


def box(p, x, y, w, h, fill=None, outline=None, width=1.0, label=None, size=15, color=TEXT, bold=False, mono=False):
    p.rect(x, y, w, h, fill=fill, outline=outline, width=width)
    if label is not None:
        put_text(p, x + w / 2, y + h / 2, str(label), size=size, fill=color, bold=bold, mono=mono, anchor="mm")


def width(s, size=15, bold=False, mono=False):
    return exact_font(size, bold, mono).getlength(str(s)) / float(S)


def wrap(text, maxpx, size=14, bold=False, mono=False):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if width(t, size, bold, mono) <= maxpx:
            cur = t
        else:
            out.append(cur)
            cur = w
    out.append(cur)
    return out


def base(title, caption):
    assert width(title, 18, True) <= 616, "title too long: " + title
    p = Panel()
    put_text(p, 14, 8, title, size=18, bold=True)
    if isinstance(caption, list) and all(width(ln, 13.5) <= 612 for ln in caption):
        lines = caption
    else:
        lines = wrap(" ".join(caption) if isinstance(caption, list) else caption, 612, size=13.5)
    assert len(lines) <= 2, "caption over 2 lines: %r" % lines
    for i, ln in enumerate(lines):
        put_text(p, 14, 322 + i * 19, ln, size=13.5, fill=MUTED)
    return p


# ------------------------------------------------------------------ ch03: cp.async groups
def ch03_cp_async():
    """3-stage pipeline, wait_group 2 after the commit."""
    N = 2
    commits_seq = [2, 3, 4, 5]
    assert [c - N for c in commits_seq[1:]] == [1, 2, 3]
    CX0, CY, CW_, CH_ = 36, 100, 100, 54
    frames = []
    steps = [
        ("prologue: issue and commit stages 0 and 1", 2, None, "commit"),
        ("k=0: issue and commit stage 2", 3, 0, "commit"),
        ("k=0: wait_group 2", 3, 0, "wait"),
        ("k=1: issue and commit stage 3", 4, 1, "commit"),
        ("k=1: wait_group 2", 4, 1, "wait"),
        ("k=2: issue and commit stage 4", 5, 2, "commit"),
        ("k=2: wait_group 2", 5, 2, "wait"),
    ]
    for idx, (what, commits, k, kind) in enumerate(steps):
        known_done = (k if kind == "commit" else commits - N) if k is not None else 0
        if kind == "wait":
            cap = [what + ": %d - 2 = %d groups are done, so stage %d has arrived." % (commits, commits - N, k)]
        elif k is None:
            cap = [what + ".", "2 commits so far; no wait yet."]
        else:
            cap = [what + ". The commit closes the copies issued so far into one group."]
        p = base("cp.async groups: a 3-stage pipeline", cap)
        put_text(p, CX0, CY - 26, "committed groups, in order", size=14, fill=MUTED)
        for s in range(5):
            x = CX0 + s * (CW_ + 8)
            if s >= commits:
                box(p, x, CY, CW_, CH_, fill=None, outline=GRID, label="stage %d" % s, size=14, color=GRID)
                continue
            done = s < known_done
            col = GREEN if done else AMBER
            box(p, x, CY, CW_, CH_, fill=tint(col, 0.28), outline=col, width=1.6, label="stage %d" % s, size=14, color=col, bold=True)
            put_text(p, x + CW_ / 2, CY + CH_ + 4, "done" if done else "in flight", size=14, fill=col, anchor="ma")
        if kind == "wait":
            x = CX0 + k * (CW_ + 8)
            p.rect(x - 3, CY - 3, CW_ + 6, CH_ + 6, outline=BLUE, width=2.2)
            put_text(p, x + CW_ / 2, CY + CH_ + 28, "consume stage %d" % k, size=14, fill=BLUE, bold=True, anchor="ma")
        put_text(p, CX0, 232, "cumulative commits = %d" % commits, size=16, bold=True)
        if k is not None and kind == "wait":
            put_text(p, CX0, 258, "k + 3 = %d      done = k + 3 - 2 = k + 1 = %d" % (k + 3, k + 1), size=14, fill=MUTED, mono=True)
        frames.append((p, HOLD_LAST if idx == len(steps) - 1 else HOLD * 1.2))
    return [(p, int(d)) for p, d in frames], [6]


# ------------------------------------------------------------------ ch03: mbarrier
def ch03_mbarrier():
    A = B = 16384
    TOTAL = A + B
    assert TOTAL == 32768 and A - (A + B) == -16384
    frames = []
    CXW = 250

    def counter(p, y, title, val, color):
        box(p, 366, y, CXW, 84, fill=WHITE, outline=color, width=1.6)
        put_text(p, 366 + CXW / 2, y + 8, title, size=14, fill=MUTED, anchor="ma")
        put_text(p, 366 + CXW / 2, y + 54, val, size=22, fill=color, bold=True, anchor="mm")

    def draw(title, cap, arr, tx, event, status, a_landed, b_landed, ok=None, phase_bit="phase bit 0"):
        p = base(title, cap)
        put_text(p, 40, 46, "global memory", size=14, fill=MUTED)
        box(p, 40, 70, 110, 44, fill=None if a_landed else tint(BLUE, 0.28), outline=BLUE, width=1.4, label="A tile", size=14, color=BLUE, bold=True)
        box(p, 40, 124, 110, 44, fill=None if b_landed else tint(AMBER, 0.28), outline=AMBER, width=1.4, label="B tile", size=14, color=AMBER, bold=True)
        put_text(p, 206, 46, "shared memory", size=14, fill=MUTED)
        box(p, 206, 70, 110, 44, fill=tint(BLUE, 0.28) if a_landed else None, outline=BLUE if a_landed else GRID, width=1.4, label="A" if a_landed else None, size=14, color=BLUE, bold=True)
        box(p, 206, 124, 110, 44, fill=tint(AMBER, 0.28) if b_landed else None, outline=AMBER if b_landed else GRID, width=1.4, label="B" if b_landed else None, size=14, color=AMBER, bold=True)
        if a_landed:
            p.arrow(152, 92, 204, 92, BLUE, 1.6)
        if b_landed:
            p.arrow(152, 146, 204, 146, AMBER, 1.6)
        put_text(p, 366, 46, "mbarrier, in shared memory", size=14, fill=MUTED)
        counter(p, 70, "remaining arrivals", str(arr), BLUE)
        counter(p, 164, "tx-count, bytes still to arrive", "{:,} B".format(tx), AMBER)
        yy = 190
        for ln in wrap(event, 300, 14.5, True):
            put_text(p, 40, yy, ln, size=14.5, bold=True)
            yy += 20
        col = GREEN if ok is True else (ROSE if ok is False else MUTED)
        for ln in wrap(status, 310, 15, True):
            put_text(p, 40, yy + 6, ln, size=15, fill=col, bold=True)
            yy += 21
        put_text(p, 40, yy + 10, phase_bit, size=14, fill=MUTED)
        return p

    frames.append((draw("mbarrier: two counters, one phase",
                        ["init(1) sets arrival count to 1 and tx-count to 0 B.",
                         "An A tile and a B tile of 16,384 B each total 32,768 B."],
                        1, 0, "init(1)", "Phase not complete", False, False), HOLD))
    frames.append((draw("One thread registers 1 arrival and 32,768 B",
                        ["arrive.expect_tx 32768: arrivals 1 -> 0, tx-count 0 -> 32,768 B.",
                         "The phase cannot complete while tx-count remains positive."],
                        0, TOTAL, "arrive.expect_tx 32,768 B", "Not complete: tx remains", False, False), HOLD))
    frames.append((draw("The A tile arrives",
                        ["Hardware decrements tx-count by 16,384 B (complete_tx).",
                         "Still waiting for the remaining 16,384 B of B."],
                        0, TOTAL - A, "A arrives: complete_tx 16,384 B", "Not complete", True, False), HOLD))
    frames.append((draw("Valid (expect_tx 32,768 B): B arrives, phase completes",
                        ["With expect_tx 32,768 B (A + B), B brings tx-count to 0 B and flips 0 -> 1.",
                         "The arrival count resets to 1 for the next phase."],
                        1, 0, "B arrives: complete_tx 16,384 B", "Phase complete: yes", True, True, True, "phase bit 0 -> 1"), HOLD * 2.5))
    frames.append((draw("Wrong: register only the A tile (16,384 B)",
                        ["expect_tx 16384 only: tx-count is 16,384 B while both tiles fly."],
                        0, A, "arrive.expect_tx 16,384 B (B forgotten)", "Not complete", False, False, False), HOLD))
    frames.append((draw("A arrives: the phase opens too early",
                        ["tx-count hits 0 B early, so consumers read SMEM before B arrives."],
                        1, 0, "A arrives: complete_tx 16,384 B", "Complete: yes, too early!", True, False, False, "phase bit 0 -> 1"), HOLD * 1.6))
    frames.append((draw("Bug (expect_tx 16,384 B): B arrives, tx-count = -16,384 B",
                        ["Under-registering expect_tx 16,384 B flips early on A; B drives tx-count to -16,384 B",
                         "and corrupts the next phase. Always pass the full byte count to expect_tx."],
                        1, -B, "B arrives: complete_tx 16,384 B", "tx-count = -16,384 B", True, True, False, "phase bit 1"), HOLD_LAST))
    return [(p, int(d)) for p, d in frames], [3, 6]


# ------------------------------------------------------------------ ch03: 7-step proxy timeline (ch03-fig04)
def ch03_proxy_7steps():
    """7-step round-trip across async & generic proxies on a 4,096 B SMEM tile (mlsyscourse mbarrier_tma_timeline style)."""
    TILE_B = 4096
    assert TILE_B == 64 * 64 * 1
    LANES = [
        ("Threads", "generic", BLUE, 64),
        ("SMEM tile", "4,096 B", TEXT, 118),
        ("mbarrier", "tx / phase", AMBER, 172),
        ("TMA copy", "async", GREEN, 226),
    ]
    STEPS = [
        ("①", {0: ("expect_tx", BLUE), 2: ("tx=4096", AMBER), 3: ("TMA load", GREEN)},
         (0, 3, GREEN),
         ["① T0 registers mbarrier.arrive.expect_tx(4,096 B) and",
          "issues the async TMA load (cp.async.bulk)."]),
        ("②", {1: ("async fill", GREEN), 2: ("done_tx", AMBER), 3: ("G2S copy", GREEN)},
         (3, 1, GREEN),
         ["② TMA writes 4,096 B into SMEM via the async proxy",
          "and posts complete_tx(4,096 B) to the mbarrier."]),
        ("③", {0: ("wait(φ=0)", GREEN), 2: ("tx=0 φ→1", AMBER)},
         (2, 0, AMBER),
         ["③ tx-count hits 0 B → phase flips 0→1; try_wait.parity",
          "succeeds (no proxy fence needed on async → generic)."]),
        ("④", {0: ("ld/st.shd", BLUE), 1: ("gen r/w", BLUE)},
         (0, 1, BLUE),
         ["④ Threads read SMEM (ld.shared), compute, and write",
          "results via st.shared (not yet visible to async proxy)."]),
        ("⑤", {0: ("fence.prx", AMBER), 1: ("fenced", AMBER)},
         None,
         ["⑤ Every writing thread runs fence.proxy.async.shared::cta",
          "so its generic SMEM writes become visible to TMA."]),
        ("⑥", {0: ("bar.sync", AMBER), 1: ("published", GREEN)},
         None,
         ["⑥ bar.sync 0 orders all threads' proxy fences before",
          "the single thread (T0) issues the TMA store."]),
        ("⑦", {0: ("T0 store", BLUE), 1: ("async rd", GREEN), 3: ("S2G store", GREEN)},
         (1, 3, GREEN),
         ["⑦ T0 issues TMA store + commit_group, then runs",
          "wait_group.read 0 (+ bar.sync) before reusing SMEM."]),
    ]
    X0, CW, GAP = 108, 71, 4
    BH = 38

    frames = []
    for cur in range(len(STEPS)):
        p = base("Generic vs. async proxy: 7-step round-trip (4,096 B tile)", STEPS[cur][3])
        for c in range(7):
            cx = X0 + c * (CW + GAP) + CW / 2
            active = c == cur
            put_text(p, cx, 44, STEPS[c][0], size=13, fill=TEXT if c <= cur else MUTED, bold=active, anchor="ma")
        for li, (lname, lsub, lcol, ly) in enumerate(LANES):
            put_text(p, 12, ly + 6, lname, size=12.5, fill=lcol, bold=True)
            put_text(p, 12, ly + 22, lsub, size=11, fill=MUTED)
            p.rect(X0 - 2, ly, 7 * (CW + GAP) - 1, BH, fill=CELL, outline=GRID, width=1.0)
        div_x = X0 + 3 * (CW + GAP) - 2.5
        p.line(div_x, 42, div_x, 272, MUTED, 1.4)
        put_text(p, X0 + 1.5 * (CW + GAP) - 2, 276, "async → generic (mbarrier)", size=11.5, fill=GREEN, bold=True, anchor="ma")
        put_text(p, X0 + 5.0 * (CW + GAP), 276, "generic → async (fence.proxy + bar.sync)", size=11.5, fill=BLUE, bold=True, anchor="ma")

        for c in range(cur + 1):
            _, evs, arr, _ = STEPS[c]
            xx = X0 + c * (CW + GAP)
            is_cur = c == cur
            for li, (txt, col) in evs.items():
                ly = LANES[li][3]
                assert width(txt, 11, is_cur) <= CW - 6, f"box overflow: {txt}"
                p.rect(xx, ly + 2, CW, BH - 4,
                       fill=tint(col, 0.28 if is_cur else 0.14),
                       outline=col, width=1.8 if is_cur else 1.1)
                put_text(p, xx + CW / 2, ly + BH / 2, txt, size=11, fill=col if is_cur else TEXT, bold=is_cur, anchor="mm")
            if arr is not None and is_cur:
                l_src, l_dst, acol = arr
                y_src = LANES[l_src][3] + (BH - 2 if l_dst > l_src else 2)
                y_dst = LANES[l_dst][3] + (2 if l_dst > l_src else BH - 2)
                p.arrow(xx + CW / 2, y_src, xx + CW / 2, y_dst, acol, 1.8)
        frames.append((p, HOLD_LAST if cur == 6 else int(HOLD * 1.4)))

    return frames, [2, 6]


GIFS = {
    "ch03-cp-async": ch03_cp_async,
    "ch03-mbarrier": ch03_mbarrier,
    "ch03-fig04": ch03_proxy_7steps,
}


def write(fid, frames, keys, out_dir, frames_dir):
    if isinstance(keys, int):
        keys = [keys]
    ims = [p.im.resize((960, 546), Image.LANCZOS) for p, _ in frames]
    durs = [int(d) for _, d in frames]
    durs[-1] = max(durs[-1], HOLD_LAST)
    sheet = Image.new("RGB", (960, 546 * len(ims)))
    for i, f in enumerate(ims):
        sheet.paste(f, (0, 546 * i))
    pal = sheet.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in ims]
    gif = os.path.join(out_dir, "web", fid + ".gif")
    os.makedirs(os.path.dirname(gif), exist_ok=True)
    q[0].save(gif, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True, disposal=1)

    kims = [frames[k][0].im.resize((1280, 728), Image.LANCZOS) for k in keys]
    strip = Image.new("RGB", (1280, len(kims) * 728 + 6 * (len(kims) - 1)), (203, 213, 225))
    for i, kf in enumerate(kims):
        strip.paste(kf, (0, i * (728 + 6)))
    fig = os.path.join(out_dir, "figures")
    os.makedirs(fig, exist_ok=True)
    strip.save(os.path.join(fig, fid + ".png"), optimize=True)
    strip.save(os.path.join(fig, fid + ".pdf"), "PDF", resolution=1280 / 5.75, creationDate=time.gmtime(0), modDate=time.gmtime(0))
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
        for i, f in enumerate(ims):
            f.save(os.path.join(frames_dir, "%s-%02d.png" % (fid, i)))
    print("%-24s %2d frames  %7d bytes  keyframes %s" % (fid, len(ims), os.path.getsize(gif), keys))


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=ROOT)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--frames-dir", default=None)
    a = ap.parse_args()
    for fid, fn in GIFS.items():
        if a.only and fid not in a.only:
            continue
        frames, keys = fn()
        write(fid, frames, keys, a.out_dir, a.frames_dir)


if __name__ == "__main__":
    main()
