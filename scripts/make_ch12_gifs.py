#!/usr/bin/env python3
"""make_ch12_gifs.py -- Chapter 14 (formerly Ch 12) animations & lab keyframe generator.

Generates:
  - ch12-fig02:               4-GPU ring all-reduce ([1..4000] -> [1111..4444]) + B300 NVLink 5 720 GB/s -> 4.86 ms
  - ch12-fifo-overlap:        §5.2 two-stream FIFO backward/all-reduce overlap (10 ms compute; 6 ms -> 46 ms, 12 ms -> 58 ms)
  - ch12-pp-schedule:         GPipe (p=4, m=4) vs 1F1B (p=4, m=8) pipeline schedule
  - ch12-continuous-batching: Static vs continuous 3-slot decode batching (7/12 = 58.3% vs 12/12)
  - ch12-paged-kv:            PagedAttention block table L0->P7, L1->P1, L2->P3 over P0..P7 + OPT-13B waste comparison
  - ch12-fig04 (static):      Default c818 preset (70B / 64 B300 GPUs, tp=8, pp=1, dp=8, ZeRO-1) static SVG/PNG/PDF

  python3 scripts/make_ch12_gifs.py [--out-dir DIR]
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gifkit import *

# ---------------------------------------------------------------- Ring AllReduce + B300 algbw/busbw (ch12-fig02)
RING_INIT = [
    [1, 2, 3, 4],
    [10, 20, 30, 40],
    [100, 200, 300, 400],
    [1000, 2000, 3000, 4000],
]


def simulate_ring_allreduce():
    """Exact 4-GPU ring all-reduce state after each of the 3 reduce-scatter + 3 all-gather steps."""
    n = 4
    state = [list(r) for r in RING_INIT]
    states = [([list(r) for r in state], None, "init")]
    # Reduce-scatter: in step s in {0,1,2}, GPU g sends chunk (g - s) % 4 to GPU (g + 1) % 4, which adds it
    for s in range(n - 1):
        nxt = [list(r) for r in state]
        active = {}
        for g in range(n):
            c = (g - s) % n
            dst = (g + 1) % n
            nxt[dst][c] = state[dst][c] + state[g][c]
            active[(dst, c)] = "rs"
        state = nxt
        states.append(([list(r) for r in state], active, "rs%d" % (s + 1)))
    # Verify owner shards after 3 reduce-scatter steps: GPU 3 owns c0=1111, GPU 0 owns c1=2222, GPU 1 owns c2=3333, GPU 2 owns c3=4444
    assert state[3][0] == 1111 and state[0][1] == 2222 and state[1][2] == 3333 and state[2][3] == 4444
    # All-gather: owner chunk (g + 1) % 4 starts at GPU g; in step s in {0,1,2}, GPU g sends chunk (g + 1 - s) % 4 to (g + 1) % 4
    for s in range(n - 1):
        nxt = [list(r) for r in state]
        active = {}
        for g in range(n):
            c = (g + 1 - s) % n
            dst = (g + 1) % n
            nxt[dst][c] = state[g][c]
            active[(dst, c)] = "ag"
        state = nxt
        states.append(([list(r) for r in state], active, "ag%d" % (s + 1)))
    assert all(r == [1111, 2222, 3333, 4444] for r in state)
    return states


def draw_ring_state(p, state, active, phase_tag):
    p.text(14, 44, "4-GPU ring state (chunks c0..c3 circulate right in parallel; S/4 per link per step)", 13, fill=MUTED)
    # 4 GPU cards arranged horizontally or 2x2 ring; 4 rows x 4 chunk cells is super crisp and readable!
    # Left: GPU labels + 4 chunk boxes; Right: ring topology mini-diagram
    gx0, gy0, cw, ch = 92, 74, 72, 38
    for c in range(4):
        p.text(gx0 + c * (cw + 6) + cw / 2, gy0 - 6, "chunk %d" % c, 13, fill=MUTED, anchor="mb")
    owners = {3: 0, 0: 1, 1: 2, 2: 3}
    for g in range(4):
        y = gy0 + g * (ch + 16)
        p.box(14, y, 68, ch, "GPU %d" % g, fill=tint(GREEN, 0.14), outline=GREEN, bold=True, size=13)
        for c in range(4):
            x = gx0 + c * (cw + 6)
            val = state[g][c]
            is_done = val in (1111, 2222, 3333, 4444) and (
                phase_tag.startswith("ag") or (phase_tag == "rs3" and owners[g] == c)
            )
            act = active.get((g, c)) if active else None
            if act == "rs":
                fl, ol, bd = tint(AMBER, 0.24), AMBER, True
            elif act == "ag":
                fl, ol, bd = tint(BLUE, 0.24), BLUE, True
            elif is_done:
                fl, ol, bd = tint(GREEN, 0.20), GREEN, True
            else:
                fl, ol, bd = WHITE, GRID, False
            p.box(x, y, cw, ch, str(val), fill=fl, outline=ol, bold=bd, mono=True, size=13)

    # Right side: compact 4-GPU ring + step counter badge
    rx, ry = 432, 76
    p.rrect(rx, ry, 194, 202, fill=CELL, outline=GRID, width=1.0, r=6)
    p.text(rx + 97, ry + 16, "Active parallel links", 13, bold=True, anchor="mm")
    nodes = [(rx + 46, ry + 58, "G0"), (rx + 148, ry + 58, "G1"), (rx + 148, ry + 146, "G2"), (rx + 46, ry + 146, "G3")]
    col = AMBER if phase_tag.startswith("rs") else (BLUE if phase_tag.startswith("ag") else MUTED)
    if phase_tag != "init":
        p.arrow(rx + 70, ry + 58, rx + 124, ry + 58, col, 1.8)
        p.arrow(rx + 148, ry + 80, rx + 148, ry + 124, col, 1.8)
        p.arrow(rx + 124, ry + 146, rx + 70, ry + 146, col, 1.8)
        p.arrow(rx + 46, ry + 124, rx + 46, ry + 80, col, 1.8)
    for nx, ny, lbl in nodes:
        p.box(nx - 22, ny - 18, 44, 36, lbl, fill=WHITE, outline=GREEN, bold=True, size=13)
    badge = {
        "init": "0 / 6 steps",
        "rs1": "RS step 1 / 3",
        "rs2": "RS step 2 / 3",
        "rs3": "RS step 3 / 3 (shards)",
        "ag1": "AG step 4 / 6",
        "ag2": "AG step 5 / 6",
        "ag3": "AG step 6 / 6 (done)",
    }[phase_tag]
    p.text(rx + 97, ry + 184, badge, 13, bold=True, fill=col, anchor="mm")


def ring_allreduce_b300():
    states = simulate_ring_allreduce()
    # Verify B300 NVLink 5 numbers: S = 2e9 B, N = 8 GPUs, B_link = 720e9 B/s (900 * 0.8)
    S_bytes, N_gpus, B_nv = 2e9, 8, 720e9
    sent_per_gpu = 2 * (N_gpus - 1) / N_gpus * S_bytes  # 3.5e9 B
    t_ms = sent_per_gpu / B_nv * 1e3                     # 4.8611 ms
    algbw = (S_bytes / (t_ms * 1e-3)) / 1e9              # 411.43 GB/s
    busbw = algbw * (2 * (N_gpus - 1) / N_gpus)          # 720.0 GB/s
    assert abs(sent_per_gpu - 3.5e9) < 1 and abs(t_ms - 4.8611) < 1e-3 and abs(busbw - 720.0) < 1e-6

    caps = {
        "init": ["Initial vectors on 4 GPUs: [1..4], [10..40], [100..400], [1000..4000].",
                 "Ring all-reduce runs 3 reduce-scatter steps + 3 all-gather steps (1.5 S sent/GPU)."],
        "rs1": ["Reduce-scatter step 1/3: each GPU sends 1 chunk right and adds incoming values.",
                "Chunk 0 on GPU 1 becomes 1 + 10 = 11; all 4 NVLink hops transfer S/4 in parallel."],
        "rs2": ["Reduce-scatter step 2/3: partial sums advance one hop right.",
                "GPU 2 chunk 0 = 11 + 100 = 111; GPU 3 chunk 1 = 20 + 200 + 2000 = 2220."],
        "rs3": ["Reduce-scatter step 3/3 complete: each GPU now owns 1/4 of the final sum.",
                "Shards: GPU 3 = 1111, GPU 0 = 2222, GPU 1 = 3333, GPU 2 = 4444 (ZeRO state)."],
        "ag1": ["All-gather step 4/6: each GPU forwards its finished shard right without adding.",
                "1111 copies to GPU 0, 2222 to GPU 1, 3333 to GPU 2, 4444 to GPU 3."],
        "ag2": ["All-gather step 5/6: completed shards advance a second hop around the ring.",
                "Every GPU now holds 3 of the 4 reduced chunks."],
        "ag3": ["All-gather step 6/6 complete: all 4 GPUs hold [1111, 2222, 3333, 4444].",
                "Total traffic per GPU: 2(N−1)/N · S = 6/4 · S = 1.5 S across 6 parallel steps."],
    }
    fr = []
    for st, act, tag in states:
        p = Panel("Ring AllReduce: 3 Reduce-Scatter + 3 All-Gather Steps", caps[tag])
        draw_ring_state(p, st, act, tag)
        fr.append((p, 2400 if tag in ("init", "rs3", "ag3") else 1600))

    # Final summary frame: B300 NVLink 5 (720 GB/s) algbw vs busbw
    p = Panel(
        "B300 NVLink 5 Sizing: S = 2 × 10^9 B Across N = 8 GPUs",
        [
            "B300 NVLink 5 rate: 900 × 0.8 = 720 GB/s/GPU (vs 40 GB/s IB -> 87.5 ms).",
            "busbw = algbw × 1.75 = 720.0 GB/s confirms 100% link efficiency.",
        ],
    )
    p.rrect(20, 56, 600, 74, fill=CELL, outline=GRID, width=1.0, r=6)
    p.text(34, 70, "Bytes sent per GPU = 2(N − 1)/N · S = (14 / 8) × 2 × 10^9 B = 3.5 × 10^9 B", 13, bold=True)
    p.text(34, 98, "Ideal B300 NVLink 5 time = 3.5 × 10^9 B / (720 × 10^9 B/s) = 4.86 ms", 14, bold=True, fill=BLUE)

    # Bar comparison: algbw vs busbw
    p.text(20, 152, "algbw = S / t", 13, bold=True)
    w_alg = int(250 * (algbw / 720.0))
    p.rect(198, 144, w_alg, 30, fill=tint(BLUE, 0.30), outline=BLUE, width=1.2)
    p.text(198 + w_alg + 10, 159, "411.4 GB/s (S / t)", 13, anchor="lm")

    p.text(20, 200, "busbw = algbw × 1.75", 13, bold=True)
    p.rect(198, 192, 250, 30, fill=tint(GREEN, 0.30), outline=GREEN, width=1.2)
    p.text(458, 207, "720.0 GB/s (100%)", 13, bold=True, fill=GREEN, anchor="lm")

    p.rrect(20, 244, 600, 58, fill=tint(AMBER, 0.12), outline=AMBER, width=1.0, r=6)
    p.text(320, 263, "Correction factor f_corr = 2(N − 1)/N = 1.75 at N = 8  (0.00 at N = 1)", 13, bold=True, fill=AMBER, anchor="mm")
    p.text(320, 285, "Wall time stays t = S / algbw = 4.86 ms; busbw normalizes link utilization", 13, fill=TEXT, anchor="mm")
    fr.append((p, 3400))
    return fr


# ---------------------------------------------------------------- FIFO Overlap Timeline (§5.2, ch12-fifo-overlap)
def fifo_schedule(comp, comm):
    ready = finish = 0
    out = []
    for i, (c, k) in enumerate(zip(comp, comm)):
        c_start = ready
        ready += c
        k_start = max(ready, finish)
        finish = k_start + k
        out.append((i + 1, c_start, ready, k_start, finish))
    return out, sum(comp) + sum(comm), max(sum(comp), finish)


SCHED_FAST, SER_FAST, OVL_FAST = fifo_schedule([10] * 4, [6] * 4)
SCHED_SLOW, SER_SLOW, OVL_SLOW = fifo_schedule([10] * 4, [12] * 4)
assert (SER_FAST, OVL_FAST) == (64, 46) and (SER_SLOW, OVL_SLOW) == (88, 58)


def draw_fifo_panel(p, title, sched, upto, max_ms, serial_ms, ovl_ms, comm_ms, cap):
    x0, w_px = 118, 492
    sx = lambda ms: x0 + ms / max_ms * w_px
    p.text(14, 44, "Recurrence: finish_i = max(ready_i, finish_{i-1}) + comm_i   (4 buckets × 10 ms backward)", 13, fill=MUTED)

    # Time axis
    for ms in range(0, max_ms + 1, 10):
        tx = sx(ms)
        p.line(tx, 76, tx, 214, fill=GRID, width=0.8)
        p.text(tx, 222, "%d" % ms, 13, fill=MUTED, anchor="mt")
    p.text(x0 + w_px, 240, "time (ms)", 13, fill=MUTED, anchor="rt")

    # Actor lane headers
    p.text(108, 108, "Compute", 13, bold=True, anchor="rm")
    p.text(108, 124, "stream", 13, fill=MUTED, anchor="rm")
    p.text(108, 176, "FIFO comm", 13, bold=True, anchor="rm")
    p.text(108, 192, "stream", 13, fill=MUTED, anchor="rm")

    p.rect(x0, 92, w_px, 40, fill=CELL, outline=GRID, width=0.8)
    p.rect(x0, 160, w_px, 40, fill=CELL, outline=GRID, width=0.8)
    if upto == len(sched):
        # Draw 40 ms compute-end marker behind boxes so it never strikes through box labels
        p.line(sx(40), 78, sx(40), 212, fill=MUTED, width=1.2)

    for idx, cs, ce, ks, ke in sched[:upto]:
        p.box(sx(cs), 94, sx(ce) - sx(cs) - 1, 36, "bwd %d" % idx, fill=tint(BLUE, 0.24), outline=BLUE, bold=True, size=13)
        is_tail = ke > 40
        col = AMBER if not is_tail else ROSE
        p.box(sx(ks), 162, sx(ke) - sx(ks) - 1, 36, "AR %d" % idx, fill=tint(col, 0.24), outline=col, bold=True, size=13)
        # Ready trigger arrow from end of bwd_i to start of AR_i
        p.arrow(sx(ce), 132, sx(ks) + 2, 160, MUTED, 1.1)

    if upto == len(sched):
        # Highlight exposed tail past 40 ms
        exp_ms = ovl_ms - 40
        p.rrect(20, 260, 600, 50, fill=CELL, outline=GRID, width=1.0, r=6)
        p.text(
            320,
            285,
            "Serial: %d ms  |  Overlapped: %d ms  |  Exposed tail: %d ms  (%.1f%% faster)"
            % (serial_ms, ovl_ms, exp_ms, (1.0 - ovl_ms / serial_ms) * 100.0),
            14,
            bold=True,
            fill=GREEN if comm_ms == 6 else AMBER,
            anchor="mm",
        )


def fifo_overlap():
    fr = []
    for k in range(1, 5):
        cap = [
            "Case (b) Fast link (6 ms < 10 ms): AR %d runs %d -> %d ms (ready_%d = %d ms)."
            % (k, k * 10, k * 10 + 6, k, k * 10),
            "Communication finishes before the next bucket is ready; only the final 6 ms is exposed.",
        ]
        p = Panel("Two-Stream FIFO Overlap — Case (b): 6 ms AllReduce / Bucket", cap)
        draw_fifo_panel(p, "Case (b)", SCHED_FAST, k, 60, SER_FAST, OVL_FAST, 6, cap)
        fr.append((p, 1700))
    cap_b = [
        "Case (b) complete: 40 ms compute + 6 ms final bucket = 46 ms (vs 64 ms serial).",
        "Buckets 1–3 hide completely behind bwd 2–4.",
    ]
    p = Panel("Two-Stream FIFO Overlap — Case (b): 6 ms AllReduce -> 46 ms", cap_b)
    draw_fifo_panel(p, "Case (b)", SCHED_FAST, 4, 60, SER_FAST, OVL_FAST, 6, cap_b)
    fr.append((p, 2600))

    for k in range(1, 5):
        _, _, ce, ks, ke = SCHED_SLOW[k - 1]
        cap = [
            "Case (a) Slow link (12 ms > 10 ms): bucket %d ready %d ms, runs %d -> %d ms."
            % (k, ce, ks, ke),
            "FIFO order delays each transfer until finish_{i-1}; comm stream stays busy.",
        ]
        p = Panel("Two-Stream FIFO Overlap — Case (a): 12 ms AllReduce / Bucket", cap)
        draw_fifo_panel(p, "Case (a)", SCHED_SLOW, k, 60, SER_SLOW, OVL_SLOW, 12, cap)
        fr.append((p, 1700))
    cap_a = [
        "Case (a) complete: ready_1 (10 ms) + 4 × 12 ms = 58 ms (18 ms exposed vs 88 ms serial).",
        "Even when comm > compute, FIFO overlap saves 30 ms over sequential execution.",
    ]
    p = Panel("Two-Stream FIFO Overlap — Case (a): 12 ms AllReduce -> 58 ms", cap_a)
    draw_fifo_panel(p, "Case (a)", SCHED_SLOW, 4, 60, SER_SLOW, OVL_SLOW, 12, cap_a)
    fr.append((p, 3000))
    return fr


# ---------------------------------------------------------------- PP
P = 4


def gpipe(m):
    return [[("mb%d" % (t - s)) if 1 <= t - s <= m else "·" for t in range(1, m + P)] for s in range(P)]


def one_f_one_b(m):
    ops = []
    for s in range(P):
        warm = P - s
        seq = ["F%d" % i for i in range(1, warm + 1)]
        nf, nb = warm, 0
        while nb < m:
            seq.append("B%d" % (nb + 1)); nb += 1
            if nf < m:
                seq.append("F%d" % (nf + 1)); nf += 1
        ops.append(seq)
    done = {}                       # (stage, op) -> slot
    sched = [[] for _ in range(P)]
    ptr = [0] * P
    last = [0] * P
    t = 0
    while any(ptr[s] < len(ops[s]) for s in range(P)):
        t += 1
        for s in range(P):
            if ptr[s] >= len(ops[s]):
                continue
            op = ops[s][ptr[s]]
            kind, i = op[0], op[1:]
            if kind == "F":
                dep = (s - 1, op) if s > 0 else None
            else:
                dep = (s + 1, op) if s < P - 1 else (s, "F" + i)
            if dep is None or (dep in done and done[dep] < t):
                done[(s, op)] = t
                ptr[s] += 1
    grid = [["·"] * t for _ in range(P)]
    for (s, op), slot in done.items():
        grid[s][slot - 1] = op
    return grid


TEXT_1F1B = """F1 F2 F3 F4 · · · B1 F5 B2 F6 B3 F7 B4 F8 B5 · B6 · B7 · B8
· F1 F2 F3 · · B1 F4 B2 F5 B3 F6 B4 F7 B5 F8 B6 · B7 · B8 ·
· · F1 F2 · B1 F3 B2 F4 B3 F5 B4 F6 B5 F7 B6 F8 B7 · B8 · ·
· · · F1 B1 F2 B2 F3 B3 F4 B4 F5 B5 F6 B6 F7 B7 F8 B8 · · ·""".split("\n")
TEXT_GPIPE = """mb1 mb2 mb3 mb4 · · ·
· mb1 mb2 mb3 mb4 · ·
· · mb1 mb2 mb3 mb4 ·
· · · mb1 mb2 mb3 mb4""".split("\n")
G1 = one_f_one_b(8)
assert [" ".join(r) for r in G1] == TEXT_1F1B, "1F1B simulation differs from the text table"
G0 = gpipe(4)
assert [" ".join(r) for r in G0] == TEXT_GPIPE
assert sum(c == "·" for r in G0 for c in r) == 12 and sum(c == "·" for r in G1 for c in r) == 24   # 12/28 and 6 per stage x 4


def pp_grid(p, grid, upto):
    """Reveal one time slot at a time. A dot means idle, a blank means future."""
    n = len(grid[0])
    x0, cw = 76, 550 / n
    live = 0
    p.text(64, 68, "Slot", 13, anchor="rm", fill=MUTED)
    p.text(64, 255, "Live", 13, anchor="rm", bold=True)
    for s in range(P):
        p.text(64, 96 + s * 36, f"Stage {s + 1}", 13, anchor="rm", fill=MUTED)
    for t in range(n):
        x = x0 + t * cw
        cx = x + (cw - 2) / 2
        current = t == upto - 1
        if current:
            p.rect(x, 57, cw - 2, 21, fill=TEXT)
        p.text(cx, 68, str(t + 1), 13, anchor="mm", fill=WHITE if current else MUTED, bold=current)
        for s in range(P):
            y = 80 + s * 36
            op = grid[s][t]
            if t >= upto:
                p.rect(x, y, cw - 2, 32, fill=WHITE, outline=GRID)
            elif op == "·":
                p.box(x, y, cw - 2, 32, op, fill=CELL, outline=GRID, color=MUTED, size=17, bold=True)
            else:
                color = AMBER if op.startswith("B") else BLUE
                p.box(x, y, cw - 2, 32, op, fill=color if current else tint(color, 0.12),
                      outline=color, color=WHITE if current else TEXT, bold=current)
        if t < upto:
            # Stage 1 saves activations on each forward and frees them on its backward.
            op = grid[0][t]
            if op != "·":
                live += -1 if op.startswith("B") else 1
            assert 0 <= live <= P
            if live:
                p.rect(x, 266 - 10 * live, cw - 2, 10 * live, fill=BLUE if current else tint(BLUE, 0.34))
            p.text(cx, 280, str(live), 13, anchor="mm", bold=current)
    p.line(x0, 266, 624, 266, MUTED)
    p.text(x0, 302, "Live = microbatches with saved activations on stage 1", 13, fill=MUTED, anchor="lm")
    if grid is G1 and upto == n:
        assert live == 0


def pp():
    frames = []
    for grid, title in [(G0, "GPipe forward   /   4 microbatches"), (G1, "1F1B   /   8 microbatches")]:
        n = len(grid[0])
        for slot in range(1, n + 1):
            if grid is G0:
                caption = ["The first microbatch reaches stage 4 in slot 4.",
                           "Each dot marks an idle stage. Blank cells are future slots."]
                if slot >= 5:
                    caption = ["Stage 1 keeps the activations of all four microbatches.",
                               "Across the full pass, 12 of 28 stage slots are idle (43%)."]
            elif slot <= 4:
                caption = ["Stage 1 starts four forwards while stage 4 waits for its first input.",
                           "F and B denote forward and backward. The number identifies the microbatch."]
            elif slot <= 8:
                caption = ["B1 travels back from stage 4 to stage 1 in slots 5–8.",
                           "Stage 1 releases its first saved activation after B1."]
            elif slot <= 15:
                caption = ["Stage 1 alternates forward and backward passes.",
                           "At eight microbatches, stage 1 saves at most four at once. GPipe saves eight."]
            else:
                caption = ["The last backward reaches stage 1 in slot 22. Each stage idles for 6 of 22 slots.",
                           "With eight microbatches, GPipe also spends 27% of its slots idle."]
            p = Panel(title, caption)
            p.text(625, 18, f"Slot {slot} of {n}", 15, anchor="rm", bold=True, fill=BLUE)
            p.line(14, 42, 626, 42, GRID)
            pp_grid(p, grid, slot)
            hold = 3200 if slot == n else 1900 if slot in (1, 4, 8, 15) else 400
            frames.append((p, hold))
    return frames


# ---------------------------------------------------------------- continuous batching
CONT = [["A", "D", "D", "F"], ["B", "B", "B", "B"], ["C", "C", "E", "E"]]     # text table, one row per slot
STAT = [["A", "·", "·", "·"], ["B", "B", "B", "B"], ["C", "C", "·", "·"]]
assert sum(c != "·" for r in STAT for c in r) == 7 and sum(c != "·" for r in CONT for c in r) == 12
assert round(7 / 12 * 100, 1) == 58.3
CLR = {"A": BLUE, "B": AMBER, "C": GREEN, "D": BLUE, "E": GREEN, "F": AMBER}


def batch_grid(p, x0, grid, upto, title):
    p.text(x0 + 4 * 54 / 2, 62, title, 15, bold=True, anchor="mb")
    for s in range(3):
        p.text(x0 - 6, 90 + s * 52 + 20, "slot %d" % (s + 1), 13, anchor="rm", fill=MUTED)
        for t in range(4):
            x, y = x0 + t * 54, 90 + s * 52
            if t >= upto:
                p.rect(x, y, 50, 40, fill=WHITE, outline=GRID, width=0.8)
                continue
            c = grid[s][t]
            if c == "·":
                p.box(x, y, 50, 40, "idle", fill=WHITE, outline=ROSE, color=ROSE, width=1.0, size=13)
            else:
                p.box(x, y, 50, 40, c, fill=tint(CLR[c], 0.22), outline=CLR[c], bold=True, size=15)
    for t in range(4):
        p.text(x0 + t * 54 + 25, 82, "it %d" % (t + 1), 13, anchor="mb", fill=MUTED)


def batching():
    T = "Static vs continuous batching, 3 slots"
    fr = []
    p = Panel(T, ["Requests A, B and C have 1, 4 and 2 tokens left; D, E, F are waiting.", "Each iteration decodes one token for every request in a slot."])
    batch_grid(p, 70, STAT, 0, "static")
    batch_grid(p, 370, CONT, 0, "continuous")
    fr.append((p, 2200))
    for it in range(1, 5):
        cap = {1: ["Iteration 1: A, B, C each produce a token. A is now finished.", ""],
               2: ["Iteration 2: static leaves A's slot idle until B finishes.", "Continuous admits D into the slot at the iteration boundary."],
               3: ["Iteration 3: C is finished. Static idles slot 3; continuous admits E.", ""],
               4: ["Iteration 4: B finishes. Continuous has used every slot-step; F took slot 1.", ""]}[it]
        p = Panel(T, [c for c in cap if c])
        batch_grid(p, 70, STAT, it, "static")
        batch_grid(p, 370, CONT, it, "continuous")
        fr.append((p, 2000))
    p = Panel(T, ["4 iterations × 3 slots = 12 slot-steps. Static: 1 + 4 + 2 = 7 tokens, 7/12 = 58.3%.", "Continuous: all 12 slot-steps hold a token (in practice bounded by KV capacity, prefill)."])
    batch_grid(p, 70, STAT, 4, "static")
    batch_grid(p, 370, CONT, 4, "continuous")
    p.text(70 + 108, 285, "7 / 12 = 58.3%", 17, bold=True, anchor="mm", fill=ROSE)
    p.text(370 + 108, 285, "12 / 12 slot-steps", 17, bold=True, anchor="mm", fill=GREEN)
    fr.append((p, 3200))
    return fr


# ---------------------------------------------------------------- paged KV
BLK, TOK_B = 16, 819200
PHYS = [7, 1, 3]                       # matches ch12-fig03: L0 -> P7, L1 -> P1, L2 -> P3
REQ_B_BLOCKS = {0, 2, 6}               # interleaved Request B blocks matching ch12-fig03
assert math.ceil(40 / BLK) == 3 and (3 * BLK - 40) == 8 and 8 * TOK_B == 6553600 and 2008 * TOK_B == 1644953600
assert abs(2008 * TOK_B / 2 ** 30 - 1.53) < 0.01 and 8 * TOK_B / 2 ** 20 == 6.25 and 2008 // 8 == 251


def ortho_arrow(p, pts, color=BLUE, width=1.4):
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        p.line(x1, y1, x2, y2, fill=color, width=width)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    p.arrow(x1, y1, x2, y2, fill=color, width=width)


def paged_frame(n, cap, final=False):
    p = Panel("PagedAttention: Logical KV -> Block Table -> Physical HBM Pool", cap)
    nb = math.ceil(n / BLK)
    p.text(14, 48, "logical KV (req A)", 13, fill=MUTED)
    p.text(196, 48, "block table (req A)", 13, fill=MUTED)
    p.text(396, 48, "physical HBM pool (P0–P7)", 13, fill=MUTED)

    # Physical pool: 2 rows x 4 columns (P0..P3 top row y=108..150, P4..P7 bottom row y=190..232)
    # Matches ch12-fig03: P0·B, P1·A, P2·B, P3·A, P4 free, P5 free, P6·B, P7·A
    pool_xy = {}
    for k in range(8):
        x = 396 + (k % 4) * 58
        y = 108 + (k // 4) * 82
        pool_xy[k] = (x, y)
        if k in REQ_B_BLOCKS:
            p.rect(x, y, 50, 42, fill=tint(AMBER, 0.20), outline=AMBER, width=1.1)
            p.text(x + 25, y + 14, "P%d" % k, 13, bold=True, anchor="mm", fill=TEXT)
            p.text(x + 25, y + 31, "req B", 13, anchor="mm", fill=AMBER)
        else:
            p.rect(x, y, 50, 42, fill=CELL, outline=GRID, width=1.0)
            p.text(x + 25, y + 14, "P%d" % k, 13, anchor="mm", fill=MUTED)
            p.text(x + 25, y + 31, "free", 13, anchor="mm", fill=MUTED)

    # Non-crossing orthogonal routes from Block Table rows to P7, P1, P3:
    #   b=0 (L0 -> P7): up to y=76, across top to right margin x=632, down to P7 right edge (622, 211)
    #   b=1 (L1 -> P1): up to y=92, across to P1 top center (479, 108)
    #   b=2 (L2 -> P3): into middle channel y=169, across to P3 bottom center (595, 150)
    for b in range(nb):
        filled = min(BLK, n - b * BLK)
        lx, ly = 14, 94 + b * 68
        p.text(lx, ly - 3, "L%d" % b, 13, bold=True, fill=BLUE, anchor="lb")
        for j in range(BLK):
            cx, cy = lx + (j % 8) * 16, ly + (j // 8) * 16
            on = j < filled
            p.rect(cx, cy, 15, 15, fill=tint(BLUE, 0.35) if on else WHITE, outline=BLUE if on else GRID, width=0.8)

        k = PHYS[b]
        ty = ly + 2
        p.box(196, ty, 96, 28, "L%d → P%d" % (b, k), fill=WHITE, outline=BLUE, bold=True, size=13)
        p.text(298, ty + 14, "%d/%d" % (filled, BLK), 13, anchor="lm", fill=TEXT)

        px, py = pool_xy[k]
        p.rect(px, py, 50, 42, fill=WHITE, outline=BLUE, width=1.6)
        p.rect(px + 1, py + 1, (50 - 2) * filled / BLK, 40, fill=tint(BLUE, 0.32))
        p.text(px + 25, py + 14, "P%d" % k, 13, bold=True, anchor="mm", fill=TEXT)
        p.text(px + 25, py + 31, "A · L%d" % b, 13, bold=True, anchor="mm", fill=BLUE)

        sy = ty + 14
        if b == 0:
            ortho_arrow(p, [(342, sy), (358, sy), (358, 74), (633, 74), (633, py + 21), (px + 51, py + 21)], BLUE, 1.4)
        elif b == 1:
            ortho_arrow(p, [(342, sy), (372, sy), (372, 90), (px + 25, 90), (px + 25, py - 1)], BLUE, 1.4)
        else:
            ortho_arrow(p, [(342, sy), (384, sy), (384, 169), (px + 25, 169), (px + 25, py + 43)], BLUE, 1.4)
    return p


def paged():
    fr = []
    steps = [(16, ["16 tokens fill L0 -> P7 (16/16). Request A owns one physical block", "alongside Request B's blocks (P0, P2, P6)."]),
             (17, ["Token 17 allocates free block P1: the block table records L1 -> P1 (1/16)", "without moving existing KV data."]),
             (32, ["Tokens 17–32 fill L1 -> P1 (16/16). Logical blocks L0, L1 map cleanly", "to non-contiguous physical blocks P7, P1."]),
             (33, ["Token 33 allocates free block P3, adding row L2 -> P3 (1/16) to the table."]),
             (40, ["At 40 tokens: ceil(40/16) = 3 blocks (48 slots) via L0->P7, L1->P1, L2->P3.", "Only final block P3 has 8 unused slots."])]
    for n, cap in steps:
        fr.append((paged_frame(n, cap), 2200))
    p = Panel("OPT-13B at 40 tokens: 819,200 B per token", ["Static reservation of 2048 slots wastes 2008 × 819,200 B = 1,644,953,600 B = 1.53 GiB;", "paging wastes 8 × 819,200 B = 6,553,600 B = 6.25 MiB, about 251× less."])
    p.box(60, 80, 520, 36, "static: 2048 reserved slots, 40 used", fill=tint(ROSE, 0.12), outline=ROSE)
    p.rect(60, 80, 520 * 40 / 2048 + 2, 36, fill=tint(BLUE, 0.35), outline=BLUE)
    p.text(320, 140, "wasted: 2008 slots = 1.53 GiB", 17, fill=ROSE, bold=True, anchor="mm")
    p.box(60, 190, 520, 36, "", fill=WHITE, outline=BLUE)
    p.rect(60, 190, 520 * 40 / 48, 36, fill=tint(BLUE, 0.35), outline=BLUE)
    p.text(60 + 520 * 44 / 48, 208, "8", 13, fill=ROSE, anchor="mm", bold=True)
    p.text(320, 250, "paged: 3 blocks (48 slots), 8 wasted = 6.25 MiB", 17, fill=BLUE, bold=True, anchor="mm")
    fr.append((p, 3400))
    return fr


def build_fig04_static(out_dir):
    """Render default c818 preset of web/ch12-fig04.html into figures/ch12-fig04.{svg,png,pdf} (pure Pillow + SVG)."""
    # Verify exact c818 arithmetic matching web/ch12-fig04.html
    GIB = 1.073741824
    P_b, W, tp, pp, dp = 70e9, 64, 8, 1, 8
    shard = P_b / (tp * pp)  # 8.75e9 params/GPU
    param_gib = (2 * shard) / 1e9 / GIB         # 16.30 GiB
    grad_gib = (2 * shard) / 1e9 / GIB          # 16.30 GiB
    opt_gib = (12 * shard / dp) / 1e9 / GIB     # 12.22 GiB
    act_gib = 20.0 / GIB                        # 18.63 GiB
    tot_gib = param_gib + grad_gib + opt_gib + act_gib  # 63.45 GiB
    assert abs(tot_gib - 63.448) < 0.02

    T_tok = 4e6
    t_comp_ms = 6 * P_b * T_tok / (W * 2250e12 * 0.4) * 1e3  # 29166.7 ms
    m_micro = T_tok / (dp * 4096 * 1)                        # 122.0703125
    tp_bytes = 80 * m_micro * 4 * (2 * 7 / 8) * (4096 * 8192 * 2)
    t_tp_ms = (tp_bytes / 720e9) * 1e3                       # 6371.6 ms
    dp_bytes = (2 * 7 / 8) * (2 * shard)                     # 30.625e9 B
    t_dp_ms = (dp_bytes / 40e9) * 1e3                        # 765.63 ms
    # 8-bucket FIFO overlap of RS half (382.81 ms) against bwd (19444.4 ms) + exposed AG half (382.81 ms)
    bwd_ms = t_comp_ms * 2.0 / 3.0
    rs_each = (t_dp_ms / 2.0) / 8.0
    exp_dp_ms = rs_each + (t_dp_ms / 2.0)                    # 47.85 + 382.81 = 430.66 ms
    serial_ms = t_comp_ms + t_tp_ms + t_dp_ms                 # 36303.9 ms
    ovl_ms = t_comp_ms + t_tp_ms + exp_dp_ms                 # 35968.9 ms
    tok_s = T_tok / (ovl_ms * 1e-3)                          # 111,207 tok/s
    mfu_eff = 6 * P_b * T_tok / ((ovl_ms * 1e-3) * W * 2250e12) * 100.0  # 32.4%

    w, h = 920, 340
    # Memory stack heights (out of 268.6 GiB B300 HBM3e)
    bar_h = 196.0
    cap_gib = 268.6 * 1.08
    sy = lambda g: g / cap_gib * bar_h
    y_base = 264.0
    h_p, h_g, h_o, h_a = sy(param_gib), sy(grad_gib), sy(opt_gib), sy(act_gib)
    y_lim = y_base - sy(268.6)

    # Timeline widths (x0 = 280, max_w = 600)
    tx0, tw = 285.0, 595.0
    sx = lambda ms: ms / (serial_ms * 1.03) * tw
    wc, wtp, wdp_s, wdp_o = sx(t_comp_ms), sx(t_tp_ms), sx(t_dp_ms), sx(exp_dp_ms)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Default state of Parallelism Estimator lab: 70B model on 64 B300 GPUs (tp=8, pp=1, dp=8, ZeRO-1)" style="background:#ffffff;color:#111827;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;">
  <text x="20" y="24" font-size="15" font-weight="700" fill="#111827">Parallelism &amp; Overlap Estimator — Default Preset: 70B on 64 × B300 (tp=8, pp=1, dp=8, ZeRO-1)</text>
  <text x="20" y="43" font-size="12" fill="#64748b">NVLink 5 = 720 GB/s/GPU (intra-node TP) · InfiniBand = 40 GB/s/GPU (inter-node DP, 8 buckets) · T = 4M tok/step · assumed MFU 0.40</text>

  <!-- Left Panel: Per-GPU Memory Stack -->
  <rect x="20" y="56" width="236" height="266" rx="6" fill="#f8fafc" stroke="#dfe1e6" stroke-width="1"/>
  <text x="34" y="76" font-size="12.5" font-weight="700" fill="#111827">(a) Memory per GPU (GiB)</text>
  <line x1="40" x2="152" y1="{y_lim:.1f}" y2="{y_lim:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5 4"/>
  <text x="156" y="{y_lim + 4:.1f}" font-size="11" font-weight="600" fill="#dc2626">268.6 GiB B300</text>

    <rect x="52" y="{y_base - h_p:.1f}" width="84" height="{h_p:.1f}" fill="#dbeafe" stroke="#2563eb" stroke-width="1"/>
  <rect x="52" y="{y_base - h_p - h_g:.1f}" width="84" height="{h_g:.1f}" fill="#e2e8f0" stroke="#64748b" stroke-width="1"/>
  <rect x="52" y="{y_base - h_p - h_g - h_o:.1f}" width="84" height="{h_o:.1f}" fill="#d1fae5" stroke="#059669" stroke-width="1"/>
  <rect x="52" y="{y_base - h_p - h_g - h_o - h_a:.1f}" width="84" height="{h_a:.1f}" fill="#fef3c7" stroke="#d97706" stroke-width="1"/>
  <line x1="40" x2="152" y1="{y_base:.1f}" y2="{y_base:.1f}" stroke="#94a3b8" stroke-width="1.2"/>

  <g font-size="11" fill="#334155">
    <text x="144" y="196">act: {act_gib:.1f} GiB</text>
    <text x="144" y="214">opt: {opt_gib:.1f} GiB</text>
    <text x="144" y="232">grad: {grad_gib:.1f} GiB</text>
    <text x="144" y="250">param: {param_gib:.1f} GiB</text>
  </g>
  <text x="138" y="288" text-anchor="middle" font-size="13" font-weight="700" fill="#059669">Total: {tot_gib:.1f} GiB — Fits (23.6%)</text>
  <text x="138" y="307" text-anchor="middle" font-size="11" fill="#64748b">ZeRO-1 shards 12B/p Adam across dp=8</text>

  <!-- Right Panel: Step Timeline & KPI Readouts -->
  <rect x="270" y="56" width="630" height="266" rx="6" fill="#f8fafc" stroke="#dfe1e6" stroke-width="1"/>
  <text x="285" y="76" font-size="12.5" font-weight="700" fill="#111827">(b) Step Timeline: Serial vs FIFO-Overlapped Backward AllReduce</text>

  <text x="{tx0:.0f}" y="102" font-size="12" font-weight="600" fill="#334155">Serial: {serial_ms:,.1f} ms  (Compute {t_comp_ms:,.1f} ms + TP {t_tp_ms:,.1f} ms + DP {t_dp_ms:.1f} ms)</text>
  <rect x="{tx0:.1f}" y="110" width="{wc:.1f}" height="34" fill="#d1fae5" stroke="#059669" stroke-width="1.2"/>
  <text x="{tx0 + wc/2:.1f}" y="131" text-anchor="middle" font-size="11.5" font-weight="600" fill="#111827">Compute {t_comp_ms:,.0f} ms</text>
  <rect x="{tx0 + wc:.1f}" y="110" width="{wtp:.1f}" height="34" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
  <text x="{tx0 + wc + wtp/2:.1f}" y="131" text-anchor="middle" font-size="11.5" font-weight="600" fill="#111827">TP {t_tp_ms:,.0f} ms</text>
  <rect x="{tx0 + wc + wtp:.1f}" y="110" width="{wdp_s:.1f}" height="34" fill="#fef3c7" stroke="#d97706" stroke-width="1.2"/>

  <text x="{tx0:.0f}" y="172" font-size="12" font-weight="600" fill="#334155">Overlapped: {ovl_ms:,.1f} ms  (Exposed DP = {exp_dp_ms:.1f} ms: final RS bucket + post-step param AG)</text>
  <rect x="{tx0:.1f}" y="180" width="{wc:.1f}" height="34" fill="#d1fae5" stroke="#059669" stroke-width="1.2"/>
  <text x="{tx0 + wc/2:.1f}" y="197" text-anchor="middle" font-size="11.5" font-weight="600" fill="#111827">Compute {t_comp_ms:,.0f} ms</text>
  <text x="{tx0 + wc/2:.1f}" y="210" text-anchor="middle" font-size="10.5" fill="#059669">(hides 7 of 8 ZeRO-1 RS buckets)</text>
  <rect x="{tx0 + wc:.1f}" y="180" width="{wtp:.1f}" height="34" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
  <text x="{tx0 + wc + wtp/2:.1f}" y="201" text-anchor="middle" font-size="11.5" font-weight="600" fill="#111827">TP {t_tp_ms:,.0f} ms</text>
  <rect x="{tx0 + wc + wtp:.1f}" y="180" width="{wdp_o:.1f}" height="34" fill="#fef3c7" stroke="#d97706" stroke-width="1.2"/>

  <!-- Summary KPI Cards -->
  <g text-anchor="middle">
    <rect x="285" y="234" width="142" height="72" rx="5" fill="#ffffff" stroke="#dfe1e6"/>
    <text x="356" y="262" font-size="14.5" font-weight="700" fill="#111827">30.63×10^9 B</text>
    <text x="356" y="282" font-size="11" fill="#64748b">28.52 GiB DP / GPU</text>
    <text x="356" y="297" font-size="10.5" fill="#64748b">(765.6 ms pre-overlap)</text>

    <rect x="438" y="234" width="142" height="72" rx="5" fill="#ffffff" stroke="#dfe1e6"/>
    <text x="509" y="262" font-size="15" font-weight="700" fill="#d97706">{exp_dp_ms:.1f} ms</text>
    <text x="509" y="282" font-size="11" fill="#64748b">Exposed DP comm</text>
    <text x="509" y="297" font-size="10.5" fill="#64748b">(382.8 ms AG post-opt)</text>

    <rect x="591" y="234" width="142" height="72" rx="5" fill="#ffffff" stroke="#dfe1e6"/>
    <text x="662" y="262" font-size="15" font-weight="700" fill="#059669">{tok_s:,.0f} tok/s</text>
    <text x="662" y="282" font-size="11" fill="#64748b">Cluster throughput</text>
    <text x="662" y="297" font-size="10.5" fill="#64748b">Effective MFU: {mfu_eff:.1f}%</text>

    <rect x="744" y="234" width="142" height="72" rx="5" fill="#ffffff" stroke="#dfe1e6"/>
    <text x="815" y="262" font-size="15" font-weight="700" fill="#2563eb">4.86 ms</text>
    <text x="815" y="282" font-size="11" fill="#64748b">2×10^9 B Ring (8 B300)</text>
    <text x="815" y="297" font-size="10.5" fill="#64748b">busbw = 720.0 GB/s</text>
  </g>
</svg>
'''
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    svg_path = os.path.join(fig_dir, "ch12-fig04.svg")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)

    # Pure Pillow 3x-supersampled white-paper static render -> deterministic PNG + PDF (max 3 accent hues: BLUE, GREEN, AMBER + neutral MUTED)
    p = Panel(
        None,
        [
            "NVLink 5 = 720 GB/s/GPU (TP) · IB = 40 GB/s/GPU (DP, 8 buckets) · T = 4M tok, MFU 0.40.",
            "Default c818 preset (web/ch12-fig04.html) · 2×10^9 B Ring AR = 4.86 ms (720 GB/s busbw).",
        ],
    )
    p.text(14, 10, "Parallelism Estimator: 70B on 64 × B300 (tp=8, pp=1, dp=8, ZeRO-1)", 15, bold=True)
    # Left card: Memory stack per GPU
    p.rrect(14, 42, 186, 274, fill=CELL, outline=GRID, width=1.0, r=6)
    p.text(24, 52, "(a) Memory / GPU", 13, bold=True)
    yb, bh = 258, 166
    sy_p = lambda g: g / (268.6 * 1.08) * bh
    ylim_p = yb - sy_p(268.6)
    p.line(24, ylim_p, 110, ylim_p, fill=ROSE, width=1.4)
    p.text(114, ylim_p, "268.6 GiB", 13, bold=True, fill=ROSE, anchor="lm")

    cur_y = yb
    for val, col, lbl in (
        (param_gib, BLUE, "param %.1f" % param_gib),
        (grad_gib, MUTED, "grad  %.1f" % grad_gib),
        (opt_gib, GREEN, "opt   %.1f" % opt_gib),
        (act_gib, AMBER, "act   %.1f" % act_gib),
    ):
        hh = max(10, sy_p(val))
        p.rect(32, cur_y - hh, 56, hh, fill=tint(col, 0.28), outline=col, width=1.0)
        cur_y -= hh
    p.line(24, yb, 100, yb, fill=MUTED, width=1.2)
    p.text(96, 178, "act  18.6", 13, fill=TEXT)
    p.text(96, 196, "opt  12.2", 13, fill=TEXT)
    p.text(96, 214, "grad 16.3", 13, fill=TEXT)
    p.text(96, 232, "prm  16.3", 13, fill=TEXT)
    p.text(107, 278, "Total: 63.4 GiB", 13, bold=True, fill=GREEN, anchor="mm")
    p.text(107, 297, "Fits B300 (23.6%)", 13, fill=MUTED, anchor="mm")

    # Right card: Serial vs Overlapped step timeline + KPI cards
    p.rrect(210, 42, 416, 274, fill=CELL, outline=GRID, width=1.0, r=6)
    p.text(222, 52, "(b) Step Timeline: Serial vs FIFO-Overlapped", 13, bold=True)

    bx0, bw_tot = 222, 390
    sx_p = lambda ms: ms / (serial_ms * 1.03) * bw_tot
    wc_p, wtp_p, wdps_p, wdpo_p = sx_p(t_comp_ms), sx_p(t_tp_ms), max(6, sx_p(t_dp_ms)), max(4, sx_p(exp_dp_ms))

    p.text(bx0, 78, "Serial: 36,303.8 ms  (DP 765.6 ms unoverlapped)", 13, fill=TEXT)
    p.box(bx0, 96, wc_p, 30, "Compute 29,167 ms", fill=tint(GREEN, 0.26), outline=GREEN, bold=True, size=13)
    p.box(bx0 + wc_p, 96, wtp_p, 30, "TP", fill=tint(BLUE, 0.26), outline=BLUE, bold=True, size=13)
    p.rect(bx0 + wc_p + wtp_p, 96, wdps_p, 30, fill=tint(AMBER, 0.35), outline=AMBER, width=1.2)

    p.text(bx0, 140, "Overlapped: 35,968.9 ms  (Exposed DP = 430.7 ms)", 13, fill=TEXT)
    p.box(bx0, 158, wc_p, 30, "Compute (hides 7/8 RS)", fill=tint(GREEN, 0.26), outline=GREEN, bold=True, size=13)
    p.box(bx0 + wc_p, 158, wtp_p, 30, "TP", fill=tint(BLUE, 0.26), outline=BLUE, bold=True, size=13)
    p.rect(bx0 + wc_p + wtp_p, 158, wdpo_p, 30, fill=tint(AMBER, 0.35), outline=AMBER, width=1.2)

    # 3 crisp KPI readout cards inside right panel
    cards = [
        (222, "30.63×10^9 B", "28.52 GiB DP", TEXT),
        (354, "430.7 ms", "Exposed DP", AMBER),
        (486, "111,207/s", "32.4% MFU", GREEN),
    ]
    for cx, v_str, s_str, v_col in cards:
        p.rrect(cx, 206, 124, 96, fill=WHITE, outline=GRID, width=1.0, r=5)
        p.text(cx + 62, 236, v_str, 14, bold=True, fill=v_col, anchor="mm")
        p.text(cx + 62, 266, s_str, 13, fill=MUTED, anchor="mm")

    im_hi = p.im.resize((1280, 728), Image.LANCZOS)
    im_hi.save(os.path.join(fig_dir, "ch12-fig04.png"), optimize=True)
    im_hi.save(
        os.path.join(fig_dir, "ch12-fig04.pdf"),
        "PDF",
        resolution=1280 / 5.75,
        creationDate=time.gmtime(0),
        modDate=time.gmtime(0),
    )
    print(f"{svg_path}: rendered PNG + PDF")


if __name__ == "__main__":
    out = out_dir_arg(__doc__)
    f = ring_allreduce_b300(); save_all(out, "ch12-fig02", f, [3, 6, 7])
    f = fifo_overlap();        save_all(out, "ch12-fifo-overlap", f, [4, 9])
    f = pp();       save_all(out, "ch12-pp-schedule", f, [len(G0[0]) - 1, -1])
    f = batching(); save_all(out, "ch12-continuous-batching", f, [2, 3, 5])
    f = paged();    save_all(out, "ch12-paged-kv", f, [1, 4, 5])
    build_fig04_static(out)
