#!/usr/bin/env python3
"""ch02_hierarchy_oracle.py -- reference table for the chapter 2 hierarchy widget and figure.

For the six (4,8) layouts of Cecka, Figure 3, compute for every i = 0..31
    i -> (m, n) -> natural coordinate in the nested shape -> offset
with CuTe's rules: idx2crd (colexicographic, first mode fastest, recursing into nested modes) and crd2idx (inner product of
the natural coordinate with the nested stride).  Writes scripts/ch02_hierarchy_oracle.json.  Run with --check to compare the
committed JSON with a fresh computation (no write).

pycute (CUTLASS) is not importable on this host (the cutlass.cute DSL only evaluates layouts inside @cute.jit), so this is a
30-line reference implementation.  It is checked by hand against the chapter's worked examples (asserted below):
    Shape (4,8),      i = 13 -> (1,3)
    Shape (2,(2,2)),  i = 5  -> (1,(0,1))
    Shape ((2,2),3),  i = 7  -> ((1,1),1),  offset with stride ((1,6),2) = 9   (figure ch05-fig02)
and with the widget example 1*4 + (0*1 + 1*16) = 20 (Col-Major Interleave, m = 1, n = (0,1), i = 17).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ch02_hierarchy_oracle.json")

# name, shape, stride  (Cecka, Figure 3, in the order of the figure)
LAYOUTS = [
    ("Col-Major", (4, 8), (1, 4)),
    ("Row-Major", (4, 8), (8, 1)),
    ("Col-Major Padded", (4, 8), (1, 5)),
    ("Col-Major Interleave", (4, (4, 2)), (4, (1, 16))),
    ("Mixed", ((2, 2), (4, 2)), ((1, 8), (2, 16))),
    ("Blocked Broadcast", ((2, 2), (2, 4)), ((0, 2), (0, 4))),
]


def size(s):
    if isinstance(s, int):
        return s
    p = 1
    for x in s:
        p *= size(x)
    return p


def idx2crd(i, shape):
    """CuTe idx2crd: an integer index -> a coordinate congruent to shape (first mode fastest)."""
    if isinstance(shape, int):
        return i
    out = []
    for k, s in enumerate(shape):
        sz = size(s)
        if k == len(shape) - 1:
            out.append(idx2crd(i, s))          # the last mode takes the rest
        else:
            out.append(idx2crd(i % sz, s))
            i //= sz
    return tuple(out)


def crd2idx(crd, stride):
    """inner product of a natural coordinate with a congruent stride"""
    if isinstance(crd, int):
        return crd * stride
    return sum(crd2idx(c, d) for c, d in zip(crd, stride))


def rank_one_modes(shape):
    return [size(s) for s in shape]


def lay(shape, stride, i):
    """i -> (m, n), natural coordinate, offset, for a rank-2 layout"""
    sm, sn = size(shape[0]), size(shape[1])
    m, n = i % sm, i // sm
    nat = (idx2crd(m, shape[0]), idx2crd(n, shape[1]))
    return m, n, nat, crd2idx(nat, stride)


def fmt(t):
    return str(t).replace(" ", "") if not isinstance(t, tuple) or len(t) != 1 else "(%s,)" % fmt(t[0])


def lst(t):
    return [lst(x) for x in t] if isinstance(t, tuple) else t


def build():
    layouts = []
    for name, shape, stride in LAYOUTS:
        assert rank_one_modes(shape) == [4, 8], name
        rows = []
        for i in range(32):
            m, n, nat, off = lay(shape, stride, i)
            rows.append({"i": i, "m": m, "n": n, "coord": lst(nat), "coord_str": fmt(nat), "offset": off})
        offs = [r["offset"] for r in rows]
        layouts.append({
            "name": name, "shape": lst(shape), "stride": lst(stride),
            "text": "%s:%s" % (fmt(shape), fmt(stride)),
            "size": size(shape), "cosize": max(offs) + 1,
            "distinct_offsets": len(set(offs)), "rows": rows})
    return {"source": "Cecka, Figure 3; CuTe idx2crd/crd2idx, colex", "layouts": layouts}


def selftest():
    assert idx2crd(13, (4, 8)) == (1, 3)
    assert idx2crd(5, (2, (2, 2))) == (1, (0, 1))
    assert idx2crd(7, ((2, 2), 3)) == ((1, 1), 1)
    assert crd2idx(((1, 1), 1), ((1, 6), 2)) == 9
    m, n, nat, off = lay((4, (4, 2)), (4, (1, 16)), 17)
    assert (m, n, nat, off) == (1, 4, (1, (0, 1)), 20)
    # hand-computed cosize / distinct offsets per layout
    want = {"Col-Major": (32, 32), "Row-Major": (32, 32), "Col-Major Padded": (39, 32),
            "Col-Major Interleave": (32, 32), "Mixed": (32, 32), "Blocked Broadcast": (15, 8)}
    for L in build()["layouts"]:
        assert (L["cosize"], L["distinct_offsets"]) == want[L["name"]], L["name"]


def main():
    selftest()
    data = json.dumps(build(), indent=1, sort_keys=True) + "\n"
    if "--check" in sys.argv:
        if not os.path.exists(OUT) or open(OUT).read() != data:
            sys.exit("ch02_hierarchy_oracle.json is stale: run python3 scripts/ch02_hierarchy_oracle.py")
        print("oracle JSON up to date")
        return
    with open(OUT, "w") as f:
        f.write(data)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
