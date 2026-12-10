"""ex05: CuTe layout algebra (pure Python solution module; it does not import from labs/).

Problem file: ../problems/ex05_cute_layout.md
The meaning follows the CUTLASS file cutlass/include/cute/layout.hpp: coalesce, composition_impl, complement,
logical_divide, and logical_product. The assumptions are static shapes and strides, positive strides,
and colex order, where the first mode changes fastest.
Representation: an integer or a nested tuple. A layout is a (shape, stride) pair.
"""
from __future__ import annotations

import math
from typing import Tuple, Union

IntTuple = Union[int, Tuple]


def flatten(t: IntTuple) -> tuple:
    return (t,) if isinstance(t, int) else tuple(x for s in t for x in flatten(s))


def size(shape: IntTuple) -> int:
    return math.prod(flatten(shape))


def fmt(t: IntTuple) -> str:
    return str(t) if isinstance(t, int) else "(" + ",".join(fmt(x) for x in t) + ")"


def show(layout: tuple) -> str:
    return f"{fmt(layout[0])}:{fmt(layout[1])}"


# ---------------------------------------------------------------- Problem 1
def idx2crd(idx: int, shape: IntTuple) -> IntTuple:
    """Colex order: the leftmost mode changes fastest. A hierarchical shape is unpacked recursively.

    idx = 11, shape (4,3): (11 % 4, 11 // 4) = (3, 2). The first coordinate is 11 % 4 = 3, and the second is 11 // 4 = 2.
    idx = 11, shape ((2,2),3): start from (3, 2). Unpack the first mode, 3, with shape (2,2) as (3 % 2, 3 // 2) = (1,1).
    The result is ((1,1), 2).
    """
    if isinstance(shape, int):
        return idx
    out, rem = [], idx
    for s in shape:
        sz = size(s)
        out.append(idx2crd(rem % sz, s))
        rem //= sz
    return tuple(out)


def buggy_idx2crd_rowmajor(idx: int, shape: tuple) -> tuple:
    """[Buggy version] Unpacks in row-major order, where the rightmost mode changes fastest. CuTe uses colex, not this order."""
    out, rem = [], idx
    for s in reversed(shape):
        out.append(rem % s)
        rem //= s
    return tuple(reversed(out))


def crd2idx(crd: IntTuple, shape: IntTuple, stride: IntTuple) -> int:
    """Dot product of the coordinate and the stride. For a hierarchical coordinate, multiply the leaves and add them all.
    An integer coordinate is first unpacked with idx2crd.
    """
    if isinstance(crd, int):
        crd = idx2crd(crd, shape)
    return sum(c * d for c, d in zip(flatten(crd), flatten(stride)))


# ---------------------------------------------------------------- Problem 2
def layout_eval(shape: IntTuple, stride: IntTuple, idx: int) -> int:
    """Layout(idx) = sum of coord_k × stride_k, where coord = idx2crd(idx, shape).

    (4,2):(2,8): idx 0..7 gives 0, 2, 4, 6, 8, 10, 12, 14.
    (2,3):(3,1) (row-major): idx 0..5 gives 0, 3, 1, 4, 2, 5.
    ((2,2),3):((1,6),2): idx 0..11 gives 0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11.
    """
    return crd2idx(idx2crd(idx, shape), shape, stride)


def layout_table(shape: IntTuple, stride: IntTuple) -> list:
    return [layout_eval(shape, stride, i) for i in range(size(shape))]


def cosize(shape: IntTuple, stride: IntTuple) -> int:
    """cosize = Layout(size - 1) + 1. This is the last offset plus 1, when all strides are positive."""
    return layout_eval(shape, stride, size(shape) - 1) + 1


# ---------------------------------------------------------------- Problem 3
def coalesce(layout: tuple) -> tuple:
    """Simplify the representation but keep the map idx -> offset the same (CUTLASS bw_coalesce in layout.hpp).

    Steps: flatten the modes, remove the modes of size 1, then scan from the right.
    If the left mode's size × stride equals the right mode's stride, merge the two modes.
      (2,(1,6)):(1,(6,2)) -> flat (2,1,6):(1,6,2) -> remove the size-1 mode (2,6):(1,2).
        The left mode gives 2 × 1 = 2, which equals the stride 2 of the next mode, so the result is 12:1.
      (4,2):(1,4) -> 8:1.
      (4,2):(2,8) -> 4 × 2 = 8 equals 8, so the result is 8:2.
      (4,2):(1,8) -> the modes cannot merge.
    """
    shape, stride = flatten(layout[0]), flatten(layout[1])
    modes = [(s, d) for s, d in zip(shape, stride) if s != 1]
    if not modes:
        return (1, 0)
    res = [modes[-1]]
    for s, d in reversed(modes[:-1]):
        ps, pd = res[-1]
        if s * d == pd:                      # the left mode (s:d) runs into the stride of the next mode
            res[-1] = (s * ps, d)
        else:
            res.append((s, d))
    res.reverse()
    if len(res) == 1:
        return res[0]
    return tuple(s for s, _ in res), tuple(d for _, d in res)


# ---------------------------------------------------------------- Problem 4
def _composition_int(lshape: tuple, lstride: tuple, rs: int, rd: int):
    """Case where the rhs is one integer shape:stride (the general case of composition_impl in layout.hpp)."""
    if rd == 0:
        return rs, 0
    R = len(lshape)
    res_s, res_d = [], []
    rest_s, rest_d = rs, rd
    for i in range(R - 1):
        cs = lshape[i]
        if not (rest_d % cs == 0 or rest_d < cs):
            raise ValueError("stride divisibility violated")
        next_s = -(-cs // rest_d)            # ceil(cs / rest_stride)
        next_d = -(-rest_d // cs)            # ceil(rest_stride / cs)
        if next_s == 1 or rest_s == 1:
            rest_d = next_d
        else:
            new_s = min(next_s, rest_s)
            if rest_s % new_s != 0:
                raise ValueError("shape divisibility violated")
            res_s.append(new_s)
            res_d.append(rest_d * lstride[i])
            rest_s //= new_s
            rest_d = next_d
    if not res_s:
        return rest_s, rest_d * lstride[R - 1]
    if rest_s == 1:
        return (res_s[0], res_d[0]) if len(res_s) == 1 else (tuple(res_s), tuple(res_d))
    res_s.append(rest_s)
    res_d.append(rest_d * lstride[R - 1])
    return tuple(res_s), tuple(res_d)


def composition(a: tuple, b: tuple) -> tuple:
    """(A ∘ B)(i) = A(B(i)). If the rhs is a tuple, it distributes over each mode (right distributivity).

    A = (6,2):(8,2), B = (4,3):(3,1) gives ((2,2),3):((24,2),8). This is the example from the CuTe documentation.
    Passing the weak check does not guarantee that the value equals A(B(i)).
    The caller must check every i directly. This function does not reject such cases.
    Example: A = (6,2):(1,100) and B = (3,2):(2,3). The composed layout gives 7 at i = 5, but A(B(5)) = 101.

    Like CuTe, this function coalesces the lhs first. In layout.hpp, composition coalesces the lhs and then calls composition_impl.
    A = (4,6):(1,4) becomes 24:1. Composing it with B = 3:2 is not rejected, and the result is 3:2.
    """
    ca = coalesce(a)
    lshape, lstride = flatten(ca[0]), flatten(ca[1])

    def go(bs, bd):
        if isinstance(bs, int):
            return _composition_int(lshape, lstride, bs, bd)
        parts = [go(s, d) for s, d in zip(bs, bd)]
        return tuple(p[0] for p in parts), tuple(p[1] for p in parts)

    return go(b[0], b[1])


# ---------------------------------------------------------------- Problem 5
def complement(layout: tuple, cotarget: int = None) -> tuple:
    """complement(L, M): the layout that fills, in order, the offsets that L does not touch (layout.hpp complement).

    Filter L (remove the size-1 and stride-0 modes) and sort the modes by stride in ascending order.
    For each mode with stride d and size s, emit the mode (d / last) : last. Then set last = d × s.
    At the end, add the rest = ceil(M / last) with stride last, and coalesce the result.
      complement(4:1, 24) = 6:4.   complement(6:4, 24) = 4:1.   complement(6:4, 48) = (4,2):(1,24).
    Property: this does not hold for an arbitrary M. Example: 4:2 with M = 9 gives the complement (2,2):(1,8).
    The combined image of the layout and its complement is 0..15, which goes past [0, 9).
    """
    shape, stride = flatten(layout[0]), flatten(layout[1])
    modes = sorted(((d, s) for s, d in zip(shape, stride) if s != 1 and d != 0))
    if cotarget is None:
        cotarget = cosize(layout[0], layout[1])
    if not modes:
        return (cotarget, 1)
    res_s, res_d = [], []
    last = 1
    for d, s in modes:
        # CuTe drops the remainder and continues. This model rejects the case instead.
        if d // last == 0:
            raise ValueError("non-injective layout in complement")
        if d % last != 0:
            raise ValueError("stride not divisible by last in complement")
        res_s.append(d // last)
        res_d.append(last)
        last = d * s
    rest = -(-cotarget // last)
    res_s.append(rest)
    res_d.append(last)
    return coalesce((tuple(res_s), tuple(res_d)))


# ---------------------------------------------------------------- Problem 6
def make_layout(*layouts: tuple) -> tuple:
    return tuple(l[0] for l in layouts), tuple(l[1] for l in layouts)


def logical_divide(layout: tuple, tiler: tuple) -> tuple:
    """logical_divide(L, T) = L ∘ (T, complement(T, size(L))). The result has the form ((tile), (rest)).

    L = (4,2,3):(2,1,8) (size 24). The offset set is 0..23, but the modes are out of order, so coalesce cannot merge them.
    T = 4:2. The result is ((2,2),(2,3)):((4,1),(2,8)).
    The first mode holds the elements inside one tile (the offsets that T picks). The second mode holds the tile index.
    """
    c = coalesce(layout)
    return composition(layout, make_layout(tiler, complement(tiler, size(c[0]))))


def logical_product(block: tuple, tiler: tuple) -> tuple:
    """logical_product(B, T) = (B, complement(B, size(B) · cosize(T)) ∘ T). It replicates the block in the shape of the tiler.

    B = 2:1, T = 3:1 gives (2,3):(1,2).
    B = (2,2):(1,2), T = 3:1 gives ((2,2),3):((1,2),4).
    """
    cot = size(block[0]) * cosize(tiler[0], tiler[1])
    return make_layout(block, composition(complement(block, cot), tiler))


# ---------------------------------------------------------------- Check helpers
def same_function(l1: tuple, l2: tuple) -> bool:
    n = size(l1[0])
    return n == size(l2[0]) and all(layout_eval(*l1, i) == layout_eval(*l2, i) for i in range(n))


def is_bijection_onto(layout: tuple, m: int) -> bool:
    n = size(layout[0])
    return n == m and sorted(layout_table(*layout)) == list(range(m))
