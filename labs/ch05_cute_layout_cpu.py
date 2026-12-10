#!/usr/bin/env python3
"""
===============================================================================
[Chapter 05 Lab] CuTe Layout Algebra: pure Python (CPU) oracle
===============================================================================

This file reimplements the CUTLASS CuTe `Layout<Shape,Stride>` algebra in plain Python, without even NumPy.
It is the reference answer (oracle). It runs on a host without a GPU, and it
runs every hand-worked Chapter 05 example (coalesce, composition, complement, divide, product,
TV-layout) and checks each one.

The semantics follow the C++ reference below, line by line.
  - cutlass/include/cute/layout.hpp   (coalesce / bw_coalesce / composition_impl /
                                       complement / logical_divide / logical_product)
  - cutlass/include/cute/int_tuple.hpp (flatten / ceil_div),  stride.hpp (idx2crd / crd2idx)
The example values from the official CuTe layout-algebra document are fixed as asserts.

Learning objectives
1. A Layout = (Shape : Stride) is a *function* that maps a coordinate to a 1D offset.
   - An integer index i unpacks to coordinates in colexicographic order (the left mode changes fastest).
     (c0, c1, ...) with idx2crd. The offset is sum(c_k * d_k) (crd2idx).
2. coalesce keeps the function the same and makes its form simpler.
   composition A∘B writes the function composition A(B(i)) as a Layout.
3. complement(A, M) is the layout of the offset steps that move one tile of A so the copies do not overlap inside [0, M).
   (The image is not the set of offsets that A never touches. For complement(4:2,24) = (2,3):(1,8), the image is {0,1,8,9,16,17}.)
   logical_divide and logical_product are tiling operations built from composition and complement.
4. See how a TV-layout (Thread, Value) maps to a coordinate or offset inside a tile.
5. Check every algebra operation by brute force (enumerate all i).
   "The expression looks right" is not a proof. "The function is the same on every domain" is the real proof.

How to run
    python3 ch05_cute_layout_cpu.py
  - Dependencies: the standard library only (random, itertools).
  - The cutlass (CuTe DSL) import is optional and wrapped in try/except. This file does not import torch,
    so if it is missing, the file prints only the "GPU path skipped" message and continues.
  - When the last line is `ALL CHECKS PASSED`, the exit code is 0.

Reading the output
  - A "[worked] ..." line means that the official document example matches the oracle (the assert passed).
  - A "[prop] ..." line shows how many random layouts passed the brute-force property checks.
  - A "[TV] ..." block is a table of (thread, value) -> coordinate for an 8x8 tile. Each number is a thread id.
  - Notation: `(2,(1,6)):(1,(6,2))` is shape:stride, the same form that CuTe prints.
===============================================================================
"""

from __future__ import annotations

import itertools
import random
import sys
from typing import Callable, List, Optional, Tuple, Union

# The GPU and CuTe DSL path is not needed for this CPU oracle. If it is present, the file only reports it and skips it.
try:  # pragma: no cover - not present on a host without a GPU
    import cutlass.cute as _cute  # type: ignore
    _HAVE_CUTE_DSL = True
except Exception:  # Includes ImportError. Any environment error keeps the CPU path running
    _cute = None
    _HAVE_CUTE_DSL = False

IntTuple = Union[int, Tuple["IntTuple", ...]]


# -----------------------------------------------------------------------------
# 1. IntTuple helpers (int_tuple.hpp)
# -----------------------------------------------------------------------------
# An IntTuple is recursive. It is an int or a tuple of IntTuples.
# Shape, Stride, and Coord are all IntTuples. The hierarchy is the core of CuTe's expressive power.
def is_tuple(x) -> bool:
    return isinstance(x, tuple)


def rank(x: IntTuple) -> int:
    """Number of top-level modes. An int counts as rank 1 (CuTe: rank_v<int> == 1)."""
    return len(x) if is_tuple(x) else 1


def depth(x: IntTuple) -> int:
    """Nesting depth. An int is 0, (a,b) is 1, and ((a,b),c) is 2."""
    if not is_tuple(x):
        return 0
    return 1 + max((depth(e) for e in x), default=0)


def flatten(x: IntTuple) -> Tuple[int, ...]:
    """Flattens all levels into one tuple (the leaf order is kept)."""
    if not is_tuple(x):
        return (x,)
    out: List[int] = []
    for e in x:
        out.extend(flatten(e))
    return tuple(out)


def product(x: IntTuple) -> int:
    """Product of all leaves = number of elements that this shape represents."""
    if not is_tuple(x):
        return x
    p = 1
    for e in x:
        p *= product(e)
    return p


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def unwrap(t: Tuple[int, ...]) -> IntTuple:
    """Unwraps a length-1 tuple to an int (CuTe unwrap)."""
    return t[0] if len(t) == 1 else t


def compact_col_major(shape: IntTuple, current: int = 1) -> IntTuple:
    """Stride that packs all leaves of shape with no gaps (colex). This is the LayoutLeft default.
    The leftmost leaf has stride 1. Moving right, the running product becomes the stride."""
    if not is_tuple(shape):
        return current
    out = []
    for s in shape:
        out.append(compact_col_major(s, current))
        current *= product(s)
    return tuple(out)


def idx2crd(idx: IntTuple, shape: IntTuple) -> IntTuple:
    """Integer idx -> coordinate congruent with shape (colex, the left mode changes fastest).

    Why colex? CuTe uses the column-major rule that the first mode is closest to stride 1.
    So idx=5 in shape (4,2) gives (1,1), because 5 = 1 + 4*1.
    """
    if is_tuple(idx):  # Already a coordinate: return it unchanged (it must be congruent with shape)
        assert is_tuple(shape) and len(idx) == len(shape)
        return tuple(idx2crd(i, s) for i, s in zip(idx, shape))
    if not is_tuple(shape):
        return idx
    out = []
    rest = idx
    for k, s in enumerate(shape):
        sz = product(s)
        if k == len(shape) - 1:
            out.append(idx2crd(rest, s))  # The last mode absorbs all the remainder
        else:
            out.append(idx2crd(rest % sz, s))
            rest //= sz
    return tuple(out)


def crd2idx(crd: IntTuple, shape: IntTuple, stride: IntTuple) -> int:
    """Coordinate -> offset = sum(c_k * d_k). An integer crd is first unpacked in colex order."""
    if is_tuple(crd):
        assert is_tuple(shape) and is_tuple(stride) and len(crd) == len(shape) == len(stride), \
            f"non-congruent coord {crd} vs {shape}:{stride}"
        return sum(crd2idx(c, s, d) for c, s, d in zip(crd, shape, stride))
    if not is_tuple(shape):  # (int crd, int shape, int stride)
        return crd * stride
    # int crd, tuple shape: split in colex order, then recurse (crd2idx_itt in int_tuple.hpp)
    result = 0
    rest = crd
    for k, (s, d) in enumerate(zip(shape, stride)):
        if k == len(shape) - 1:
            result += crd2idx(rest, s, d)
        else:
            sz = product(s)
            result += crd2idx(rest % sz, s, d)
            rest //= sz
    return result


def fmt(x: IntTuple) -> str:
    """CuTe print format: `(a,(b,c))` with no spaces."""
    if is_tuple(x):
        return "(" + ",".join(fmt(e) for e in x) + ")"
    return str(x)


# -----------------------------------------------------------------------------
# 2. Layout class
# -----------------------------------------------------------------------------
class Layout:
    """Layout(shape, stride): a function from a coordinate (or an integer index) to an integer offset.

    If stride is omitted, it is compact column-major (the same as CuTe `make_layout(shape)`).
    """

    def __init__(self, shape: IntTuple, stride: Optional[IntTuple] = None):
        if stride is None:
            stride = compact_col_major(shape)
        # shape and stride must be congruent (the same hierarchy).
        assert self._congruent(shape, stride), f"shape {fmt(shape)} and stride {fmt(stride)} not congruent"
        self.shape = shape
        self.stride = stride

    @staticmethod
    def _congruent(a, b) -> bool:
        if is_tuple(a) != is_tuple(b):
            return False
        if not is_tuple(a):
            return True
        return len(a) == len(b) and all(Layout._congruent(x, y) for x, y in zip(a, b))

    def __call__(self, crd: IntTuple) -> int:
        return crd2idx(crd, self.shape, self.stride)

    def __eq__(self, other) -> bool:  # Equal only when the structure matches too (use same_function for functional equality)
        return isinstance(other, Layout) and self.shape == other.shape and self.stride == other.stride

    def __hash__(self):
        return hash((self.shape, self.stride))

    def __repr__(self) -> str:
        return f"{fmt(self.shape)}:{fmt(self.stride)}"

    # --- size-related -----------------------------------------------------------
    def size(self) -> int:
        return product(self.shape)

    def cosize(self) -> int:
        """Upper bound of the range: layout(size-1)+1 (when no stride is negative).
        With padding, cosize is larger than size. For (4,2):(1,8), size is 8 and cosize is 12."""
        return self(self.size() - 1) + 1

    def rank(self) -> int:
        return rank(self.shape)

    def mode(self, i: int) -> "Layout":
        return Layout(self.shape[i], self.stride[i])

    def image(self) -> List[int]:
        """List of offsets for every integer index (the basic tool for brute-force checks)."""
        return [self(i) for i in range(self.size())]


def make_layout(*layouts: Layout) -> Layout:
    """Groups several Layouts, each as one mode: make_layout(A,B) = (A.shape,B.shape):(A.stride,B.stride)."""
    return Layout(tuple(l.shape for l in layouts), tuple(l.stride for l in layouts))


def size(x: Union[Layout, IntTuple]) -> int:
    return x.size() if isinstance(x, Layout) else product(x)


def cosize(l: Layout) -> int:
    return l.cosize()


def same_function(a: Layout, b: Layout) -> bool:
    """Do two Layouts give the same offset for every integer index? The forms may differ."""
    return a.size() == b.size() and a.image() == b.image()


def flatten_layout(l: Layout) -> Layout:
    """Flattens the hierarchy (shape and stride keep the leaf order). The function stays the same. rank = number of leaves."""
    return Layout(unwrap(flatten(l.shape)), unwrap(flatten(l.stride)))


# -----------------------------------------------------------------------------
# 3. coalesce  (layout.hpp: bw_coalesce / coalesce / coalesce_x)
# -----------------------------------------------------------------------------
def _bw_coalesce(shapes: Tuple[int, ...], strides: Tuple[int, ...], I: int,
                 new_shape: List[int], new_stride: List[int]) -> Layout:
    """Scans from right to left and merges adjacent modes. Merge rule:
         (left mode) s0:d0 and (right mode already built) s1:d1 merge when d1 == s0*d0.
       That is, they merge only when walking the whole left mode lands exactly on the start offset of the right mode.
       Then s0*s1 : d0 is one mode. A shape-1 mode adds nothing to the function, so it is dropped.
    """
    for i in range(I, -1, -1):
        s, d = shapes[i], strides[i]
        if s == 1:
            continue  # shape == 1: drop it
        if len(new_shape) == 1 and new_shape[0] == 1:
            new_shape[0], new_stride[0] = s, d  # No meaningful mode yet, so replace it
        elif s * d == new_stride[0]:
            new_shape[0] = s * new_shape[0]  # Merge: s0*s1 : d0
            new_stride[0] = d
        else:
            new_shape.insert(0, s)  # Cannot merge, so add a new mode in front
            new_stride.insert(0, d)
    if len(new_shape) == 1 and new_shape[0] == 1:
        return Layout(1, 0)  # If all modes had shape 1, return `_1:_0`
    return Layout(unwrap(tuple(new_shape)), unwrap(tuple(new_stride)))


def coalesce(l: Layout) -> Layout:
    """Keeps the function l(i) and minimizes the number of modes. The result has depth <= 1.
    Example: (2,(1,6)):(1,(6,2)) -> 12:1 (all offsets are contiguous from 0 to 11)."""
    fs, fd = flatten(l.shape), flatten(l.stride)
    R = len(fs)
    return _bw_coalesce(fs, fd, R - 2, [fs[-1]], [fd[-1]])


def coalesce_x(l: Layout) -> Layout:
    """Coalesce that also keeps the behavior outside the domain. composition uses it internally.
    If the last mode has shape 1, it starts with shape 2, which leaves room for the domain to grow.
    Example: the coalesce of (4,1):(1,0) is 4:1, but coalesce_x gives the same values outside the domain (i >= 4).
    """
    fs, fd = flatten(l.shape), flatten(l.stride)
    R = len(fs)
    if fs[-1] == 1:
        return _bw_coalesce(fs, fd, R - 2, [2], [fd[-1]])
    return _bw_coalesce(fs, fd, R - 2, [fs[-1]], [fd[-1]])


# -----------------------------------------------------------------------------
# 4. composition  A ∘ B   (layout.hpp: composition_impl)
# -----------------------------------------------------------------------------
def _composition_impl(lshape: IntTuple, lstride: IntTuple, rshape: IntTuple, rstride: IntTuple,
                      strong: bool = False) -> Layout:
    """lhs is already flat (after coalesce_x). rhs can have any hierarchy.
    Distributive rule: A∘(B0,B1) = (A∘B0, A∘B1). If rhs is a tuple, recurse per mode.
    """
    if is_tuple(rshape):
        parts = [_composition_impl(lshape, lstride, s, d, strong) for s, d in zip(rshape, rstride)]
        return make_layout(*parts)
    if rstride == 0:  # B = s:0 gives s:0, because A is never read
        return Layout(rshape, rstride)
    if not is_tuple(lshape):  # If A has an int shape (s:d), then A∘(s':d') = s':(d'*d)
        return Layout(rshape, rstride * lstride)

    # General case: A is a flat tuple and B is one mode (rshape:rstride).
    # B's stride is consumed by dividing it by the shapes of A (mixed-radix decomposition).
    #   rest_shape/rest_stride: the shape and stride of B that are not consumed yet
    R = len(lshape)
    result_shape: List[int] = []
    result_stride: List[int] = []
    rest_shape, rest_stride = rshape, rstride
    for i in range(R - 1):
        curr_shape, curr_stride = lshape[i], lstride[i]
        # Divisibility condition: B's stride must be a multiple of the A mode size, or smaller than it.
        assert rest_stride % curr_shape == 0 or rest_stride < curr_shape, \
            f"Stride Divisibility Condition violated: {rest_stride} vs {curr_shape}"
        # CuTe checks only the weak condition above. If rest_stride < curr_shape, it passes even when the division is not exact.
        # (For example, A mode size 3 with B stride 2.) The result layout can then differ from A(B(i)).
        # Terms: 'Strong/Weak divisibility' in layout.hpp name the same formula, split by whether it is forced statically or checked only when possible.
        #           The strong flag in this lab (the exact condition) is a stricter test on top. It is not the same as the 'Strong' in the header.
        # strong=True is a *sufficient* condition, stricter than the weak test above (it also requires curr_shape % rest_stride == 0).
        # It is not proven to be necessary and sufficient. Brute force confirms, for the combinations that pass, that A(B(i)) matches.
        if strong:
            assert rest_stride % curr_shape == 0 or curr_shape % rest_stride == 0, \
                f"Strong divisibility violated: {rest_stride} vs {curr_shape}"
        next_shape = ceil_div(curr_shape, abs(rest_stride))   # Size that B can use in this mode
        next_stride = ceil_div(abs(rest_stride), curr_shape) * (1 if rest_stride > 0 else -1)
        if next_shape == 1 or rest_shape == 1:
            rest_stride = next_stride  # Skip this mode. Only the stride is used up, by the size of the A mode
        else:
            new_shape = min(next_shape, rest_shape)
            assert rest_shape % new_shape == 0, f"Shape Divisibility Condition violated: {rest_shape} % {new_shape}"
            result_shape.append(new_shape)
            result_stride.append(rest_stride * curr_stride)
            rest_shape //= new_shape
            rest_stride = next_stride
    if not result_shape:
        return Layout(rest_shape, rest_stride * lstride[R - 1])
    if rest_shape == 1:
        return Layout(unwrap(tuple(result_shape)), unwrap(tuple(result_stride)))
    return Layout(unwrap(tuple(result_shape + [rest_shape])),
                  unwrap(tuple(result_stride + [rest_stride * lstride[R - 1]])))


def composition(a: Layout, b: Union[Layout, int, tuple, None], strong: bool = False) -> Layout:
    """composition(A, B): an operation that writes A(B(i)) as a Layout.

    Terms: weak and strong in this lab differ from 'Weak/Strong divisibility' in layout.hpp (same formula, only the static forcing differs).
      Here, strong is an extra condition on top of the header check (it also requires curr_shape % rest_stride == 0).
    Note: "composition(A,B)(i) == A(B(i)) for every i" does not always hold.
      - Default (weak) mode: CuTe's divisibility check is weak, so the result can differ from A(B(i)) even when it passes
        (for example, A mode size 3 with B stride 2).
      - With strong=True, the pointwise match was checked by brute force only for the two kinds of B that prop_composition (a) builds:
        (i) rank-1 B (s:d), (ii) B with B(i) = k*i, an arithmetic sequence (a scaled compact tile).
        No match is claimed for any other B.
      - If B has several modes, CuTe composes each mode and then groups them, even when B is injective and the mode images barely overlap:
        C(c) = sum_k (A∘B_k)(c_k). This can differ pointwise from A(B(i)). Two counterexamples:
        * Non-injective B: A=(2,2):(9,6), B=(2,2):(1,1) gives C(3) = C((1,1)) = A(1)+A(1) = 18, but A(B(3)) = A(2) = 6.
        * Injective B: A=(6,2):(1,100), B=(3,2):(2,3). B is injective and passes the strong divisibility test, but
          C=(3,2):(2,3), so C(5)=7, while A(B(5)) = A(7) = 101.
        So prop_composition (b) checks the distributive form, not the pointwise match.

    If B is a Layout, use the definition above. If B is an int n, use `n:1`. If B is a tuple (a tiler),
    use by-mode composition: A's mode k is composed with B[k], and the other modes are dropped.
    If B is None (underscore `_`), return A unchanged.
    """
    if b is None:
        return a
    if isinstance(b, int):
        flat = coalesce_x(a)
        return _composition_impl(flat.shape, flat.stride, b, 1, strong)
    if isinstance(b, tuple):
        assert len(b) <= a.rank(), "composition: too many modes in tiler"
        return make_layout(*[composition(a.mode(k), bk, strong) for k, bk in enumerate(b)])
    flat = coalesce_x(a)
    return _composition_impl(flat.shape, flat.stride, b.shape, b.stride, strong)


# -----------------------------------------------------------------------------
# 5. complement  (layout.hpp: complement)
# -----------------------------------------------------------------------------
def complement(l: Layout, cotarget: IntTuple = None) -> Layout:
    """Treats A as one tile. The result is the layout of the offset steps that move the tile so the copies do not overlap inside [0, cotarget).

    The image is not 'the set of offsets that A does not touch'. For complement(4:2,24) = (2,3):(1,8), the image {0,1,8,9,16,17}
    contains 0, which A does touch, and it misses 3, 5, and 7.

    Build: sort the modes by stride, smallest first. Call the size of the region covered so far 'last'.
          emitted mode = (min_stride / last) : last. Then last = min_stride x (the shape of that mode).
    The remaining region is filled by ceil_div(cotarget, end) repeated modes.
    Trace: 4:2 (cotarget 24) gives (2:1), and last = 2*4 = 8. The rest is ceil(24/8) = 3 : 8, so the result is (2,3):(1,8).
    If A is injective, (A, complement(A)) is injective. If A has a stride-0 mode, it is injective only after the filter, and
    the original coordinates still repeat (for example, (2,2):(0,1)). The strides of the complement increase.

    If cotarget is omitted, cosize(A) is used. Shape-1 modes carry no information, so they are removed first.
    """
    if cotarget is None:
        cotarget = l.cosize()
    cotarget = product(cotarget) if is_tuple(cotarget) else cotarget
    fs, fd = flatten(l.shape), flatten(l.stride)
    modes = [(s, d) for s, d in zip(fs, fd) if s != 1]
    if not modes:  # A == 1:0, so everything is empty
        return coalesce(Layout(cotarget, 1)) if cotarget > 1 else Layout(1, 0)
    # layout.hpp:1236. The C++ complement first calls filter(layout), which removes shape-1 modes and *all* stride-0 modes.
    # A stride-0 mode only points to the same offset again. It makes no new offset, so the complement ignores it.
    # Example: complement((2,2):(0,1), 8) == complement(2:1, 8) == 4:2 (the same as CuTe)
    modes = [(s, d) for s, d in modes if d != 0]
    if not modes:  # If no modes remain, A is effectively 1:0
        return coalesce(Layout(cotarget, 1)) if cotarget > 1 else Layout(1, 0)
    modes.sort(key=lambda sd: sd[1])  # Same as a fold that picks the min stride each time
    res_shape: List[int] = []
    res_stride: List[int] = [1]  # Width covered so far (last stride)
    for s, d in modes:
        new_shape = d // res_stride[-1]
        # Note: the d % last check below is *deliberately* stricter than CuTe. CuTe uses a static_assert on static layouts
        #       for a similar condition, but this oracle rejects every combination that does not divide evenly, so the brute-force check
        #       sees only cases that are always defined.
        assert d % res_stride[-1] == 0, "stride does not divide the covered width in complement (this oracle rejects it)."
        assert new_shape != 0, "Non-injective Layout detected in complement."
        res_shape.append(new_shape)
        res_stride.append(d * s)
    # res_stride[-1] is the offset position after the last mode is done
    # The loop above must build (shape_i = d_i/last, stride_i = last) pairs, so the stride list is reordered.
    shapes_out = res_shape
    strides_out = res_stride[:-1]  # Stride of each new mode = last at that point
    rest_shape = ceil_div(cotarget, res_stride[-1])
    # Append (rest_shape : res_stride[-1]) as the last mode, then coalesce (this also removes shape-1 modes).
    shapes_out = shapes_out + [rest_shape]
    strides_out = strides_out + [res_stride[-1]]
    return coalesce(Layout(tuple(shapes_out), tuple(strides_out)))


# -----------------------------------------------------------------------------
# 6. logical_divide / logical_product  (layout.hpp)
# -----------------------------------------------------------------------------
def logical_divide(a: Layout, tiler, strong: bool = False) -> Layout:
    """A ⊘ B = A ∘ (B, complement(B, size(A))). Shape: (tile, rest).

    It splits the index space of A into the tile that B chooses and the rest.
    If tiler is an int, use `n:1`. If it is a tuple, use by-mode. If it is None, keep that mode as it is.
    """
    if tiler is None:
        return a
    if isinstance(tiler, int):
        return logical_divide(a, Layout(tiler, 1), strong)
    if isinstance(tiler, tuple):
        assert len(tiler) <= a.rank(), "logical_divide: too many modes in tiler"
        modes = [logical_divide(a.mode(k), tiler[k], strong) if k < len(tiler) else a.mode(k) for k in range(a.rank())]
        return make_layout(*modes)
    return composition(a, make_layout(tiler, complement(tiler, coalesce(a).size())), strong)


def logical_product(block: Layout, tiler) -> Layout:
    """A ⊗ B = (A, complement(A, size(A)*cosize(B)) ∘ B). Shape: (block, repeats).

    It stamps block A several times, in the order that B sets, without overlaps.
    """
    if tiler is None:
        return block
    if isinstance(tiler, int):
        return logical_product(block, Layout(tiler, 1))
    if isinstance(tiler, tuple):
        assert len(tiler) <= block.rank(), "logical_product: too many modes in tiler"
        modes = [logical_product(block.mode(k), tiler[k]) if k < len(tiler) else block.mode(k)
                 for k in range(block.rank())]
        return make_layout(*modes)
    return make_layout(block, composition(complement(block, block.size() * tiler.cosize()), tiler))


# -----------------------------------------------------------------------------
# 7. Check helpers
# -----------------------------------------------------------------------------
def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def L(shape_stride: str) -> Layout:
    """Parses a string such as '(2,(1,6)):(1,(6,2))' into a Layout, so the example inputs match the document."""
    s, d = shape_stride.replace(" ", "").split(":")
    return Layout(_parse(s), _parse(d))


def _parse(txt: str) -> IntTuple:
    # A small recursive descent parser. It accepts only digits and brackets. It does not use eval, because the input is not trusted.
    pos = 0

    def parse() -> IntTuple:
        nonlocal pos
        if txt[pos] == "(":
            pos += 1
            items = []
            while txt[pos] != ")":
                items.append(parse())
                if txt[pos] == ",":
                    pos += 1
            pos += 1
            return tuple(items)
        j = pos
        while pos < len(txt) and (txt[pos].isdigit() or txt[pos] == "-"):
            pos += 1
        return int(txt[j:pos])

    return parse()


# -----------------------------------------------------------------------------
# 8. Demo 1: basics (idx2crd / crd2idx / size / cosize / flatten)
# -----------------------------------------------------------------------------
def demo_basics() -> None:
    print("\n=== [1] IntTuple / colex / Layout calls ===")
    # colex of shape (4,2): idx = c0 + 4*c1
    check(idx2crd(5, (4, 2)) == (1, 1), "colex 5 -> (1,1)")
    check(idx2crd(6, (4, 2)) == (2, 1), "colex 6 -> (2,1)")
    # Hierarchical shape ((2,2),3): unpack idx from the innermost level
    check(idx2crd(7, ((2, 2), 3)) == ((1, 1), 1), "hier colex 7")
    # Round trip: for a compact column-major layout, crd2idx(idx2crd(i)) == i
    shp = ((2, 3), (2, 2))
    lay = Layout(shp)
    check(lay.image() == list(range(lay.size())), "compact col-major image is identity")
    for i in range(lay.size()):
        check(lay(idx2crd(i, shp)) == i, "crd2idx(idx2crd(i)) == i")

    # Layout call: an integer index and a coordinate give the same offset (colex links the two forms)
    a = Layout((4, 2), (1, 8))  # layout with padding
    check(a(5) == a((1, 1)) == 1 + 8, "Layout call int/coord equivalence")
    check(a.size() == 8 and a.cosize() == 12, "size vs cosize with padding")
    # row-major (4,8):(8,1): coordinate (r,c) -> 8r + c
    rm = Layout((4, 8), (8, 1))
    check(rm((2, 3)) == 19 and rm(2 + 4 * 3) == 3 * 1 + 2 * 8, "row-major call")
    # flatten: the hierarchy disappears, and the function stays the same
    h = Layout(((2, 2), (3, 2)), ((1, 4), (2, 12)))
    f = flatten_layout(h)
    check(f.shape == (2, 2, 3, 2) and f.stride == (1, 4, 2, 12), "flatten layout")
    check(same_function(h, f), "flatten preserves function")
    print(f"  (4,2):(1,8) size={a.size()} cosize={a.cosize()}   row-major (4,8):(8,1)(2,3)={rm((2,3))}")
    print("[worked] colex idx2crd/crd2idx, size/cosize, flatten OK")


# -----------------------------------------------------------------------------
# 9a. Demo 1b: the 2x4 hand drill (the first case of every topic, small enough to do on paper)
# -----------------------------------------------------------------------------
def demo_hand_drill() -> None:
    print("\n=== [1b] 2x4 hand drill: index -> coordinate (colex) -> offset ===")
    expect = {"(2,4):(1,2)": list(range(8)), "(2,4):(4,1)": [0, 4, 1, 5, 2, 6, 3, 7]}
    for txt, want in expect.items():
        lay = L(txt)
        print(f"  layout {txt}: offset = m*{lay.stride[0]} + n*{lay.stride[1]}")
        print(f"  {'index i':>8} {'coordinate (m, n)':>18} {'offset':>7}")
        offs = []
        for i in range(8):
            crd = idx2crd(i, lay.shape)
            off = lay(crd)
            offs.append(off)
            print(f"  {i:8d} {str(crd):>18} {off:7d}")
        check(offs == want, f"hand drill {txt}: {offs} != {want}")
        check(sorted(offs) == list(range(8)), f"hand drill {txt} is not a bijection onto 0..7")
    print("[worked] 2x4 hand drill matches the paper calculation OK")


# -----------------------------------------------------------------------------
# 9. Demo 2: official document examples (worked examples)
# -----------------------------------------------------------------------------
def demo_worked_examples() -> None:
    print("\n=== [2] Official CuTe layout algebra document examples ===")
    # --- coalesce (official document) -------------------------------------------------
    r = coalesce(L("(2,(1,6)):(1,(6,2))"))
    check(r == Layout(12, 1), f"coalesce example got {r}")
    print(f"  coalesce (2,(1,6)):(1,(6,2)) = {r}")
    # Extra: no merge when the strides do not chain
    r = coalesce(L("(2,4):(1,3)"))
    check(r == L("(2,4):(1,3)"), f"non-mergeable stays: {r}")
    # Extra: shape-1 modes disappear. If all modes are 1, the result is 1:0
    check(coalesce(L("(1,4):(7,1)")) == Layout(4, 1), "shape-1 dropped")
    check(coalesce(L("(1,1):(5,6)")) == Layout(1, 0), "all-ones -> 1:0")
    # A fully contiguous layout such as (4,(3,2)):(1,(4,12)) from the document becomes 24:1
    check(coalesce(L("(4,(3,2)):(1,(4,12))")) == Layout(24, 1), "contiguous hier -> 24:1")

    # --- composition ----------------------------------------------------------
    r = composition(L("20:2"), L("(5,4):(4,1)"))
    check(r == L("(5,4):(8,2)"), f"composition (20:2)o((5,4):(4,1)) got {r}")
    print(f"  composition (20:2)∘((5,4):(4,1)) = {r}")
    # Another classic example from the document: (10,2):(16,4) ∘ (5,4):(1,5) = (5,(2,2)):(16,(80,4))
    r = composition(L("(10,2):(16,4)"), L("(5,4):(1,5)"))
    check(r == L("(5,(2,2)):(16,(80,4))"), f"composition doc example 2 got {r}")
    print(f"  composition (10,2):(16,4)∘(5,4):(1,5) = {r}")
    # Document example: A = (6,2):(8,2), B = (4,3):(3,1) gives ((2,2),3):((24,2),8)
    r = composition(L("(6,2):(8,2)"), L("(4,3):(3,1)"))
    check(r == L("((2,2),3):((24,2),8)"), f"composition doc example 3 got {r}")
    print(f"  composition (6,2):(8,2)∘(4,3):(3,1) = {r}")
    # By-mode (tuple tiler): A=(8,16):(1,8) with a (4,8) tile. Each mode is composed separately.
    r = composition(Layout((8, 16), (1, 8)), (4, 8))
    check(r == L("(4,8):(1,8)"), f"by-mode composition got {r}")

    # --- complement -----------------------------------------------------------
    r = complement(L("4:2"), 24)
    check(r == L("(2,3):(1,8)"), f"complement(4:2,24) got {r}")
    print(f"  complement(4:2, 24) = {r}")
    check(complement(L("4:1"), 24) == L("6:4"), "complement(4:1,24)=6:4")
    # CuTe calls filter() before complement and drops all stride-0 modes (layout.hpp:1236).
    r0 = complement(Layout((2, 2), (0, 1)), 8)
    check(r0 == L("4:2"), f"complement((2,2):(0,1),8) should be 4:2 like CuTe, got {r0}")
    print(f"  complement((2,2):(0,1), 8) = {r0}   (the stride-0 mode is removed by filter)")
    # composition can differ pointwise from A(B(i)) for a multi-mode (non-injective) B (the counterexample in the docstring)
    A_, B_ = Layout((2, 2), (9, 6)), Layout((2, 2), (1, 1))
    C_ = composition(A_, B_, strong=True)
    check(C_(3) == 18 and A_(B_(3)) == 6, f"multi-mode composition counterexample C(3)={C_(3)} A(B(3))={A_(B_(3))}")
    print(f"  composition((2,2):(9,6), (2,2):(1,1))(3) = {C_(3)}  != A(B(3)) = {A_(B_(3))}  (composed per mode, so not pointwise)")
    A2, B2 = Layout((6, 2), (1, 100)), Layout((3, 2), (2, 3))
    C2 = composition(A2, B2, strong=True)
    check(len(set(B2.image())) == B2.size(), "B2 is injective")
    check(C2 == Layout((3, 2), (2, 3)) and C2(5) == 7 and A2(B2(5)) == 101,
          f"injective multi-mode counterexample C(5)={C2(5)} A(B(5))={A2(B2(5))}")
    print(f"  composition((6,2):(1,100), (3,2):(2,3)) = {C2}; C(5) = {C2(5)} != A(B(5)) = {A2(B2(5))}  (not pointwise, even though B is injective)")
    # --- weak divisibility case: CuTe's static check (layout.hpp:1077) passes, but the function differs from A(B(i)) ---
    # A = (3,6):(2,3), B = 6:2. Take B's stride 2 against the first A mode, of size 3:
    # (rest_stride % curr_shape == 0) -> 2 % 3 != 0   : not divisible
    # (rest_stride <  curr_shape)     -> 2 < 3         : true, so this 'or' lets the weak check pass.
    # Traced by hand: next_shape = ceil(3/2) = 2, the first result mode = (2 : 2*2 = 4), rest_shape = 6/2 = 3, rest_stride = ceil(2/3) = 1,
    #   last mode (3 : 1*3 = 3), so C = (2,3):(4,3). This matches the flow of composition_impl in layout.hpp.
    Aw, Bw = L("(3,6):(2,3)"), L("6:2")
    Cw = composition(Aw, Bw)                                  # Default (weak) mode: passes, as CuTe does
    fc, fab = [Cw(i) for i in range(Bw.size())], [Aw(Bw(i)) for i in range(Bw.size())]
    check(Cw == L("(2,3):(4,3)"), f"weak case should compose to (2,3):(4,3) like layout.hpp, got {Cw}")
    check(fc == [0, 4, 3, 7, 6, 10] and fab == [0, 4, 5, 6, 10, 11], f"weak case values: C={fc} A(B)={fab}")
    check(fc != fab, "weak case must NOT equal A(B(i))")
    try:
        composition(Aw, Bw, strong=True)
        check(False, "strong=True should reject the weak-divisibility case")
    except AssertionError as e:
        check("Strong divisibility" in str(e), f"unexpected rejection reason: {e}")
    print(f"  weak case (3,6):(2,3) ∘ 6:2 = {Cw}   C(i) = {fc}   but A(B(i)) = {fab}   <- not the same function")
    print("    -> CuTe's static check passes (2%3!=0, but 2<3), yet the composed layout is not f_A∘f_B. strong=True rejects this combination.")
    check(complement(L("(2,4):(1,2)"), 16) == L("2:8"), "complement((2,4):(1,2),16)=2:8")
    check(complement(L("(2,2):(1,6)"), 24) == L("(3,2):(2,12)"), "complement((2,2):(1,6),24)=(3,2):(2,12)")
    check(complement(L("6:1"), 24) == L("4:6"), "complement(6:1,24)=4:6")

    # --- logical_divide (multimode example from the document) --------------------------------
    A = L("(4,2,3):(2,1,8)")
    B = L("4:2")
    r = logical_divide(A, B)
    check(r == L("((2,2),(2,3)):((4,1),(2,8))"), f"logical_divide doc got {r}")
    print(f"  logical_divide((4,2,3):(2,1,8), 4:2) = {r}")
    # Divide of a contiguous layout: 12:1 ⊘ 4:1 = (4,3):(1,4)
    r = logical_divide(L("12:1"), L("4:1"))
    check(r == L("(4,3):(1,4)"), f"logical_divide 12:1 / 4:1 got {r}")
    # By-mode divide: (8,16):(1,8) with a (4,8) tiler gives ((4,2),(8,2)):((1,4),(8,64))
    r = logical_divide(Layout((8, 16), (1, 8)), (4, 8))
    check(r == L("((4,2),(8,2)):((1,4),(8,64))"), f"by-mode logical_divide got {r}")
    print(f"  logical_divide((8,16):(1,8), (4,8)) = {r}")

    # --- logical_product ------------------------------------------------------
    r = logical_product(L("(2,2):(4,1)"), L("6:1"))
    check(r == L("((2,2),(2,3)):((4,1),(2,8))"), f"logical_product doc got {r}")
    print(f"  logical_product((2,2):(4,1), 6:1) = {r}")
    r = logical_product(L("4:1"), L("3:1"))
    check(r == L("(4,3):(1,4)"), f"logical_product 4:1 x 3:1 got {r}")
    # Key point of the document: the divide and the product above build the same Layout from different directions
    check(logical_divide(A, B) == logical_product(L("(2,2):(4,1)"), L("6:1")), "divide == product (official)")
    # By-mode product: repeat (2,5):(5,1) with (3,4)
    r = logical_product(Layout((2, 5), (5, 1)), (3, 4))
    # Each mode is independent: 2:5 ⊗ 3:1 = (2,3):(5,1), and 5:1 ⊗ 4:1 = (5,4):(1,5). Offsets may overlap between modes, which is normal.
    check(r == L("((2,3),(5,4)):((5,1),(1,5))"), f"by-mode logical_product got {r}")
    print(f"  logical_product((2,5):(5,1), (3,4)) = {r}")
    print("[worked] All official document examples match")


# -----------------------------------------------------------------------------
# 10. Demo 3: brute-force property checks
# -----------------------------------------------------------------------------
def _random_injective_layout(rng: random.Random) -> Layout:
    """Random layout where complement is defined (injective, and the stride chain divides evenly).
    Sort the modes by stride. Build them so that d_{k+1} = d_k * s_k * gap,
    then shuffle the mode order. This checks shuffled strides without a hierarchy."""
    nmodes = rng.randint(1, 3)
    shapes = [rng.randint(2, 4) for _ in range(nmodes)]
    d = rng.choice([1, 2, 3])
    strides = []
    for s in shapes:
        strides.append(d)
        d = d * s * rng.choice([1, 1, 2])
    order = list(range(nmodes))
    rng.shuffle(order)
    return Layout(tuple(shapes[k] for k in order), tuple(strides[k] for k in order))


def _random_rhs(rng: random.Random) -> Tuple[Layout, bool]:
    """Candidate right-hand side B for composition. Returns (layout, strict).
    If strict=True, B must satisfy 'C(i) == A(B(i))' by definition:
      - rank-1 B (s:d)                 : A∘(s:d) is the core definition of composition
      - compact tile * k (B(i) = k*i)  : even with a hierarchy, B is a 1D arithmetic sequence, so no carry between modes
    strict=False (any multi-mode B) guarantees only the distributive law:
      A∘(B0,B1) = (A∘B0, A∘B1), not A(B0+B1). If A is nonlinear, B0+B1 gives different values when it
      crosses a mode boundary of A. This difference is the most common misunderstanding when first learning composition."""
    kind = rng.randint(0, 2)
    if kind == 0:
        return Layout(rng.randint(1, 8), rng.randint(0, 6)), True
    if kind == 1:
        shape = (rng.randint(1, 4), rng.randint(1, 4))
        k = rng.randint(1, 4)
        return Layout(shape, tuple(k * d for d in compact_col_major(shape))), True
    return _random_layout(rng, max_modes=2, max_shape=5, max_stride=6), False


def prop_composition(trials: int = 4000, seed: int = 0) -> Tuple[int, int, int]:
    """(a) strict B: composition(A,B)(i) == A(B(i)) for all i in [0,size(B)).
       (b) General B: check C(c) == sum_k (A∘B_k)(c_k) (the distributive law) for each mode coordinate c.
    A combination that breaks a divisibility condition raises AssertionError, which means 'undefined'. This is the same as CuTe's static_assert."""
    rng = random.Random(seed)
    strict_ok = distrib_ok = skipped = 0
    for _ in range(trials):
        a = _random_layout(rng)
        b, strict = _random_rhs(rng)
        try:
            c = composition(a, b, strong=True)
        except AssertionError:
            skipped += 1
            continue
        # If B goes past the domain of A, read A by extending its last mode (the meaning of coalesce_x).
        if strict:
            for i in range(b.size()):
                ref = _extended_call(a, b(i))
                check(c(i) == ref, f"composition mismatch: A={a} B={b} C={c} i={i} got {c(i)} want {ref}")
            strict_ok += 1
        elif is_tuple(b.shape):
            for i in range(b.size()):
                crd = idx2crd(i, b.shape)
                want = sum(_extended_call(a, crd2idx(ck, bs, bd)) for ck, bs, bd in zip(crd, b.shape, b.stride))
                check(c(i) == want, f"distributivity mismatch: A={a} B={b} C={c} i={i}")
            distrib_ok += 1
    return strict_ok, distrib_ok, skipped


def prop_composition_weak(trials: int = 6000, seed: int = 5) -> Tuple[int, int, int, int]:
    """Property check for rank-1 B, including weak divisibility.
    For each (A, B=s:d), it tries both the default (weak) composition and the strong composition.
      - If strong also passes (the division condition really holds), composition(A,B)(i) == A(B(i)) must hold for *every* i (assert).
      - If only weak passes (strong rejects it), do not assume the functions match. Only count how far they differ.
        (CuTe's static check passes these combinations too. Some match by chance, so no single case is asserted.)
      - If both reject: it is 'undefined' (the same as CuTe's static_assert), so it is not counted.
    Returns (count passing strong, count passing only weak, count of those whose function differs, count rejected)."""
    rng = random.Random(seed)
    strong_ok = weak_only = weak_mismatch = rejected = 0
    for _ in range(trials):
        a = _random_layout(rng)
        b = Layout(rng.randint(1, 8), rng.randint(1, 6))      # B = s:d (rank-1), d >= 1
        try:
            cw = composition(a, b)
        except AssertionError:
            rejected += 1                                      # Even the weak check fails
            continue
        try:
            cs = composition(a, b, strong=True)
        except AssertionError:
            cs = None
        if cs is not None:
            for i in range(b.size()):
                ref = _extended_call(a, b(i))
                check(cw(i) == ref and cs(i) == ref, f"strong divisibility holds but A(B(i)) differs: A={a} B={b} C={cw} i={i}")
            strong_ok += 1
        else:
            weak_only += 1
            if any(cw(i) != _extended_call(a, b(i)) for i in range(b.size())):
                weak_mismatch += 1
    return strong_ok, weak_only, weak_mismatch, rejected


def _extended_call(a: Layout, off: int) -> int:
    """A(off). If off is larger than size(A), the last mode is extended to compute it (the meaning of coalesce_x).
    CuTe's composition treats A as a layout whose last mode is infinitely long."""
    fs, fd = flatten(a.shape), flatten(a.stride)
    total = 0
    rest = off
    for k, (s, d) in enumerate(zip(fs, fd)):
        if k == len(fs) - 1:
            total += rest * d
        else:
            total += (rest % s) * d
            rest //= s
    return total


def _random_layout(rng: random.Random, max_modes: int = 3, max_shape: int = 4, max_stride: int = 8) -> Layout:
    n = rng.randint(1, max_modes)
    shape = tuple(rng.randint(1, max_shape) for _ in range(n))
    stride = tuple(rng.randint(0, max_stride) for _ in range(n))
    return Layout(unwrap(shape), unwrap(stride))


def prop_complement(trials: int = 1500, seed: int = 1) -> int:
    """Properties of complement(A, M):
       (a) Disjoint: the offsets of A and B do not overlap, except at 0. So (A,B) is injective.
       (b) Strictly increasing: the offsets of B strictly increase (they are sorted).
       (c) Covering: size(A)*size(B) >= M, and the cosize of (A,B) >= M.
       (d) If A exactly fills [0,k) (compact), (A,B) is a bijection onto [0, size(A)*size(B)).
           (The loop below checks this only for compact cases.)
    """
    rng = random.Random(seed)
    n = 0
    for _ in range(trials):
        a = _random_injective_layout(rng)
        M = rng.randint(a.cosize(), a.cosize() * 5)
        b = complement(a, M)
        a_img = a.image()
        b_img = b.image()
        check(len(set(a_img)) == len(a_img), f"A not injective {a}")
        check(all(b_img[i] < b_img[i + 1] for i in range(len(b_img) - 1)), f"complement not increasing: {a},{M} -> {b}")
        both = [x + y for x in a_img for y in b_img]
        check(len(set(both)) == len(both), f"A and complement overlap: A={a} M={M} B={b}")
        check(a.size() * b.size() >= M, f"coverage size: A={a} M={M} B={b}")
        check(max(both) + 1 >= M, f"coverage cosize: A={a} M={M} B={b}")
        if sorted(a_img) == list(range(len(a_img))):   # (d) compact A
            check(sorted(both) == list(range(a.size() * b.size())), f"compact A: (A,B) not a bijection onto range: A={a} B={b}")
        n += 1
    return n


def prop_divide_product(trials: int = 400, seed: int = 2) -> int:
    """logical_divide(A,B) only permutes the image of A (the same set of offsets, and the same size);
    the first mode of logical_product(A,B) is A itself, and the whole result is injective."""
    rng = random.Random(seed)
    n = 0
    for _ in range(trials):
        a = _random_injective_layout(rng)
        # B is a compact tile whose size divides size(A)
        divs = [k for k in range(1, a.size() + 1) if a.size() % k == 0]
        k = rng.choice(divs)
        try:
            d = logical_divide(a, Layout(k, 1), strong=True)
        except AssertionError:
            continue  # no valid divisibility for this combination
        check(d.size() == a.size(), "divide preserves size")
        check(sorted(d.image()) == sorted(coalesce(a).image()), f"divide permutes image: A={a} k={k} -> {d}")
        # The first mode (the tile) equals the first k elements of A
        check([d.mode(0)(i) for i in range(k)] == [a(i) for i in range(k)], "first mode == tile")
        t = Layout(rng.randint(1, 4), 1)
        try:
            p = logical_product(a, t)
        except AssertionError:
            continue  # CuTe also rejects a combination where the complement shape does not divide by the size of t
        check(p.mode(0) == a, "product first mode is A")
        im = p.image()
        check(len(set(im)) == len(im), f"product injective: {a} x {t} = {p}")
        n += 1
    return n


def demo_properties() -> None:
    print("\n=== [3] brute-force property checks ===")
    strict_ok, distrib_ok, skipped = prop_composition()
    check(strict_ok >= 200 and distrib_ok >= 20, f"too few composition trials survived: {strict_ok}/{distrib_ok}")
    print(f"[prop] composition(A,B)(i)==A(B(i)) : {strict_ok} pairs OK, distributive law {distrib_ok} pairs OK "
          f"(rejected for a divisibility violation: {skipped})")
    sok, wonly, wmis, wrej = prop_composition_weak()
    check(sok >= 200 and wonly >= 50, f"weak-case generator produced too few cases: strong={sok} weak-only={wonly}")
    check(wmis >= 1, "generator must be able to produce at least one weak-divisibility case whose function differs from A(B(i))")
    print(f"[prop] composition rank-1 B : all {sok} cases where the strong condition holds match A(B(i)), "
          f"of the {wonly} cases that pass only weak, {wmis} differ from A(B(i)) (rejected: {wrej})")
    n = prop_complement()
    print(f"[prop] complement : {n} layouts; disjoint, increasing, and covering checks OK")
    n = prop_divide_product()
    print(f"[prop] logical_divide/product : {n} layouts; image kept and injective checks OK")
    # coalesce does not change the function (checked on random hierarchical layouts)
    rng = random.Random(3)
    for _ in range(2000):
        a = Layout(((rng.randint(1, 3), rng.randint(1, 3)), rng.randint(1, 4)),
                   ((rng.randint(0, 5), rng.randint(0, 5)), rng.randint(0, 5)))
        c = coalesce(a)
        check(same_function(a, c), f"coalesce changed function: {a} -> {c}")
        check(depth(c.shape) <= 1, "coalesce depth <= 1")
    print("[prop] coalesce : 2000 layouts; function kept, depth<=1")


# -----------------------------------------------------------------------------
# 11. Demo 4: TV-layout
# -----------------------------------------------------------------------------
def demo_tv_layout() -> None:
    """(Thread, Value) -> offset inside a tile. A toy example of the "TV layout" idea that TiledCopy and TiledMMA use.

    Note: the real TV layout of an MMA or copy atom is fixed for each instruction (for example, the mma.sync fragment layout). The numbers in this example
      are not those. This example shows only the principle: (T,V) -> offset must be a bijection so that the tile is covered once per cell.

    Tile: 8x8 column-major (offset = m + 8*n). Each of 32 threads holds 2 values (adjacent in the n direction).
      thread t = (tm, tn) in (8,4), value v in 2 -> m = tm, n = 2*tn + v
      offset = tm*1 + tn*16 + v*8       =>  TV = ((8,4),2):((1,16),8)
    TV is `(T,V) -> tile offset`. It must be a bijection (32*2 = 64 = 8*8) to cover every cell of the tile exactly once.
    """
    print("\n=== [4] TV-layout example ===")
    tv = Layout(((8, 4), 2), ((1, 16), 8))
    check(tv.size() == 64 and sorted(tv.image()) == list(range(64)), "TV must be a bijection onto the 8x8 tile")
    # Inverse map: offset -> (thread, value). It is built to draw the table.
    owner = {}
    for t in range(32):
        for v in range(2):
            owner[tv((t, v))] = (t, v)
    check(len(owner) == 64, "every cell owned once")
    print("  TV =", tv, "  (thread,value)->offset in 8x8 col-major tile")
    print("  each cell = id of the thread that owns it (row m, column n):")
    for m in range(8):
        print("   ", " ".join(f"{owner[m + 8 * n][0]:2d}" for n in range(8)))
    # The two values of one thread are adjacent in the n direction, but in column-major their offsets differ by 8.
    # A vector load needs stride 1, so column-major cannot be vectorized. Row-major gives a difference of 1, so it can.
    check(all(tv((t, 1)) - tv((t, 0)) == 8 for t in range(32)), "value stride = 8 (col-major: not vectorizable)")

    # If the real memory is row-major (8,8):(8,1), the address of coordinate (m,n) is 8m+n.
    # Lifting TV to the (m,n) coordinate space needs a ScaledBasis stride, so this check enumerates all cases (brute force).
    rowmajor = Layout((8, 8), (8, 1))
    for t in range(32):
        for v in range(2):
            off = tv((t, v))
            m, n = off % 8, off // 8
            check(rowmajor((m, n)) == 8 * m + n, "row-major address")
    # The loop above only checks the row-major definition (8m+n) again. It cannot fail for any TV.
    # The check below is the real content: the 2 values of a thread are 1 cell apart in memory (n is the last axis).
    # For 16-bit elements (BF16), the 2 adjacent values of a thread (4 B) can be read with one 32-bit load.
    check(all(rowmajor((tv((t, 1)) % 8, tv((t, 1)) // 8)) - rowmajor((tv((t, 0)) % 8, tv((t, 0)) // 8)) == 1
              for t in range(32)), "row-major contiguous pair")
    # The same TV, built with layout algebra: thr (8,4):(1,16) and val 2:8 are combined with `make_layout`.
    thr, val = Layout((8, 4), (1, 16)), Layout(2, 8)
    check(make_layout(thr, val) == tv, "TV == (Thr, Val)")
    # logical_product(thr, val) = (thr, complement(thr, size(thr)*cosize(val)) ∘ val).
    # This is *not* a layout that covers the 8x8 tile once. It replicates the thr tile (size 32, cosize 56) along the stride of val,
    # so offsets leave the tile (cosize > 64). This check tests only that it is injective.
    prod = logical_product(thr, val)
    check(prod.size() == 64 and len(set(prod.image())) == 64, "logical_product(thr,val) injective")
    check(prod.cosize() > 64, "product replicates beyond the 8x8 tile (does not tile it once)")
    print("  logical_product(thr, val) =", prod, f"(cosize={prod.cosize()}: replicates the thread tile; it does not cover the 8x8 tile once)")
    print("[worked] TV-layout bijection and vector adjacency OK")


# -----------------------------------------------------------------------------
# 12. GPU-only snippet (runs on a GPU host; the B300 verification record is on the line below)
# -----------------------------------------------------------------------------
CUTE_DSL_SNIPPET = r'''
# verified on NVIDIA B300 (cc 10.3), driver 580.178.04, CUDA 13.4 nvcc, torch 2.13.0+cu130, nvidia-cutlass-dsl 4.8.0/4.9.0 (the B300 run record is in the chapter); real CuTe C++ twin: ch05_cute_layout_b300.cu
# How to check the same examples directly in the CuTe DSL (Python). It needs the cutlass Python DSL installed.
import cutlass.cute as cute

@cute.jit
def layout_algebra_demo():
    A = cute.make_layout((4, 2, 3), stride=(2, 1, 8))
    B = cute.make_layout(4, stride=2)
    cute.printf("{}", cute.logical_divide(A, B))   # ((2,2),(2,3)):((4,1),(2,8))
    cute.printf("{}", cute.complement(B, 24))      # (2,3):(1,8)
    cute.printf("{}", cute.coalesce(cute.make_layout((2, (1, 6)), stride=(1, (6, 2)))))  # 12:1

layout_algebra_demo()
'''


def gpu_cute_dsl_demo() -> None:
    """Call only on a GPU host with the CuTe DSL installed. Skipped when no GPU is present."""
    if not _HAVE_CUTE_DSL:
        print("[GPU path skipped] cutlass.cute is not installed. Run the CuTe DSL comparison with CUTE_DSL_SNIPPET on a GPU host.")
        return
    print("[GPU path available] cutlass.cute found. Try running CUTE_DSL_SNIPPET with @cute.jit (this script only prints this hint)")


def main() -> int:
    print(f"python = {sys.executable}")
    demo_basics()
    demo_hand_drill()
    demo_worked_examples()
    demo_properties()
    demo_tv_layout()
    gpu_cute_dsl_demo()
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
