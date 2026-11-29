"""Shared z3 vocabulary: symbolic values, memory, transcendental functions, aggregates.

Two semantics are tracked side by side for every integer:
  * machine (``m``): the PTX bit-vector of the declared width, wrapping on overflow;
  * ideal   (``i``): the same computation over 128-bit integers, i.e. the
    mathematical value the programmer meant.  Whenever the two disagree at an
    address or a comparison we have an integer-wraparound bug.

Floats are interpreted over the reals (``kernel_Real`` in the TensorLean write-up);
rounding is bounded separately by the round-off analysis.
"""
from __future__ import annotations

import itertools
import struct
from dataclasses import dataclass, field
from fractions import Fraction

import z3

IW = 128                       # ideal integer width
BV64 = z3.BitVecSort(64)
REAL = z3.RealSort()

# ---- global memory: one uninterpreted function per element kind, keyed by machine address
# f32 loads are keyed by (machine address, ideal address); they agree whenever the
# overflow check is proved, and the Int-lifted checks key memory by the ideal address.
MemF32L = z3.Function("MemF32L", BV64, z3.BitVecSort(128), REAL)
MemI32 = z3.Function("MemI32", BV64, z3.BitVecSort(32))
MemI64 = z3.Function("MemI64", BV64, z3.BitVecSort(64))

# ---- transcendental functions (uninterpreted in kernel_Real and in specs)
Exp = z3.Function("exp", REAL, REAL)
Log = z3.Function("log", REAL, REAL)
Sqrt = z3.Function("sqrt", REAL, REAL)
LN2 = z3.Real("LN2")
LOG2E = z3.Real("LOG2E")
NEG_INF = z3.Real("NEG_INF")
POS_INF = z3.Real("POS_INF")
BIG = z3.RealVal(2 ** 100)


def real_axioms():
    return [LN2 * LOG2E == 1, LN2 > 0.69, LN2 < 0.70, NEG_INF < -BIG, POS_INF > BIG]


_fresh = itertools.count()


def fresh_name(prefix):
    return f"{prefix}!{next(_fresh)}"


def ext(bv, signed, width=IW):
    w = bv.size()
    if w == width:
        return bv
    if w > width:
        return z3.Extract(width - 1, 0, bv)
    return z3.SignExt(width - w, bv) if signed else z3.ZeroExt(width - w, bv)


def bvval(v, w):
    return z3.BitVecVal(v % (1 << w), w)


def ival(v):
    return z3.BitVecVal(v % (1 << IW), IW)


def is_const_expr(e):
    e = z3.simplify(e)
    return z3.is_bv_value(e) or z3.is_rational_value(e) or z3.is_true(e) or z3.is_false(e)


# ----------------------------------------------------------------------------- values
@dataclass
class IV:
    """Integer value: machine bit-vector + ideal 128-bit integer."""
    m: z3.BitVecRef
    i: z3.BitVecRef
    space: str | None = None     # 'global' | 'shared' | 'param' pointer provenance

    @property
    def w(self):
        return self.m.size()


@dataclass
class FV:
    """Float value: real-number semantics + round-off metadata (mag/err upper bounds)."""
    r: z3.ArithRef
    mag: object = None   # z3 Real upper bound on |value|, or None = unknown
    err: object = None   # z3 Real upper bound on |float - real|, or None = unknown


@dataclass
class PV:
    m: z3.BoolRef
    i: z3.BoolRef


def f32_from_bits(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f64_from_bits(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


KNOWN_CONSTS = {  # f32 bit pattern -> exact symbolic constant it approximates
    0x3FB8AA3B: LOG2E,
    0x3F317218: LN2,
}


def real_const(bits, double=False):
    """Map a PTX float immediate to (exact real term, representation error)."""
    if not double and bits in KNOWN_CONSTS:
        return KNOWN_CONSTS[bits], 2.0 ** -24
    v = f64_from_bits(bits) if double else f32_from_bits(bits)
    if v == float("-inf"):
        return NEG_INF, 0.0
    if v == float("inf"):
        return POS_INF, 0.0
    if v != v:
        raise ValueError("NaN immediate")
    return z3.RealVal(Fraction(v)), 0.0


# ----------------------------------------------------------------------------- max helper
_MAX_ARGS: dict = {}


def rmax(a, b):
    e = z3.If(a >= b, a, b)
    _MAX_ARGS[e.get_id()] = (a, b)
    return e


def rmin(a, b):
    return z3.If(a <= b, a, b)


def max_args(e):
    """(a, b) if e is structurally If(a >= b, a, b), i.e. max(a, b)"""
    if not z3.is_app_of(e, z3.Z3_OP_ITE):
        return None
    c, t, f = e.children()
    if z3.is_app_of(c, z3.Z3_OP_GE) and c.children()[0].eq(t) and c.children()[1].eq(f):
        return t, f
    return None


# ----------------------------------------------------------------------------- aggregates
@dataclass
class Agg:
    """Fold of a semiring operator over j in [0, n): op in {'+', 'max'}."""
    op: str
    j: z3.BitVecRef
    body: z3.ExprRef
    fvs: list
    fn: z3.FuncDeclRef
    origin: str = "kernel"

    def instantiate(self, args, j_new):
        n, rest = args[0], args[1:]
        sub = list(zip(self.fvs, rest)) + [(self.j, j_new)]
        return n, z3.substitute(self.body, *sub) if sub else self.body


AGGS: dict = {}  # func decl name -> Agg


def free_consts(e):
    seen, out, stack = set(), [], [e]
    while stack:
        x = stack.pop()
        if x.get_id() in seen:
            continue
        seen.add(x.get_id())
        if z3.is_const(x) and x.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            out.append(x)
        elif z3.is_app(x):
            stack.extend(x.children())
    return out


def make_agg(op, n, j, body, origin="kernel"):
    """Create the term Fold_op(j < n) body(j) as an uninterpreted application."""
    glob = {LN2.get_id(), LOG2E.get_id(), NEG_INF.get_id(), POS_INF.get_id()}
    fvs = [c for c in free_consts(body) if not c.eq(j) and c.get_id() not in glob]
    fvs.sort(key=lambda c: str(c))
    name = fresh_name(f"{'sum' if op == '+' else 'max'}_{origin}")
    fn = z3.Function(name, *([n.sort()] + [c.sort() for c in fvs] + [REAL]))
    AGGS[name] = Agg(op, j, body, fvs, fn, origin)
    return fn(n, *fvs)


def agg_of(term):
    if z3.is_app(term) and term.decl().name() in AGGS:
        return AGGS[term.decl().name()]
    return None


def collect_aggs(e, out=None):
    """All aggregate applications occurring in e (including inside other aggs' bodies)."""
    out = {} if out is None else out
    seen, stack = set(), [e]
    while stack:
        x = stack.pop()
        if not z3.is_app(x) or x.get_id() in seen:
            continue
        seen.add(x.get_id())
        a = agg_of(x)
        if a is not None:
            out[x.get_id()] = x
        stack.extend(x.children())
    return list(out.values())


def agg_depth(term):
    a = agg_of(term)
    if a is None:
        return 0
    inner = collect_aggs(a.body)
    return 1 + max((agg_depth(t) for t in inner), default=0)
