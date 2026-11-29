"""Round-off error: bound |kernel_Float - kernel_Real| by one pass over the computation tree.

Every real-valued node in the kernel_Real term came from exactly one rounded float op, so
we propagate first-order bounds bottom-up (standard model fl(x op y) = (x op y)(1+d),
|d| <= u).  Each node carries (M, E, R, pos):
    M   upper bound on |value|         E   absolute error bound
    R   relative error bound           pos value is known positive
Aggregates (summarised loops) use closed forms, e.g. recursive summation of n terms:
    E = n*E_b + (n-1)*u*n*M_b,   and for positive terms   R = R_b + (n-1)*u.
Loop counts are maximised under the precondition with z3's optimiser.
The tensor-core rounding model is not needed here (no mma); ex2.approx is modelled by
its documented max relative error.
"""
from __future__ import annotations

import math

import z3

from . import terms as T

U = 2.0 ** -24          # f32 unit roundoff
EX2_REL = 2.0 ** -22    # ex2.approx.f32 max relative error (PTX ISA: 2^-22.5)
INF = math.inf


def bound(ver, expr, ctx, kind):
    an = _Analysis(ver, ctx)
    M, E, R, pos = an.walk(expr)
    if kind == "rel":
        return R if R < INF else None
    v = min(E, R * M)
    return v if v < INF else None


class _Analysis:
    def __init__(self, ver, ctx):
        self.ver = ver
        self.ctx = ctx
        self.cache = {}
        self.in_bound = max(t.bound for t in ver.tensors if t.role == "input")

    def nmax(self, n):
        from .intlift import Lifter
        L = Lifter()
        o = z3.Optimize()
        o.set("timeout", 20000)
        o.add(*[L.lift(c) for c in list(self.ver.base) + list(self.ctx)])
        h = o.maximize(L.lift(n))
        o.add(*L.side, *L.links())
        if o.check() != z3.sat:
            return INF
        v = o.upper(h)
        return float(v.as_long()) if z3.is_int_value(v) else INF

    def walk(self, e):
        k = e.get_id()
        hit = self.cache.get(k)
        if hit is None or not hit[0].eq(e):
            hit = (e, self._walk(e))
            self.cache[k] = hit
        return hit[1]

    def _walk(self, e):
        if z3.is_rational_value(e):
            c = float(e.as_fraction())
            return abs(c), 0.0, 0.0, c > 0
        if e.eq(T.LOG2E):
            return 1.4427, 1.4427 * U, U, True
        if e.eq(T.LN2):
            return 0.6932, 0.0, 0.0, True
        if z3.is_const(e) and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            b = self.ver.spec.param_bounds.get(str(e), INF)
            return b, 0.0, 0.0, False
        if not z3.is_app(e):
            return INF, INF, INF, False
        d = e.decl()
        name = d.name()
        ch = e.children()
        if name == "MemF32L":
            return self.in_bound, 0.0, 0.0, False
        agg = T.agg_of(e)
        if agg is not None:
            n = self.nmax(ch[0])
            Mb, Eb, Rb, pb = self.walk(agg.body)
            if agg.op == "max":
                return Mb, Eb, Rb, pb
            M = n * Mb
            E = n * Eb + max(n - 1, 0) * U * n * Mb
            R = Rb + max(n - 1, 0) * U if pb else INF
            return M, E, R, pb
        if name == "exp":
            arg = ch[0]
            # ex2(t * LN2): strip the LN2 artefact of our ex2 semantics; t is a float value
            if z3.is_mul(arg) and any(c.eq(T.LN2) for c in arg.children()):
                rest = [c for c in arg.children() if not c.eq(T.LN2)]
                Mt, Et, _, _ = self.walk(rest[0] if len(rest) == 1 else z3.Product(*rest))
                Ey = Et
            else:   # exp(t) computed as ex2(fl(t * fl(log2 e))): two extra relative errors
                Mt, Et, _, _ = self.walk(arg)
                Ey = 1.4427 * (Et + Mt * 2 * U)
            return INF, INF, Ey * 0.6932 * 1.01 + EX2_REL, True
        kd = d.kind()
        vals = [self.walk(c) for c in ch]
        if kd == z3.Z3_OP_ADD or kd == z3.Z3_OP_SUB:
            M = sum(v[0] for v in vals)
            nr = len(vals) - 1
            E = sum(v[1] for v in vals) + nr * U * M
            pos = kd == z3.Z3_OP_ADD and all(v[3] for v in vals)
            R = max(v[2] for v in vals) + nr * U if pos else INF
            return M, E, R, pos
        if kd == z3.Z3_OP_UMINUS:
            M, E, R, _ = vals[0]
            return M, E, R, False
        if kd == z3.Z3_OP_MUL:
            M = math.prod(v[0] for v in vals)
            R = sum(v[2] for v in vals) + (len(vals) - 1) * U
            if R < INF:
                E = R * M
            else:   # first order: sum_i E_i * prod_{j != i} M_j  + rounding
                E = sum(vals[i][1] * math.prod(v[0] for k, v in enumerate(vals) if k != i)
                        for i in range(len(vals))) + (len(vals) - 1) * U * M
            return M, E, R, all(v[3] for v in vals)
        if kd == z3.Z3_OP_DIV:
            (Ma, Ea, Ra, pa), (Mb, Eb, Rb, pb) = vals
            R = Ra + Rb + U
            return INF, INF, R, pa and pb
        if kd == z3.Z3_OP_ITE:
            a, b = vals[1], vals[2]
            return max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]), a[3] and b[3]
        return INF, INF, INF, False
