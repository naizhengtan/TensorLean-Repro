"""Lift ideal (128-bit bit-vector) formulas to mathematical integers.

Ideal integers never wrap within 128 bits for the shapes we consider, so translating
them to z3's Int theory is exact; it turns hard bit-blasted 128-bit multiplications
(``row*stride < rows*stride``) into nonlinear integer arithmetic that z3's nlsat
proves quickly.  Machine-width sub-terms that remain (e.g. results of bitwise ops) are
kept as bit-vectors and linked to their Int counterparts with bv2int.
"""
from __future__ import annotations

import z3

from . import terms as T


class NotLiftable(Exception):
    pass


Z = z3.Z3_OP_BNUM


class Lifter:
    def __init__(self):
        self.cache = {}
        self.side = []
        self.leaves = {}        # (name, signed) -> Int const
        self.raw = {}           # name -> BV const used raw
        self.fns = {}

    def leaf(self, x, signed):
        key = (x.decl().name(), signed)
        if key not in self.leaves:
            w = x.size()
            v = z3.Int(f"{x.decl().name()}#{'s' if signed else 'u'}")
            lo, hi = (-(1 << (w - 1)), 1 << (w - 1)) if signed else (0, 1 << w)
            if w == T.IW:
                lo, hi = -(1 << (w - 1)), 1 << (w - 1)
            self.side += [v >= lo, v < hi]
            other = self.leaves.get((key[0], not signed))
            if other is not None:
                s, u = (v, other) if signed else (other, v)
                self.side.append(u == z3.If(s >= 0, s, s + (1 << w)))
            self.leaves[key] = v
            self._x = getattr(self, "_x", {})
            self._x[key] = x
        return self.leaves[key]

    def links(self):
        out = []
        for (name, signed), v in self.leaves.items():
            if name in self.raw:
                x = self.raw[name]
                out.append(v == z3.BV2Int(x, is_signed=signed and x.size() != T.IW))
        return out

    def fn(self, decl, args):
        sorts = [a.sort() for a in args]
        rng = decl.range()
        if z3.is_bv_sort(rng) and rng.size() == T.IW:
            rng = z3.IntSort()
        key = (decl.name(), tuple(str(s) for s in sorts), str(rng))
        if key not in self.fns:
            self.fns[key] = z3.Function(decl.name() + "#I", *sorts, rng)
        return self.fns[key](*args)

    # ------------------------------------------------------------------
    def lift(self, e):
        k = e.get_id()
        hit = self.cache.get(k)
        if hit is not None and hit[0].eq(e):     # keep e alive: z3 reuses ids of freed ASTs
            return hit[1]
        r = self._lift(e)
        self.cache[k] = (e, r)
        return r

    def raw_bv(self, e):
        """keep a machine-width bit-vector term; remember its leaves for linking"""
        if z3.is_bool(e):
            se = z3.simplify(e)
            if z3.is_true(se) or z3.is_false(se):
                return se
        for c in T.free_consts(e):
            if z3.is_bv(c):
                self.raw[c.decl().name()] = c
        return e

    def _lift(self, e):
        if z3.is_bv(e) and e.size() != T.IW:
            return self.raw_bv(e)
        if z3.is_bv(e):
            return self.lift_int(e)
        if z3.is_quantifier(e):
            raise NotLiftable("quantifier")
        if not z3.is_app(e):
            raise NotLiftable(str(e))
        d, ch = e.decl(), e.children()
        kd = d.kind()
        if z3.is_const(e) and kd == z3.Z3_OP_UNINTERPRETED:
            return e
        if kd in (z3.Z3_OP_TRUE, z3.Z3_OP_FALSE) or z3.is_rational_value(e) or z3.is_int_value(e):
            return e
        if kd in (z3.Z3_OP_EQ, z3.Z3_OP_DISTINCT) and z3.is_bv(ch[0]) and ch[0].size() == T.IW:
            a = [self.lift(c) for c in ch]
            return a[0] == a[1] if kd == z3.Z3_OP_EQ else z3.Distinct(*a)
        cmp = {z3.Z3_OP_SLEQ: lambda a, b: a <= b, z3.Z3_OP_SLT: lambda a, b: a < b,
               z3.Z3_OP_SGEQ: lambda a, b: a >= b, z3.Z3_OP_SGT: lambda a, b: a > b,
               z3.Z3_OP_ULT: _ult, z3.Z3_OP_ULEQ: lambda a, b: z3.Not(_ult(b, a)),
               z3.Z3_OP_UGT: lambda a, b: _ult(b, a), z3.Z3_OP_UGEQ: lambda a, b: z3.Not(_ult(a, b))}
        if kd in cmp:
            if ch[0].size() != T.IW:
                return self.raw_bv(e)
            return cmp[kd](self.lift(ch[0]), self.lift(ch[1]))
        if kd == z3.Z3_OP_BV2INT:
            if ch[0].size() == T.IW:
                return self.lift(ch[0])
            return self.raw_bv(e)
        if d.name() == "MemF32L":
            return self.fn(d, [self.lift(ch[1])])  # keyed by the (= machine) ideal address
        if d.name() == "MemF32":
            raise NotLiftable("raw MemF32")
        args = [self.lift(c) for c in ch]
        if kd == z3.Z3_OP_UNINTERPRETED:
            return self.fn(d, args)
        return _rebuild(e, d, kd, args)

    def _raw_cmp(self, e):
        raise NotLiftable("mixed-width comparison")

    def lift_int(self, e):
        if z3.is_bv_value(e):
            return z3.IntVal(e.as_signed_long())
        d, ch = e.decl(), e.children()
        kd = d.kind()
        if z3.is_const(e) and kd == z3.Z3_OP_UNINTERPRETED:
            return self.leaf(e, True)
        if kd in (z3.Z3_OP_SIGN_EXT, z3.Z3_OP_ZERO_EXT):
            x = ch[0]
            signed = kd == z3.Z3_OP_SIGN_EXT
            xs = x if z3.is_const(x) else z3.simplify(x)
            if z3.is_bv_value(xs):
                return z3.IntVal(xs.as_signed_long() if signed else xs.as_long())
            if z3.is_const(x):
                return self.leaf(x, signed)
            return z3.BV2Int(self.raw_bv(x), is_signed=signed)
        if kd == z3.Z3_OP_CONCAT:
            last = ch[-1]
            w = last.size()
            def is_sign_bit(c):
                return (z3.is_app_of(c, z3.Z3_OP_EXTRACT) and c.params() == [w - 1, w - 1]
                        and c.children()[0].eq(last))
            if all(is_sign_bit(c) for c in ch[:-1]):          # simplify()'s form of SignExt
                return self.lift_int(z3.SignExt(e.size() - w, last))
        if kd == z3.Z3_OP_CONCAT and len(ch) == 2 and z3.is_bv_value(ch[0]) and ch[0].as_long() == 0:
            return self.lift_int(z3.ZeroExt(T.IW - ch[1].size(), ch[1])) if z3.is_const(ch[1]) \
                else z3.BV2Int(self.raw_bv(ch[1]), is_signed=False)
        a = [self.lift(c) for c in ch]
        if kd == z3.Z3_OP_BADD:
            return z3.Sum(*a)
        if kd == z3.Z3_OP_BSUB:
            return a[0] - a[1]
        if kd == z3.Z3_OP_BMUL:
            r = a[0]
            for x in a[1:]:
                r = r * x
            return r
        if kd == z3.Z3_OP_BNEG:
            return -a[0]
        if kd in (z3.Z3_OP_BSDIV, z3.Z3_OP_BSDIV_I):
            return _tdiv(a[0], a[1])
        if kd in (z3.Z3_OP_BSREM, z3.Z3_OP_BSREM_I):
            return a[0] - a[1] * _tdiv(a[0], a[1])
        if kd in (z3.Z3_OP_BUREM, z3.Z3_OP_BUREM_I, z3.Z3_OP_BUDIV, z3.Z3_OP_BUDIV_I):
            u = lambda x: z3.If(x >= 0, x, x + (1 << T.IW))
            return u(a[0]) % u(a[1]) if kd in (z3.Z3_OP_BUREM, z3.Z3_OP_BUREM_I) else u(a[0]) / u(a[1])
        if kd in (z3.Z3_OP_BASHR, z3.Z3_OP_BSHL):
            sh = z3.simplify(ch[1])
            if z3.is_bv_value(sh):
                if kd == z3.Z3_OP_BASHR:
                    return a[0] / (1 << sh.as_long())   # Int '/' is floor for positive divisor
                return a[0] * (1 << sh.as_long())
        if kd == z3.Z3_OP_ITE:
            return z3.If(a[0], a[1], a[2])
        if kd == z3.Z3_OP_UNINTERPRETED:
            return self.fn(d, a)
        raise NotLiftable(f"ideal op {d.name()}")


def _ult(a, b):
    return z3.If(a >= 0, z3.If(b >= 0, a < b, True), z3.If(b >= 0, False, a < b))


def _tdiv(a, b):
    """C-style truncating division."""
    q = z3.If(a >= 0, a / b, -((-a) / b))
    return z3.If(b > 0, q, z3.If(a >= 0, -(a / -b), (-a) / -b))


def _rebuild(e, d, kd, a):
    if kd == z3.Z3_OP_AND:
        return z3.And(*a)
    if kd == z3.Z3_OP_OR:
        return z3.Or(*a)
    if kd == z3.Z3_OP_NOT:
        return z3.Not(a[0])
    if kd == z3.Z3_OP_IMPLIES:
        return z3.Implies(a[0], a[1])
    if kd == z3.Z3_OP_XOR:
        return z3.Xor(a[0], a[1])
    if kd == z3.Z3_OP_ITE:
        return z3.If(a[0], a[1], a[2])
    if kd == z3.Z3_OP_EQ:
        return a[0] == a[1]
    if kd == z3.Z3_OP_DISTINCT:
        return z3.Distinct(*a)
    if kd == z3.Z3_OP_ADD:
        return z3.Sum(*a)
    if kd == z3.Z3_OP_SUB:
        r = a[0]
        for x in a[1:]:
            r = r - x
        return r
    if kd == z3.Z3_OP_MUL:
        r = a[0]
        for x in a[1:]:
            r = r * x
        return r
    if kd == z3.Z3_OP_DIV:
        return a[0] / a[1]
    if kd == z3.Z3_OP_UMINUS:
        return -a[0]
    if kd == z3.Z3_OP_LE:
        return a[0] <= a[1]
    if kd == z3.Z3_OP_LT:
        return a[0] < a[1]
    if kd == z3.Z3_OP_GE:
        return a[0] >= a[1]
    if kd == z3.Z3_OP_GT:
        return a[0] > a[1]
    if kd == z3.Z3_OP_TO_REAL:
        return z3.ToReal(a[0])
    if kd == z3.Z3_OP_IDIV:
        return a[0] / a[1]
    if kd == z3.Z3_OP_MOD:
        return a[0] % a[1]
    # machine-only bit-vector predicates / ops at Bool level: keep raw
    if all(z3.is_bv(x) and x.size() != T.IW for x in e.children()):
        return e
    raise NotLiftable(f"op {d.name()}")
