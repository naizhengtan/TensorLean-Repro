"""Symbolic execution of one PTX kernel for ONE symbolic thread.

The thread's coordinates (tid, ctaid) and every shape parameter are symbolic, so the
resulting event trace describes *all* threads of *all* launches allowed by the spec.
Concurrency is handled afterwards (checks.py): pairs of events are instantiated for
two distinct symbolic threads and ordered by barrier intervals (happens-before).

Loops are handled in two ways:
  * concrete control (e.g. ``for (k = 128; k; k >>= 1)``): unrolled;
  * symbolic control (trip count depends on shapes/threads): *summarised*.  The body
    is executed once for a symbolic iteration ``k``; every loop-carried register is
    matched against the semiring recurrence f(k+1) = f(k) (+) b(k):
        ints   (+, *)  with b loop-invariant  -> f(k) = f0 + k*b         (affine)
        floats (+, *)                         -> f(k) = f0 + Sum_{j<k} b(j)
        floats (max,+)                        -> f(k) = max(f0, Max_{j<k} b(j))
    Anything else is havocked (sound over-approximation, may cause false alarms).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import z3

from . import terms as T
from .ptx import Instr, Kernel, UnsupportedPTX, type_bytes

LIMIT_ITERS = 1 << 40          # bound on any summarised loop's iteration count (ideal)
UNROLL_LIMIT = 16             # longer constant-trip loops are summarised instead


@dataclass
class Event:
    kind: str                  # ld | st | bar | cmp | div
    instr: Instr
    pc: z3.BoolRef
    interval: z3.BitVecRef
    space: str | None = None
    addr: T.IV | None = None
    size: int = 0
    dtype: str = ""
    values: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    ipc: z3.BoolRef = None     # path condition under ideal semantics

    def map(self, f):
        e = copy.copy(self)
        e.pc = f(self.pc)
        e.ipc = f(self.ipc)
        e.interval = f(self.interval)
        if self.addr is not None:
            e.addr = T.IV(f(self.addr.m), f(self.addr.i), self.addr.space)
        e.values = [map_value(v, f) for v in self.values]
        e.extra = {k: (map_value(v, f) if isinstance(v, (T.IV, T.FV, T.PV)) else
                       (f(v) if isinstance(v, z3.ExprRef) else v)) for k, v in self.extra.items()}
        return e


def map_value(v, f):
    if isinstance(v, T.IV):
        return T.IV(f(v.m), f(v.i), v.space)
    if isinstance(v, T.FV):
        return T.FV(f(v.r), v.mag, v.err)
    if isinstance(v, T.PV):
        return T.PV(f(v.m), f(v.i))
    return v


@dataclass
class State:
    idx: int
    regs: dict
    pc: list
    interval: z3.BitVecRef
    ipc: list = field(default_factory=list)   # branch conditions under ideal semantics

    def fork(self):
        return State(self.idx, dict(self.regs), list(self.pc), self.interval, list(self.ipc))


class Executor:
    def __init__(self, kernel: Kernel, params: dict, launch: dict, assumptions: list):
        """params: PTX param name -> IV/FV value; launch: {'ntid':(x,y,z), 'nctaid':(x,y,z)} BV32."""
        self.k = kernel
        self.params = params
        self.events: list[Event] = []
        self.tvars = {n: z3.BitVec(n, 32) for n in
                      ("tid.x", "tid.y", "tid.z", "ctaid.x", "ctaid.y", "ctaid.z")}
        self.launch = launch
        self.thread_syms = list(self.tvars.values())
        self.loop_vars = []            # all k/K symbols created
        self.barrier_loop_vars = set()  # ids of k/K belonging to loops that contain barriers
        self.loop_stack = []
        self.exit_defs = []            # (K, entry ipc, defining constraint) for single-exit loops
        self.solver = z3.Solver()
        self.solver.set("timeout", 5000)
        self.solver.add(*assumptions)
        self.notes = []
        self.loops = {}
        for ins in kernel.instrs:
            if ins.base == "bra":
                t = kernel.labels[ins.operands[0].text]
                if t <= ins.idx:
                    self.loops[t] = max(self.loops.get(t, -1), ins.idx)
        self.shared_base = {}
        base = 0x1000
        for sym, size in sorted(kernel.shared.items()):
            self.shared_base[sym] = (base, size)
            base += (size + 0xFFF) & ~0xFFF

    # ------------------------------------------------------------------ helpers
    def havoc(self, sort, tag):
        args = list(self.loop_stack) + [self.tvars[n] for n in sorted(self.tvars)]
        f = z3.Function(T.fresh_name("havoc_" + tag), *[a.sort() for a in args], sort)
        return f(*args)

    def feasible(self, pc):
        self.solver.push()
        self.solver.add(*pc)
        r = self.solver.check()
        self.solver.pop()
        return r != z3.unsat

    def emit(self, st, kind, ins, **kw):
        self.events.append(Event(kind, ins, z3.And(*st.pc) if st.pc else z3.BoolVal(True),
                                 st.interval, ipc=z3.And(*st.ipc) if st.ipc else z3.BoolVal(True), **kw))

    def rng(self, st, ins, v, w, kind, what):
        """overflow obligation: ideal value of `v` lies in the w-bit range assumed here
        (kind 's' signed, 'u' unsigned, 'any' either).  Because machine bits == ideal mod 2^w
        for ring ops, these obligations together imply machine == ideal wherever it matters."""
        lo = -(1 << (w - 1)) if kind in ("s", "any") else 0
        hi = (1 << (w - 1)) if kind == "s" else (1 << w)
        i = v.i if isinstance(v, T.IV) else v
        if T.is_const_expr(i):
            x = z3.simplify(i).as_signed_long()
            if lo <= x < hi:
                return
        self.emit(st, "range", ins, extra={"i": i, "lo": lo, "hi": hi, "what": what,
                                           "m": v.m if isinstance(v, T.IV) else None})

    def reg_kind(self, name):
        if name.startswith("%p"):
            return "pred"
        if name.startswith("%fd"):
            return "f64"
        if name.startswith("%f"):
            return "f32"
        if name.startswith("%rd"):
            return "i64"
        if name.startswith("%rs"):
            return "i16"
        if name.startswith("%r"):
            return "i32"
        raise UnsupportedPTX(f"register class {name}")

    def fresh_reg(self, name, tag):
        kind = self.reg_kind(name)
        n = T.fresh_name(f"{tag}{name}")
        if kind == "pred":
            return T.PV(z3.Bool(n + ".m"), z3.Bool(n + ".i"))
        if kind in ("f32", "f64"):
            return T.FV(z3.Real(n))
        w = {"i64": 64, "i32": 32, "i16": 16}[kind]
        return T.IV(z3.BitVec(n + ".m", w), z3.BitVec(n + ".i", T.IW))

    # operand evaluation -------------------------------------------------------
    def get(self, st, op, ty=None):
        if op.kind == "reg":
            if op.text not in st.regs:
                raise UnsupportedPTX(f"read of undefined register {op.text}")
            v = st.regs[op.text]
            if isinstance(v, T.IV) and ty and ty[0] in "sub" and int(ty[1:]) != v.w:
                w = int(ty[1:])
                m = z3.Extract(w - 1, 0, v.m) if w < v.w else T.ext(v.m, ty[0] == "s", w)
                v = T.IV(m, v.i, v.space)
            return v
        if op.kind == "imm":
            w = int(ty[1:]) if ty and ty[0] in "sub" else 32
            return T.IV(T.bvval(op.value, w), T.ival(op.value))
        if op.kind == "fimm":
            r, _ = T.real_const(op.value, double=op.text[1] in "dD")
            return T.FV(r)
        if op.kind == "special":
            reg, dim = op.text[1:].split(".")
            if reg in ("tid", "ctaid"):
                m = self.tvars[f"{reg}.{dim}"]
            else:
                m = self.launch[reg]["xyz".index(dim)]
            return T.IV(m, T.ext(m, False))
        if op.kind == "sym":
            if op.text in self.shared_base:
                base = self.shared_base[op.text][0]
                w = int(ty[1:]) if ty and ty[0] in "sub" else 32
                return T.IV(T.bvval(base, w), T.ival(base), "shared")
            raise UnsupportedPTX(f"symbol {op.text}")
        raise UnsupportedPTX(f"operand {op.text}")

    def addr_of(self, st, mem, space):
        base = mem.base
        if base.kind == "sym" and base.text in self.shared_base:
            b = self.shared_base[base.text][0]
            v = T.IV(T.bvval(b, 32), T.ival(b), "shared")
        elif base.kind == "sym":
            p = self.params[base.text]
            return p
        elif base.kind == "imm":
            v = T.IV(T.bvval(base.value, 64), T.ival(base.value))
        else:
            v = self.get(st, base)
        if mem.offset:
            off = mem.offset
            v = T.IV(v.m + T.bvval(off, v.w), v.i + T.ival(off), v.space)
        return v

    # ------------------------------------------------------------------ driver
    def run_kernel(self):
        st = State(0, {}, [], T.ival(0))
        finals = self.run(st, 0, len(self.k.instrs) - 1, None)
        return finals

    def run(self, st, lo, hi, header):
        results = []
        work = [(st, True)]
        n_instrs = len(self.k.instrs)
        while work:
            s, first = work.pop()
            while True:
                if s.idx >= n_instrs:
                    results.append(("ret", s))
                    break
                if s.idx < lo or s.idx > hi:
                    results.append(("exit", s))
                    break
                if header is not None and not first and s.idx == header:
                    results.append(("back", s))
                    break
                if s.idx in self.loops and not (first and s.idx == header):
                    outs = self.handle_loop(s)
                    work.extend((o, False) for o in outs)
                    break
                first = False
                succ = self.step(s, self.k.instrs[s.idx])
                if not succ:
                    break
                s = succ[0]
                work.extend((o, False) for o in succ[1:])
        return results

    # ------------------------------------------------------------------ loops
    def handle_loop(self, s):
        h = s.idx
        latch = self.loops[h]
        entry_mark = len(self.events)
        cur_states, iters = [s], 0
        while True:
            outs = []
            for cs in cur_states:
                outs += self.run(cs.fork(), h, latch, h)
            backs = [o for kd, o in outs if kd == "back"]
            others = [o for kd, o in outs if kd != "back"]
            if (backs and others) or iters > UNROLL_LIMIT or len(backs) > 64:
                # symbolic loop control: summarise from the ORIGINAL entry (iteration 0), so the
                # closed forms are folds over the whole iteration space (no peeled iterations)
                del self.events[entry_mark:]
                return self.summarize(s, h, latch)
            if not backs:
                return others
            iters += 1
            cur_states = backs

    def written_regs(self, lo, hi):
        out = set()
        for ins in self.k.instrs[lo:hi + 1]:
            if ins.base in ("st", "bar", "bra", "ret", "exit", "barrier", "membar", "fence") or not ins.operands:
                continue
            d = ins.operands[0]
            if d.kind == "vec":
                out.update(e.text for e in d.elems if e.kind == "reg")
            elif d.kind == "reg":
                out.update(d.text.split("|"))
        return sorted(out)

    def summarize(self, s, h, latch):
        written = self.written_regs(h, latch)
        k = z3.BitVec(T.fresh_name("k"), T.IW)
        self.loop_vars.append(k)
        Ib = z3.BitVec(T.fresh_name("I"), T.IW)
        cur = {r: self.fresh_reg(r, "cur") for r in written}
        body = State(h, dict(s.regs), [], Ib, [])
        body.regs.update(cur)
        mark = len(self.events)
        self.loop_stack.append(k)
        outs = self.run(body, h, latch, h)
        self.loop_stack.pop()
        backs = [o for kd, o in outs if kd == "back"]
        exits = [(kd, o) for kd, o in outs if kd != "back"]

        # barriers per iteration must be path-independent
        Bset = {z3.simplify(o.interval - Ib).as_long() if T.is_const_expr(o.interval - Ib) else None
                for o in backs}
        if None in Bset or len(Bset) > 1:
            raise UnsupportedPTX("loop with path-dependent number of barriers")
        B = Bset.pop() if Bset else 0
        body_events = self.events[mark:]
        has_bar = B != 0 or any(e.kind == "bar" for e in body_events)

        cont = z3.Or(*[z3.And(*o.pc) if o.pc else z3.BoolVal(True) for o in backs]) if backs else z3.BoolVal(False)
        cont_i = z3.Or(*[z3.And(*o.ipc) if o.ipc else z3.BoolVal(True) for o in backs]) if backs else z3.BoolVal(False)

        def merged(r):
            vals = [(z3.And(*o.pc) if o.pc else z3.BoolVal(True), o.regs[r]) for o in backs]
            v = vals[-1][1]
            for c, x in reversed(vals[:-1]):
                v = ite_value(c, x, v)
            return v

        nxt = {r: merged(r) for r in written} if backs else {}
        init = {r: s.regs.get(r) for r in written}
        closed = {}
        pairs = []          # (cur const, closed expr in k)

        def add_pairs(r, cv):
            c = cur[r]
            if isinstance(c, T.IV):
                pairs.extend([(c.m, cv.m), (c.i, cv.i)])
            elif isinstance(c, T.FV):
                pairs.append((c.r, cv.r))
            else:
                pairs.extend([(c.m, cv.m), (c.i, cv.i)])
            closed[r] = cv

        def init_or_havoc(r):
            v = init[r]
            return v if v is not None else self.fresh_reg(r, "undef")

        # pass 1: invariants
        for r in written:
            if r in nxt and same_value(nxt[r], cur[r]):
                add_pairs(r, init_or_havoc(r))

        def sub(e):
            return z3.substitute(e, *pairs) if pairs else e

        cur_ids = lambda: {x.get_id() for r in written if r not in closed for x in comps(cur[r])}
        # pass 2: affine integers
        for r in written:
            if r in closed or r not in nxt or not isinstance(cur[r], T.IV):
                continue
            c, n = cur[r], nxt[r]
            dm = z3.simplify(sub(n.m) - c.m)
            di = z3.simplify(sub(n.i) - c.i)
            bad = cur_ids() | {k.get_id()}
            if not mentions(dm, bad) and not mentions(di, bad):
                i0 = init_or_havoc(r)
                km = z3.Extract(c.w - 1, 0, k)
                cv = T.IV(i0.m + km * dm, i0.i + k * di, i0.space)
                add_pairs(r, cv)
        # pass 3: semiring float accumulators
        for r in written:
            if r in closed or r not in nxt or not isinstance(cur[r], T.FV):
                continue
            c, n = cur[r], nxt[r]
            nr = z3.simplify(sub(n.r)) if False else sub(n.r)
            bad = cur_ids()
            res = match_semiring(nr, c.r)
            if res is None:
                continue
            op, b = res
            if mentions(b, bad):
                continue
            j = z3.BitVec(T.fresh_name("j"), T.IW)
            agg = T.make_agg(op, k, j, z3.substitute(b, (k, j)))
            i0 = init_or_havoc(r).r
            if op == "+":
                val = agg if is_zero(i0) else i0 + agg
            else:
                val = agg if i0.eq(T.NEG_INF) else T.rmax(i0, agg)
            add_pairs(r, T.FV(val))
            self._accum = getattr(self, "_accum", {})
            self._accum[(id(s), r)] = (op, j, b, i0)
        # pass 4: havoc the rest (as functions of the iteration)
        self.loop_stack.append(k)
        for r in written:
            if r not in closed:
                c = cur[r]
                if isinstance(c, T.IV):
                    hv = T.IV(self.havoc(c.m.sort(), r + ".m"), self.havoc(c.i.sort(), r + ".i"))
                elif isinstance(c, T.FV):
                    hv = T.FV(self.havoc(T.REAL, r))
                else:
                    hv = T.PV(self.havoc(z3.BoolSort(), r + ".m"), self.havoc(z3.BoolSort(), r + ".i"))
                add_pairs(r, hv)
                live = {x.get_id() for x in comps(c)}
                used = any(mentions(z, live) for ev in body_events for z in
                           [ev.pc] + ([ev.addr.m] if ev.addr is not None else []) +
                           [y for vv in ev.values for y in comps(vv)]) or \
                    any(mentions(z, live) for rr, vv in nxt.items() if rr != r for z in comps(vv))
                if used and not isinstance(c, T.PV):
                    self.notes.append(f"loop@{h}: register {r} havocked (no semiring closed form)")
        self.loop_stack.pop()

        def at(e, kk):
            return z3.substitute(z3.substitute(e, *pairs), (k, kk), (Ib, s.interval + kk * B))

        entry_pc = list(s.pc)
        km1 = k - 1
        # iteration kk runs if the guard held at kk-1 in BOTH semantics; since ideal counters are
        # affine and guards monotone this implies it held at every earlier iteration.  The first
        # iteration where machine and ideal guards diverge is reachable and flagged by `overflow`.
        valid = lambda kk: z3.And(z3.ULT(kk, T.ival(LIMIT_ITERS)),
                                  z3.Or(kk == 0, z3.And(at(cont, kk - 1), at(cont_i, kk - 1))))
        valid_i = lambda kk: z3.And(z3.ULT(kk, T.ival(LIMIT_ITERS)), z3.Or(kk == 0, at(cont_i, kk - 1)))
        entry_ipc = list(s.ipc)
        # rewrite body events into the enclosing context
        new_events = []
        for e in body_events:
            e2 = e.map(lambda x: at(x, k))
            e2.pc = z3.And(*(entry_pc + [valid(k), e2.pc]))
            e2.ipc = z3.And(*(entry_ipc + [valid_i(k), e2.ipc]))
            new_events.append(e2)
        self.events[mark:] = new_events
        if has_bar:
            self.barrier_loop_vars.add(k.get_id())

        # exit states
        outs2 = []
        for kd, o in exits:
            K = z3.BitVec(T.fresh_name("K"), T.IW)
            self.loop_vars.append(K)
            if has_bar:
                self.barrier_loop_vars.add(K.get_id())
            regs = {}
            for r, v in o.regs.items():
                if r in closed and isinstance(v, T.FV) and backs and \
                        any(v.r.eq(b.regs[r].r) for b in backs) and not same_value(v, cur[r]):
                    # exit path carries the same update as the back edge -> closed form at K+1
                    regs[r] = map_value(closed[r], lambda x: z3.substitute(x, (k, K + 1)))
                else:
                    regs[r] = map_value(v, lambda x: at(x, K))
            pc = entry_pc + [valid(K)] + [at(z3.And(*o.pc) if o.pc else z3.BoolVal(True), K)]
            ipc = entry_ipc + [valid_i(K), at(z3.And(*o.ipc) if o.ipc else z3.BoolVal(True), K)]
            if len(exits) == 1:
                self.exit_defs.append((K, z3.And(*entry_ipc) if entry_ipc else z3.BoolVal(True),
                                       z3.And(*ipc[len(entry_ipc):])))
            ns = State(o.idx if kd == "exit" else len(self.k.instrs), regs, pc, at(o.interval, K), ipc)
            if self.feasible(ns.pc):
                outs2.append(ns)
        return outs2

    # ------------------------------------------------------------------ instructions
    def step(self, st, ins: Instr):
        nxt = st.fork()
        nxt.idx = st.idx + 1
        if ins.pred is not None and ins.base != "bra":
            p = st.regs[ins.pred].m
            if ins.pred_neg:
                p = z3.Not(p)
            p = z3.simplify(p)
            if z3.is_false(p):
                return [nxt]
            if not z3.is_true(p):
                # execute under the predicate, merging register results
                t = st.fork()
                pi = st.regs[ins.pred].i
                t.pc, t.ipc = t.pc + [p], t.ipc + [z3.Not(pi) if ins.pred_neg else pi]
                res = self.exec(t, ins)
                if res == "ret":
                    raise UnsupportedPTX("predicated ret")
                for r, v in t.regs.items():
                    old = st.regs.get(r)
                    if old is not v:
                        nxt.regs[r] = v if old is None else ite_value(p, v, old)
                return [nxt]
        if ins.base == "bra":
            tgt = self.k.labels[ins.operands[0].text]
            if ins.pred is None:
                nxt.idx = tgt
                return [nxt]
            p, pi = st.regs[ins.pred].m, st.regs[ins.pred].i
            if ins.pred_neg:
                p, pi = z3.Not(p), z3.Not(pi)
            p = z3.simplify(p)
            if z3.is_true(p):
                nxt.idx = tgt
                return [nxt]
            if z3.is_false(p):
                return [nxt]
            a, b = st.fork(), nxt
            a.idx, a.pc, a.ipc = tgt, st.pc + [p], st.ipc + [pi]
            b.pc, b.ipc = st.pc + [z3.Not(p)], st.ipc + [z3.Not(pi)]
            return [x for x in (a, b) if self.feasible(x.pc)]
        res = self.exec(nxt, ins)
        if res == "ret":
            nxt.idx = len(self.k.instrs)
        return [nxt]

    def exec(self, st, ins: Instr):
        b, P = ins.base, ins.parts
        ops = ins.operands
        ty = P[-1]
        if b in ("ret", "exit"):
            return "ret"
        if b == "tl" and P[1] == "assert":
            v = self.get(st, ops[0], "s32")
            c = v.i != 0
            self.emit(st, "assert", ins, extra={"c": c})
            st.pc.append(v.m != 0)          # cut: assumed on the rest of the path
            st.ipc.append(c)
            return
        if b in ("bar", "barrier"):
            if not (len(ops) == 1 and ops[0].kind == "imm" and ops[0].value == 0) or "sync" not in P:
                raise UnsupportedPTX(ins.text)
            self.emit(st, "bar", ins)
            st.interval = st.interval + 1
            return
        if b == "ld" or b == "st":
            return self.exec_mem(st, ins)
        if b == "cvta":
            v = self.get(st, ops[1], "u64")
            st.regs[ops[0].text] = T.IV(v.m, v.i, P[2] if P[1] == "to" else "generic")
            return
        if b == "setp":
            cmp = P[1]
            dst = ops[0].text.split("|")[0]
            if ty.startswith("f"):
                a, c = self.get(st, ops[1]), self.get(st, ops[2])
                r = fcmp(cmp, a.r, c.r)
                st.regs[dst] = T.PV(r, r)
                return
            signed = ty[0] == "s"
            a, c = self.get(st, ops[1], ty), self.get(st, ops[2], ty)
            pm = icmp(cmp, a.m, c.m, signed)
            pi = icmp(cmp, a.i, c.i, True)
            st.regs[dst] = T.PV(pm, pi)
            kind = "any" if cmp in ("eq", "ne") or ty[0] == "b" else ty[0]
            for o in (a, c):
                self.rng(st, ins, o, a.w, kind, f"operand of {ins.op}")
            return
        if b == "selp":
            p = st.regs[ops[3].text].m
            x, y = self.get(st, ops[1], ty), self.get(st, ops[2], ty)
            st.regs[ops[0].text] = ite_value(p, x, y)
            return
        if b == "mov":
            src = ops[1]
            if ty.startswith("f"):
                st.regs[ops[0].text] = self.get(st, src)
            elif ty == "pred":
                st.regs[ops[0].text] = st.regs[src.text]
            else:
                v = self.get(st, src, ty if ty[0] in "su" else ("u" + ty[1:]))
                if isinstance(v, T.FV):
                    raise UnsupportedPTX("bit-cast float->int: " + ins.text)
                st.regs[ops[0].text] = v
            return
        if b == "cvt":
            return self.exec_cvt(st, ins)
        if ty == "pred" and b in ("and", "or", "xor", "not"):
            xs = [st.regs[o.text] for o in ops[1:]]
            f = {"and": z3.And, "or": z3.Or, "xor": z3.Xor, "not": z3.Not}[b]
            st.regs[ops[0].text] = T.PV(f(*[x.m for x in xs]), f(*[x.i for x in xs]))
            return
        if ty.startswith("f"):
            return self.exec_float(st, ins)
        return self.exec_int(st, ins)

    def exec_cvt(self, st, ins):
        P, ops = ins.parts, ins.operands
        dt, sty = P[-2], P[-1]
        if dt.startswith("f") and sty.startswith("f"):
            if dt == sty:
                st.regs[ops[0].text] = self.get(st, ops[1])
                return
            raise UnsupportedPTX(ins.text)
        if dt.startswith("f"):
            v = self.get(st, ops[1], sty)
            r = z3.BV2Int(v.m, is_signed=sty[0] == "s")
            st.regs[ops[0].text] = T.FV(z3.ToReal(r))
            return
        if sty.startswith("f"):
            st.regs[ops[0].text] = T.IV(self.havoc(z3.BitVecSort(int(dt[1:])), "f2i"),
                                        self.havoc(z3.BitVecSort(T.IW), "f2i.i"))
            return
        v = self.get(st, ops[1], sty)
        w = int(dt[1:])
        if w > v.w:
            self.rng(st, ins, v, v.w, "s" if sty[0] == "s" else "u", f"source of {ins.op}")
        elif w < v.w:
            self.rng(st, ins, v, w, "any", f"truncation {ins.op}")
        m = z3.Extract(w - 1, 0, v.m) if w <= v.w else T.ext(v.m, sty[0] == "s", w)
        st.regs[ops[0].text] = T.IV(m, v.i, v.space)

    def exec_int(self, st, ins):
        b, P, ops = ins.base, ins.parts, ins.operands
        ty = P[-1]
        signed = ty[0] == "s"
        d = ops[0].text
        g = lambda o, t=ty: self.get(st, o, t)
        if b in ("add", "sub"):
            x, y = g(ops[1]), g(ops[2])
            sp = x.space or y.space
            if b == "add":
                st.regs[d] = T.IV(x.m + y.m, x.i + y.i, sp)
            else:
                st.regs[d] = T.IV(x.m - y.m, x.i - y.i, sp)
            self.rng(st, ins, st.regs[d], x.w, "any", f"result of {ins.op}")
        elif b in ("mul", "mad"):
            mode = P[1]
            x, y = g(ops[1]), g(ops[2])
            if mode == "lo":
                m, i = x.m * y.m, x.i * y.i
            elif mode == "wide":
                for o in (x, y):
                    self.rng(st, ins, o, x.w, "s" if signed else "u", f"operand of {ins.op}")
                w2 = 2 * x.w
                m = T.ext(x.m, signed, w2) * T.ext(y.m, signed, w2)
                i = x.i * y.i
            elif mode == "hi":
                w2 = 2 * x.w
                m = z3.Extract(w2 - 1, x.w, T.ext(x.m, signed, w2) * T.ext(y.m, signed, w2))
                i = T.ext(m, signed)
            else:
                raise UnsupportedPTX(ins.text)
            if b == "mad":
                zt = ("s" if signed else "u") + str(m.size())
                z = g(ops[3], zt)
                m, i = m + z.m, i + z.i
            st.regs[d] = T.IV(m, i, z.space if b == "mad" else None)
            if mode != "hi":
                self.rng(st, ins, st.regs[d], m.size(), "any", f"result of {ins.op}")
        elif b in ("shl", "shr"):
            x = g(ops[1])
            sh = self.get(st, ops[2], "u32")
            shm = T.ext(sh.m, False, x.w) if x.w > 32 else z3.Extract(x.w - 1, 0, sh.m)
            if b == "shl":
                m = x.m << shm
                i = x.i << T.ext(sh.m, False) if T.is_const_expr(sh.m) else T.ext(m, signed)
            else:
                m = (x.m >> shm) if signed else z3.LShR(x.m, shm)
                i = (x.i >> T.ext(sh.m, False)) if T.is_const_expr(sh.m) else T.ext(m, signed)
            st.regs[d] = T.IV(m, i, x.space)
            if b == "shl":
                self.rng(st, ins, st.regs[d], x.w, "any", f"result of {ins.op}")
            else:
                self.rng(st, ins, x, x.w, "s" if signed else "u", f"operand of {ins.op}")
        elif b in ("and", "or", "xor"):
            x, y = g(ops[1]), g(ops[2])
            m = {"and": x.m & y.m, "or": x.m | y.m, "xor": x.m ^ y.m}[b]
            st.regs[d] = T.IV(m, T.ext(m, signed))
        elif b == "not":
            x = g(ops[1])
            st.regs[d] = T.IV(~x.m, T.ext(~x.m, signed))
        elif b == "neg":
            x = g(ops[1])
            st.regs[d] = T.IV(-x.m, -x.i)
            self.rng(st, ins, st.regs[d], x.w, "s", f"result of {ins.op}")
        elif b in ("min", "max"):
            x, y = g(ops[1]), g(ops[2])
            for o in (x, y):
                self.rng(st, ins, o, x.w, "s" if signed else "u", f"operand of {ins.op}")
            lt = (x.m < y.m) if signed else z3.ULT(x.m, y.m)
            if b == "min":
                st.regs[d] = T.IV(z3.If(lt, x.m, y.m), z3.If(x.i < y.i, x.i, y.i))
            else:
                st.regs[d] = T.IV(z3.If(lt, y.m, x.m), z3.If(x.i < y.i, y.i, x.i))
        elif b in ("div", "rem"):
            x, y = g(ops[1]), g(ops[2])
            self.emit(st, "div", ins, extra={"den": y})
            for o in (x, y):
                self.rng(st, ins, o, x.w, "s" if signed else "u", f"operand of {ins.op}")
            if b == "div":
                m = (x.m / y.m) if signed else z3.UDiv(x.m, y.m)
                i = x.i / y.i
            else:
                m = z3.SRem(x.m, y.m) if signed else z3.URem(x.m, y.m)
                i = z3.SRem(x.i, y.i)
            st.regs[d] = T.IV(m, i)
        elif b == "abs":
            x = g(ops[1])
            st.regs[d] = T.IV(z3.If(x.m < 0, -x.m, x.m), z3.If(x.i < 0, -x.i, x.i))
        else:
            raise UnsupportedPTX(ins.text)

    def exec_float(self, st, ins):
        b, P, ops = ins.base, ins.parts, ins.operands
        d = ops[0].text
        g = lambda o: self.get(st, o)
        if b == "add":
            r = g(ops[1]).r + g(ops[2]).r
        elif b == "sub":
            r = g(ops[1]).r - g(ops[2]).r
        elif b == "mul":
            r = g(ops[1]).r * g(ops[2]).r
        elif b in ("fma", "mad"):
            r = g(ops[1]).r * g(ops[2]).r + g(ops[3]).r
        elif b == "div":
            r = g(ops[1]).r / g(ops[2]).r
        elif b == "rcp":
            r = 1 / g(ops[1]).r
        elif b == "max":
            r = T.rmax(g(ops[1]).r, g(ops[2]).r)
        elif b == "min":
            r = T.rmin(g(ops[1]).r, g(ops[2]).r)
        elif b == "neg":
            r = -g(ops[1]).r
        elif b == "abs":
            x = g(ops[1]).r
            r = z3.If(x >= 0, x, -x)
        elif b == "ex2":
            x = g(ops[1]).r
            if z3.is_mul(x) and any(c.eq(T.LOG2E) for c in x.children()):
                # 2^(y * log2 e) == e^y over the reals (how __expf lowers); the rounding of the
                # multiply and of the constant are charged by the round-off analysis
                rest = [c for c in x.children() if not c.eq(T.LOG2E)]
                r = T.Exp(rest[0] if len(rest) == 1 else z3.Product(*rest))
            else:
                r = T.Exp(x * T.LN2)
        elif b == "lg2":
            r = T.Log(g(ops[1]).r) * T.LOG2E
        elif b == "sqrt":
            r = T.Sqrt(g(ops[1]).r)
        else:
            raise UnsupportedPTX(ins.text)
        st.regs[d] = T.FV(r)

    def exec_mem(self, st, ins):
        P, ops = ins.parts, ins.operands
        space = P[1] if P[1] in ("global", "shared", "param", "local", "const") else "generic"
        vec = next((int(p[1:]) for p in P if p in ("v2", "v4")), 1)
        ty = P[-1]
        esz = type_bytes(ty)
        if ins.base == "ld":
            dst, mem = ops[0], ops[1]
        else:
            mem, dst = ops[0], ops[1]
        if space == "param":
            st.regs[dst.text] = self.params[mem.base.text]
            return
        if space not in ("global", "shared"):
            raise UnsupportedPTX(f"{space} memory: {ins.text}")
        a = self.addr_of(st, mem, space)
        self.rng(st, ins, a, a.w, "u", "address")
        a64 = T.IV(T.ext(a.m, False, 64), a.i, a.space)
        regs = dst.elems if dst.kind == "vec" else [dst]
        if ins.base == "ld":
            vals = []
            for n, r in enumerate(regs):
                ea = a64.m + n * esz
                if space == "global":
                    if ty.startswith("f"):
                        if ty != "f32":
                            raise UnsupportedPTX(ins.text)
                        v = T.FV(T.MemF32L(ea, a64.i + n * esz))
                    else:
                        w = int(ty[1:])
                        raw = T.MemI32(ea) if w == 32 else T.MemI64(ea)
                        v = T.IV(raw, T.ext(raw, ty[0] != "u" or w == 32))   # C `int` data
                else:
                    if ty.startswith("f"):
                        v = T.FV(self.havoc(T.REAL, "smem"))
                    else:
                        w = int(ty[1:])
                        hm = self.havoc(z3.BitVecSort(w), "smem")
                        v = T.IV(hm, T.ext(hm, ty[0] == "s"))
                if r.kind == "reg":
                    st.regs[r.text] = v
                vals.append(v)
            self.emit(st, "ld", ins, space=space, addr=a64, size=esz * vec, dtype=ty, values=vals)
        else:
            vals = [self.get(st, r, ty) for r in regs]
            self.emit(st, "st", ins, space=space, addr=a64, size=esz * vec, dtype=ty, values=vals)


# ---------------------------------------------------------------------- utilities
def comps(v):
    if isinstance(v, T.IV):
        return [v.m, v.i]
    if isinstance(v, T.FV):
        return [v.r]
    return [v.m, v.i]


def same_value(a, b):
    return all(x.eq(y) for x, y in zip(comps(a), comps(b)))


def ite_value(c, x, y):
    if isinstance(x, T.IV):
        if x.w != y.w:
            raise UnsupportedPTX("ite width mismatch")
        return T.IV(z3.If(c, x.m, y.m), z3.If(c, x.i, y.i), x.space or y.space)
    if isinstance(x, T.FV):
        return T.FV(z3.If(c, x.r, y.r))
    return T.PV(z3.If(c, x.m, y.m), z3.If(c, x.i, y.i))


def mentions(e, ids):
    seen, stack = set(), [e]
    while stack:
        x = stack.pop()
        if x.get_id() in seen:
            continue
        seen.add(x.get_id())
        if x.get_id() in ids:
            return True
        if z3.is_app(x):
            stack.extend(x.children())
    return False


def is_zero(e):
    e = z3.simplify(e)
    return z3.is_rational_value(e) and e.as_fraction() == 0


def match_semiring(nxt, cur):
    """Return ('+', b) if nxt == cur + b, ('max', b) if nxt == max(cur, b), else None.
    Handles masked updates If(c, update, cur) by pushing the mask into b."""
    if nxt.eq(cur):
        return None
    if z3.is_app_of(nxt, z3.Z3_OP_ITE):
        c, t, e = nxt.children()
        if T.max_args(nxt) is None:
            if e.eq(cur):
                r = match_semiring(t, cur)
                if r:
                    op, b = r
                    return op, z3.If(c, b, 0 if op == "+" else T.NEG_INF)
            if t.eq(cur):
                r = match_semiring(e, cur)
                if r:
                    op, b = r
                    return op, z3.If(c, 0 if op == "+" else T.NEG_INF, b)
            rt, re_ = match_semiring(t, cur), match_semiring(e, cur)
            if rt and re_ and rt[0] == re_[0]:
                return rt[0], z3.If(c, rt[1], re_[1])
    ma = T.max_args(nxt)
    if ma is not None:
        a, b = ma
        if a.eq(cur):
            return "max", b
        if b.eq(cur):
            return "max", a
    if z3.is_add(nxt):
        ch = nxt.children()
        hits = [i for i, x in enumerate(ch) if x.eq(cur)]
        if len(hits) == 1:
            rest = [x for i, x in enumerate(ch) if i != hits[0]]
            return "+", rest[0] if len(rest) == 1 else z3.Sum(*rest)
    return None


def icmp(cmp, a, b, signed):
    if cmp == "eq":
        return a == b
    if cmp == "ne":
        return a != b
    if signed:
        return {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[cmp]
    return {"lt": z3.ULT(a, b), "le": z3.ULE(a, b), "gt": z3.UGT(a, b), "ge": z3.UGE(a, b),
            "lo": z3.ULT(a, b), "ls": z3.ULE(a, b), "hi": z3.UGT(a, b), "hs": z3.UGE(a, b)}[cmp]


def fcmp(cmp, a, b):
    base = cmp.rstrip("u") if cmp not in ("lt", "le", "gt", "ge", "eq", "ne") else cmp
    if cmp == "neu":
        base = "ne"
    return {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b, "eq": a == b, "ne": a != b,
            "equ": a == b}.get(base, None) if base in ("lt", "le", "gt", "ge", "eq", "ne") else _bad(cmp)


def _bad(cmp):
    raise UnsupportedPTX(f"float compare {cmp}")
