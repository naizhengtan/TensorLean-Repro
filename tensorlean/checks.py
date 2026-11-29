"""Verification conditions over the symbolic event trace.

Every check is a satisfiability query: SAT means a concrete bug witness (shape, thread,
iteration) exists for some input that satisfies the spec's precondition; UNSAT means the
property is proved for all such inputs, all threads and all interleavings.

  launch      grid/block limits respected for every accepted shape
  overflow    machine (wrapping) integers equal ideal integers at addresses and branches
  divzero     no integer division by zero
  align       every access is naturally aligned
  oob         loads hit input tensors / shared arrays, stores hit output tensors
  race        no two unordered accesses by different threads conflict (happens-before
              via barrier intervals; different CTAs are never ordered)
  divergence  barriers are reached uniformly by a CTA (deadlock / UB)
  coverage    every output element is written (no uninitialized output)
  functional  every value written equals spec_math in real arithmetic (algebraic error 0)
  tolerance   round-off bound |kernel_Float - kernel_Real| <= spec_tol

Two solving modes.  `bv`: machine semantics, bit-precise.  `int`: once `overflow` is
proved (machine == ideal on every reachable path) the remaining checks are discharged
over the ideal semantics lifted to mathematical integers (see intlift.py), which is what
makes nonlinear shape arithmetic (row*stride < rows*stride) tractable.
"""
from __future__ import annotations

import functools
import itertools
import os
import subprocess
import time
from dataclasses import dataclass, field

import z3

from . import ptx as PTX
from . import roundoff
from . import terms as T
from .intlift import Lifter, NotLiftable
from .spec import Params, Spec, TensorView, to_int
from .symexec import Executor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_MS = 90000
TNAMES = ("tid.x", "tid.y", "tid.z", "ctaid.x", "ctaid.y", "ctaid.z")


@dataclass
class Finding:
    check: str
    status: str            # bug | proved | unknown
    msg: str
    line: str = ""
    witness: dict = field(default_factory=dict)
    query: tuple = None    # (constraints, mode) reproducing the witness, for GPU replay

    def __str__(self):
        w = ", ".join(f"{k}={v}" for k, v in self.witness.items())
        s = f"[{self.status.upper():7}] {self.check:10} {self.msg}"
        if self.line:
            s += f"\n            at: {self.line}"
        if w:
            s += f"\n            witness: {w}"
        return s


def compile_ptx(src, flags, arch="sm_89"):
    path = os.path.join(ROOT, "kernels", src)
    out_dir = os.path.join(ROOT, "build")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.splitext(src)[0] + ".ptx")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(path):
        subprocess.run(["nvcc", f"-arch={arch}", "-ptx", "-DTENSORLEAN", *flags, path, "-o", out], check=True)
    with open(out) as f:
        return f.read()


class Verifier:
    def __init__(self, spec: Spec, verbose=False):
        self.spec = spec
        self.verbose = verbose
        text = compile_ptx(spec.source, spec.nvcc_flags)
        self.kernel = PTX.parse(text)[spec.kernel]
        self.findings: list[Finding] = []
        self.mode = "bv"
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self):
        s = self.spec
        if len(s.params) != len(self.kernel.params):
            raise ValueError("spec params do not match kernel signature")
        ptx_vals, spec_vals, self.param_syms = {}, {}, {}
        for (name, ty), p in zip(s.params, self.kernel.params):
            if ty == "f32":
                v = T.FV(z3.Real(name))
                spec_vals[name] = v.r
            else:
                w = {"ptr": 64, "i32": 32, "u32": 32, "i64": 64}[ty]
                m = z3.BitVec(name, w)
                v = T.IV(m, T.ext(m, ty in ("i32", "i64")), "global" if ty == "ptr" else None)
                spec_vals[name] = v.i
            ptx_vals[p.name] = v
            self.param_syms[name] = v
        P = Params(spec_vals)
        self.P = P
        self.tensors = s.tensors(P)
        self.X = TensorView(P, self.tensors)
        L = s.launch(P)
        self.grid = [to_int(g) for g in L["grid"]]
        self.block = [to_int(b) for b in L["block"]]
        launch = {"ntid": [z3.Extract(31, 0, b) for b in self.block],
                  "nctaid": [z3.Extract(31, 0, g) for g in self.grid]}
        self.requires = [r if isinstance(r, z3.ExprRef) else z3.BoolVal(r) for r in s.requires(P)]
        mem = []
        for t in self.tensors:
            ptr = getattr(P, t.ptr)
            al = t.align or t.esize
            mem += [ptr != 0, z3.URem(ptr, al) == 0, self.extent(t) >= 0,
                    ptr + self.nbytes(t) <= T.ival(2 ** 47)]       # canonical user-space VA
        for i, a in enumerate(self.tensors):
            for b in self.tensors[i + 1:]:
                pa, pb = getattr(P, a.ptr), getattr(P, b.ptr)
                mem.append(z3.Or(pa + self.nbytes(a) <= pb, pb + self.nbytes(b) <= pa))
        self.align_facts = [z3.URem(getattr(P, t.ptr), t.align or t.esize) == 0 for t in self.tensors]
        self.launch_ok = [z3.And(g >= 1, g <= (2 ** 31 - 1 if d == 0 else 65535))
                          for d, g in enumerate(self.grid)]
        bp = self.block[0] * self.block[1] * self.block[2]
        self.launch_ok += [bp >= 1, bp <= 1024]
        self.base = self.requires + mem + self.launch_ok
        self.tc = self.thread_constraints("")
        t0 = time.time()
        self.ex = Executor(self.kernel, ptx_vals, launch, self.base + self.tc)
        self.ex.run_kernel()
        self.events = self.ex.events
        self.exec_time = time.time() - t0

    def nbytes(self, t):
        return t.esize * self.extent(t)

    def extent(self, t):
        if t.extent is not None:
            return to_int(t.extent)
        n = T.ival(1)
        for d in t.shape:
            n = n * to_int(d)
        return n

    def tvar(self, n, suf=""):
        return z3.BitVec(n + suf, 32)

    def thread_constraints(self, suf, same_cta_as=None):
        c = []
        for d, axis in enumerate("xyz"):
            c.append(z3.ULT(T.ext(self.tvar(f"tid.{axis}", suf), False), self.block[d]))
            c.append(z3.ULT(T.ext(self.tvar(f"ctaid.{axis}", suf), False), self.grid[d]))
        return c

    @functools.lru_cache(maxsize=None)
    def _rename_pairs(self, suf, only_tid=False):
        syms = [self.tvar(n) for n in TNAMES[:3]]
        if not only_tid:
            syms += [self.tvar(n) for n in TNAMES[3:]] + self.ex.loop_vars
        else:
            syms += [v for v in self.ex.loop_vars if v.get_id() not in self.ex.barrier_loop_vars]
        return tuple((s, z3.Const(s.decl().name() + suf, s.sort())) for s in syms)

    def renamer(self, suf, only_tid=False):
        pairs = self._rename_pairs(suf, only_tid)
        return lambda e: z3.substitute(e, *pairs)

    # mode-dependent views of an event
    def PC(self, e):
        return e.ipc if self.mode == "int" else e.pc

    def ADDR(self, e, n=0):
        if self.mode == "int":
            return e.addr.i + n
        return T.ext(e.addr.m, False) + n

    # ------------------------------------------------------------------ solving
    def solve_slim(self, *cs, timeout=TIMEOUT_MS):
        """Validity with fewer hypotheses is still validity: try to refute `cs` using only the
        precondition (no memory-layout facts, which are nonlinear and irrelevant to algebra);
        fall back to the full context when that is not enough."""
        for seed in (0, 7):
            r, m = self.solve(*cs, timeout=min(timeout, 15000), base=self.requires + self.launch_ok, seed=seed)
            if r != z3.unknown:
                break
        if r == z3.unsat:
            return r, m
        if r == z3.sat:
            fixed = self.concretize(m)
            if fixed is not None:
                r2, m2 = self.solve(*fixed, *cs, timeout=timeout)
                if r2 == z3.sat:
                    return r2, m2
        r, m = self.solve(*cs, timeout=timeout)
        if r == z3.unknown:
            r, m = self.solve_retry(*cs, seeds=(7, 42))
        return r, m

    def concretize(self, m):
        """shape parameters from model m + a concrete disjoint, aligned tensor layout"""
        ptrs = {t.ptr for t in self.tensors}
        fix = []
        vals = {}
        for name, v in self.param_syms.items():
            if isinstance(v, T.IV) and name not in ptrs:
                x = self._eval_int(m, v.i)
                if x is None:
                    return None
                x = x - (1 << T.IW) if x >= 1 << (T.IW - 1) else x
                vals[name] = x
                fix.append(v.i == T.ival(x))
        base = 1 << 32
        for t in self.tensors:
            nb = z3.simplify(z3.substitute(self.nbytes(t), *[(self.param_syms[n].i, T.ival(x))
                                                             for n, x in vals.items()]))
            if not z3.is_bv_value(nb):
                return None
            fix.append(getattr(self.P, t.ptr) == T.ival(base))
            base += ((nb.as_signed_long() >> 20) + 2) << 20
        return fix

    def solve_retry(self, *cs, seeds=(0, 7, 42), **kw):
        """nonlinear queries are sensitive to solver randomness: diversify on unknown"""
        for i, seed in enumerate(seeds):
            r, m = self.solve(*cs, seed=seed, timeout=TIMEOUT_MS // 2 if i else TIMEOUT_MS, **kw)
            if r != z3.unknown:
                return r, m
        return r, m

    def solve(self, *cs, timeout=TIMEOUT_MS, mode=None, lifted=(), lifter=None, base=None, seed=0):
        mode = mode or self.mode
        base = self.base if base is None else base
        if mode == "int":
            L = lifter or Lifter()
            try:
                cl = [L.lift(c) for c in list(base) + list(cs)]
            except NotLiftable as ex:
                if self.verbose:
                    print(f"    (not liftable: {ex}; falling back to bit-vectors)")
                return self.solve(*cs, timeout=timeout, mode="bv")
            cl += list(lifted) + L.side + L.links()
            s = z3.SolverFor("QF_UFNIRA") if not any(z3.is_quantifier(c) for c in cl) else z3.Solver()
            s.set("timeout", timeout)
            if seed:
                s.set("random_seed", seed)
                s.set("smt.random_seed", seed)
            s.add(*cl)
            r = s.check()
            self._lifter = L
            return r, (s.model() if r == z3.sat else None)
        s = z3.Solver()
        s.set("timeout", timeout)
        s.add(*base, *cs)
        r = s.check()
        self._lifter = None
        return r, (s.model() if r == z3.sat else None)

    def _eval_int(self, m, bv):
        """value of a BV leaf/expr in a model from either mode"""
        L = getattr(self, "_lifter", None)
        if L is not None:
            try:
                v = m.eval(L.lift(bv) if bv.size() == T.IW else L.lift(T.ext(bv, False)),
                           model_completion=True)
                return v.as_long()
            except (NotLiftable, Exception):
                pass
        v = m.eval(bv, model_completion=True)
        return v.as_long() if z3.is_bv_value(v) else None

    def witness(self, model, sufs=("",), extra=None):
        w = {}
        ptrs = {t.ptr for t in self.tensors}
        for name, v in self.param_syms.items():
            if isinstance(v, T.FV):
                continue
            x = self._eval_int(model, v.i)
            if x is None:
                continue
            w[name] = hex(x) if name in ptrs else (x - (1 << T.IW) if x >= 1 << (T.IW - 1) else x)
        for suf in sufs:
            for n in ("ctaid.x", "ctaid.y", "tid.x", "tid.y"):
                x = self._eval_int(model, self.tvar(n, suf))
                if x or n.endswith(".x"):
                    w[n + suf] = x
        for k, e in (extra or {}).items():
            x = self._eval_int(model, e)
            if x is not None:
                w[k] = x - (1 << T.IW) if e.size() == T.IW and x >= 1 << (T.IW - 1) else x
        return w

    def add(self, check, status, msg, ev=None, witness=None, query=None):
        f = Finding(check, status, msg, ev.instr.text if ev else "", witness or {}, query)
        self.findings.append(f)
        if self.verbose:
            print(f, flush=True)
        return f

    # ------------------------------------------------------------------ checks
    def check_all(self):
        self.check_launch()
        self.check_machine()
        ok = all(f.status == "proved" for f in self.findings if f.check == "overflow")
        self.mode = "int" if ok else "bv"
        if self.verbose:
            print(f"    (remaining checks over {'ideal integers' if ok else 'machine bit-vectors'})")
        self.check_bounds()
        self.check_races()
        self.check_divergence()
        self.check_coverage()
        self.check_functional()
        return self.findings

    def check_launch(self):
        s = z3.Solver()
        s.set("timeout", TIMEOUT_MS)
        s.add(*self.requires, z3.Not(z3.And(*self.launch_ok)))
        r = s.check()
        if r == z3.sat:
            m = s.model()
            self._lifter = None
            g = {f"grid.{'xyz'[d]}": m.eval(g, model_completion=True).as_signed_long()
                 for d, g in enumerate(self.grid)}
            self.add("launch", "bug", "kernel cannot be launched for an accepted shape "
                     "(grid/block limits) -> outputs left unwritten", witness={**self.witness(m), **g})
        else:
            self.add("launch", "proved" if r == z3.unsat else "unknown", "launch configuration valid")

    def regions(self, role=None):
        out = []
        for t in self.tensors:
            if role and t.role != role:
                continue
            ptr = getattr(self.P, t.ptr)
            out.append((t.name, ptr, ptr + self.nbytes(t)))
        return out

    def inside(self, e, a):
        if e.space == "global":
            regs = self.regions("output" if e.kind == "st" else "input")
        else:
            regs = [(s, T.ival(b), T.ival(b + n)) for s, (b, n) in self.ex.shared_base.items()]
        return z3.Or(*[z3.And(z3.UGE(a, lo), z3.ULE(a + e.size, hi)) for _, lo, hi in regs]), regs

    def _q(self, seen, chk, e, cs, msg, extra=None):
        key = (chk, e.instr.idx)
        if seen.get(key) == "bug":
            return
        r, m = self.solve(*self.tc, *cs)
        if r == z3.sat:
            seen[key] = "bug"
            self.add(chk, "bug", msg, e, self.witness(m, extra=extra), query=(self.tc + list(cs), self.mode))
        elif r == z3.unknown:
            seen[key] = "unknown"
            self.add(chk, "unknown", msg + " (solver timeout)", e)
        else:
            seen.setdefault(key, "proved")

    def _summary(self, seen, checks):
        for chk in checks:
            st = [v for (c, _), v in seen.items() if c == chk]
            if all(s == "proved" for s in st):
                self.add(chk, "proved", f"{len(st)} obligations discharged" if st else "no obligations")

    def check_machine(self):
        """overflow (Int-lifted range obligations along ideal paths: the first wrap is found
        because every earlier op agreed with the ideal), then bit-level alignment/div-by-zero"""
        seen = {}
        self.mode = "int"
        for e in self.events:
            if e.kind == "assert":
                self._q(seen, "assert", e, [e.ipc, z3.Not(e.extra["c"])],
                        "tensorlean_assert may fail")
            if e.kind == "range":
                x = e.extra
                self._q(seen, "overflow", e, [e.ipc, z3.Not(z3.And(x["i"] >= x["lo"], x["i"] < x["hi"]))],
                        f"integer wraparound: {x['what']} outside [{x['lo']}, {x['hi']})",
                        extra={"ideal value": x["i"]})
        self.mode = "bv"
        ok = all(v == "proved" for (c, _), v in seen.items())
        self.mode = "int" if ok else "bv"
        for e in self.events:
            if e.kind in ("ld", "st") and e.size > 1:
                if self.mode == "int":
                    # bit-level property: ideal bit-vectors along ideal paths (no Int lifting)
                    self.mode = "bv"
                    self._q(seen, "align", e, [e.ipc, z3.URem(e.addr.i, e.size) != 0],
                            f"misaligned {e.size}-byte {e.space} access", extra={"addr": e.addr.i})
                    self.mode = "int"
                else:
                    self._q(seen, "align", e, [e.pc, z3.URem(e.addr.m, e.size) != 0],
                            f"misaligned {e.size}-byte {e.space} access", extra={"addr": e.addr.m})
            elif e.kind == "div":
                self._q(seen, "divzero", e, [self.PC(e), (e.extra["den"].i if self.mode == "int"
                                                          else e.extra["den"].m) == 0],
                        "integer division by zero")
        self.mode = "bv"
        self._summary(seen, ("overflow", "divzero", "align") +
                      (("assert",) if any(e.kind == "assert" for e in self.events) else ()))

    def check_bounds(self):
        seen = {}
        for e in self.events:
            if e.kind not in ("ld", "st"):
                continue
            a = self.ADDR(e)
            ins, regs = self.inside(e, a)
            role = "output" if e.kind == "st" else "input"
            self._q(seen, "oob", e, [self.PC(e), z3.Not(ins)],
                    f"{'store' if e.kind == 'st' else 'load'} ({e.space}, {e.size}B) outside "
                    f"{role + ' tensors' if e.space == 'global' else 'shared arrays'}",
                    extra={"addr": a, **{f"&{n}": lo for n, lo, _ in regs[:3]}})
        self._summary(seen, ("oob",))

    def check_races(self):
        acc = [e for e in self.events if e.kind in ("ld", "st") and e.space in ("global", "shared")]
        A, B = self.renamer("@A"), self.renamer("@B")
        tcA, tcB = self.thread_constraints("@A"), self.thread_constraints("@B")
        ta = [self.tvar(n, "@A") for n in TNAMES]
        tb = [self.tvar(n, "@B") for n in TNAMES]
        U = lambda x: T.ext(x, False)
        diff = z3.Or(*[U(x) != U(y) for x, y in zip(ta, tb)])
        same_cta = z3.And(*[U(x) == U(y) for x, y in zip(ta[3:], tb[3:])])
        n_obl, found = 0, set()
        for i, e1 in enumerate(acc):
            for e2 in acc[i:]:
                if e1.kind == "ld" and e2.kind == "ld" or e1.space != e2.space:
                    continue
                key = tuple(sorted((e1.instr.idx, e2.instr.idx)))
                if key in found:
                    continue
                n_obl += 1
                a1, a2 = A(self.ADDR(e1)), B(self.ADDR(e2))
                overlap = z3.And(z3.ULT(a1, a2 + e2.size), z3.ULT(a2, a1 + e1.size))
                same_iv = A(e1.interval) == B(e2.interval)
                order_free = z3.And(same_cta, same_iv) if e1.space == "shared" else \
                    z3.Or(z3.Not(same_cta), same_iv)
                # races are reported among in-bounds accesses (OOB is its own finding)
                rq = [*tcA, *tcB, A(self.PC(e1)), B(self.PC(e2)), diff, overlap, order_free,
                      A(self.inside(e1, self.ADDR(e1))[0]), B(self.inside(e2, self.ADDR(e2))[0])]
                r, m = self.solve(*rq)
                if r == z3.sat:
                    found.add(key)
                    kind = "write-write" if e1.kind == e2.kind == "st" else "read-write"
                    w = self.witness(m, ("@A", "@B"), extra={"addr": a1})
                    inter = e1.space == "global" and any(w.get(f"ctaid.{a}@A") != w.get(f"ctaid.{a}@B") for a in "xy")
                    self.add("race", "bug", f"{kind} {'inter' if inter else 'intra'}-CTA data race on "
                             f"{e1.space} memory: `{e1.instr.text}` vs `{e2.instr.text}`", e1, w,
                             query=(rq, self.mode))
                elif r == z3.unknown:
                    found.add(key)
                    self.add("race", "unknown", f"race query timed out: {e1.instr.text} / {e2.instr.text}", e1)
        if not found:
            self.add("race", "proved", f"race-free: {n_obl} access pairs ordered or disjoint")

    def check_divergence(self):
        bars = [e for e in self.events if e.kind == "bar"]
        if not bars:
            return
        B = self.renamer("@B", only_tid=True)
        tcB = [z3.ULT(T.ext(self.tvar(f"tid.{a}", "@B"), False), self.block[d]) for d, a in enumerate("xyz")]
        done = set()
        for e in bars:
            # thread B must reach the same barrier instruction in the same interval, on any path
            same = [x for x in bars if x.instr.idx == e.instr.idx]
            reach_b = z3.Or(*[z3.And(B(self.PC(x)), B(x.interval) == e.interval) for x in same])
            r, m = self.solve(*self.tc, *tcB, self.PC(e), z3.Not(reach_b))
            if r != z3.unsat:
                self.add("divergence", "bug" if r == z3.sat else "unknown",
                         "barrier not reached by all threads of the CTA (deadlock / undefined behaviour)",
                         e, self.witness(m, ("", "@B")) if m else {})
                return
        self.add("divergence", "proved", f"{len(bars)} barrier(s) uniform across the CTA")

    # -------------------------------------------------------------- coverage
    def store_sites(self):
        out = []
        for e in self.events:
            if e.kind == "st" and e.space == "global":
                esz = PTX.type_bytes(e.dtype)
                out += [(e, n * esz, v) for n, v in enumerate(e.values)]
        return out

    def target(self, t, idx):
        return getattr(self.P, t.ptr) + t.esize * to_int(t.layout(*idx))

    def idx_vars(self, t):
        idx = [z3.BitVec(T.fresh_name(f"{t.name}_i{d}"), T.IW) for d in range(len(t.shape))]
        dom = [z3.And(i >= 0, i < to_int(n)) for i, n in zip(idx, t.shape)]
        return idx, dom

    def check_coverage(self):
        try:
            self._check_coverage()
        except NotLiftable:
            mode, self.mode = self.mode, "bv"
            self._check_coverage()
            self.mode = mode

    def _check_coverage(self):
        """Every output element is written by some (thread, iteration).

        Asking z3 for  exists idx. forall thread,k. not writes(thread,k,idx)  does not
        terminate (MBQI only learns concrete instances).  Instead we synthesise, per store,
        an inverse layout  idx -> (thread, k)  by mixed-radix decomposition of the store's
        affine address, then prove  forall idx. writes(inverse(idx), idx)  quantifier-free.
        A failing idx is then confirmed concretely (exists thread,k: writes)."""
        for t in self.tensors:
            if t.role != "output":
                continue
            stores = self.store_sites()
            idx, dom = self.idx_vars(t)
            tgt = self.target(t, idx)
            L = Lifter()
            cands, trip_defs = [], []
            for e, off, v in stores:
                hit = z3.And(*self.tc, self.PC(e), self.ADDR(e, off) == tgt)
                invs = self.inverses(e, off, tgt)
                if self.mode == "int":
                    hl = L.lift(hit)
                    for ci, inv in enumerate(invs):
                        pairs = []
                        for var, q in inv:
                            ql = z3.simplify(L.lift(q))
                            for sg in ("s", "u"):
                                pairs.append((z3.Int(f"{var.decl().name()}#{sg}"), ql))
                        # loop trip counts K are Skolem functions of the thread: the real K
                        # satisfies its loop-exit definition (termination of tiled loops)
                        used = {c.get_id() for c in T.free_consts(e.ipc)}
                        for K, entry, dfn in self.ex.exit_defs:
                            if K.get_id() in used:
                                Kc = z3.Int(f"{K.decl().name()}#c{len(cands)}")
                                pairs.append((z3.Int(f"{K.decl().name()}#s"), Kc))
                                trip_defs.append(z3.substitute(z3.Implies(L.lift(entry), L.lift(dfn)), *pairs))
                        cands.append(z3.substitute(hl, *pairs))
                else:
                    for inv in invs:
                        cands.append(z3.substitute(hit, *[(var, q if var.size() == T.IW else
                                                           z3.Extract(var.size() - 1, 0, q)) for var, q in inv]))
            nocover = z3.Not(z3.Or(*cands)) if cands else z3.BoolVal(True)
            status = "unknown"
            if self.mode == "int":
                r, m = self.solve_retry(*dom, lifter=L, lifted=[nocover] + trip_defs)
            else:
                r, m = self.solve(*dom, nocover)
            if r == z3.unsat:
                status = "proved"
            elif r == z3.sat:
                fix = [z3.And(a == T.ival(b)) for a, b in
                       [(v.i, self._eval_int(m, v.i)) for v in self.param_syms.values() if isinstance(v, T.IV)]]
                fix += [i == T.ival(self._eval_int(m, i)) for i in idx]
                wit = self.witness(m, extra={f"{t.name}[{d}]": i for d, i in enumerate(idx)})
                writes = [z3.And(self.PC(e), self.ADDR(e, off) == tgt) for e, off, v in stores]
                r2, _ = self.solve(*fix, *dom, *self.tc, z3.Or(*writes) if writes else z3.BoolVal(False))
                if r2 == z3.unsat:
                    status = "bug"
                    self.add("coverage", "bug", f"some elements of output {t.name} are never written "
                             "(uninitialized output)", witness=wit)
            if status == "proved":
                self.add("coverage", "proved", f"every element of {t.name} is written")
            elif status == "unknown":
                self.add("coverage", "unknown", f"coverage of {t.name}: no inverse layout found")

    def inverses(self, e, off, tgt):
        """Candidate substitutions (thread/loop vars -> f(idx)) making store e hit tgt."""
        tv = [self.tvar(x) for x in TNAMES]
        addr = e.addr.i + off
        used = {c.get_id() for c in T.free_consts(addr)}
        lv = [k for k in self.ex.loop_vars if k.get_id() in used]
        vs = [v for v in tv if v.get_id() in used] + lv
        zero = [(v, z3.BitVecVal(0, v.size())) for v in vs]
        c0 = z3.substitute(addr, *zero) if zero else addr
        coef = {}
        for v in vs:
            sub = [(w, z3.BitVecVal(1 if w.eq(v) else 0, w.size())) for w in vs]
            coef[v.get_id()] = z3.substitute(addr, *sub) - c0

        def key(v):  # symbolic coefficients (strides) first, then concrete by decreasing value
            c = z3.simplify(coef[v.get_id()])
            return (0, 0) if not z3.is_bv_value(c) else (1, -c.as_signed_long())
        first = sorted(vs, key=key)
        orders = [first] + [list(p) for p in itertools.islice(itertools.permutations(vs), 24)
                            if [v.get_id() for v in p] != [v.get_id() for v in first]]
        unused = [(v, z3.BitVecVal(0, 32)) for v in tv if v.get_id() not in used]
        outs = []
        for order in orders[:4]:
            rem, inv = tgt - c0, []
            for v in order:
                c = coef[v.get_id()]
                q = rem / c
                rem = rem - q * c
                inv.append((v, q))
            outs.append(inv + [(v, T.ival(0)) for v, _ in unused])
        return outs

    # -------------------------------------------------------------- functional
    def prove_equal(self, ctx, a, b, depth=0):
        r = self.prove_congruent(ctx, a, b, depth)
        if r:
            return z3.unsat, None, ""
        return self.prove_equal_direct(ctx, a, b, depth)

    def prove_congruent(self, ctx, a, b, depth):
        """structural proof: same head symbol and pairwise-equal arguments"""
        if a.eq(b):
            return True
        if depth > 6 or not (z3.is_app(a) and z3.is_app(b)):
            return False
        ax, ay = T.agg_of(a), T.agg_of(b)
        if ax is not None and ay is not None:
            if ax.op != ay.op:
                return False
            j = z3.BitVec(T.fresh_name("jj"), T.IW)
            nx, bx = ax.instantiate(a.children(), j)
            ny, by = ay.instantiate(b.children(), j)
            r, _ = self.solve_slim(*ctx, nx != ny, timeout=20000)
            if r != z3.unsat:
                return False
            return self.prove_equal(ctx + [j >= 0, j < nx], bx, by, depth + 1)[0] == z3.unsat
        if a.decl().name() != b.decl().name() or a.num_args() != b.num_args() or a.num_args() == 0:
            return False
        if ax is not None or ay is not None:
            return False
        for ca, cb in zip(a.children(), b.children()):
            if ca.eq(cb):
                continue
            if ca.sort() == T.REAL and self.prove_congruent(ctx, ca, cb, depth + 1):
                continue
            r, _ = self.solve_slim(*ctx, ca != cb, timeout=20000)
            if r != z3.unsat:
                return False
        return True

    def prove_equal_direct(self, ctx, a, b, depth=0):
        """Prove a == b under ctx, using the fold-congruence lemma for aggregates
        (proved once by induction on n):
            n == m  and  forall j < n. f(j) == g(j)   ==>   Fold_op(n, f) == Fold_op(m, g)
        Returns (status, model, note): status is unsat (proved), sat (genuine mismatch) or
        unknown.  A mismatch is only trusted if every same-op aggregate pair was resolved."""
        lemmas, unresolved, witness = [], 0, None
        for x in T.collect_aggs(a):
            for y in T.collect_aggs(b):
                ax, ay = T.agg_of(x), T.agg_of(y)
                if ax.op != ay.op or depth > 4:
                    continue
                j = z3.BitVec(T.fresh_name("jj"), T.IW)
                nx, bx = ax.instantiate(x.children(), j)
                ny, by = ay.instantiate(y.children(), j)
                r, m = self.solve_slim(*ctx, *lemmas, nx != ny, timeout=20000)
                if r != z3.unsat:
                    unresolved += 1
                    if r == z3.sat and witness is None:
                        witness = (m, "number of summed terms differs from the spec")
                    continue
                ok, m2, note = self.prove_equal(ctx + lemmas + [j >= 0, j < nx], bx, by, depth + 1)
                if ok == z3.unsat:
                    lemmas.append(x == y)
                else:
                    unresolved += 1
                    if ok == z3.sat and witness is None:
                        witness = (m2, "a summand differs from the spec's")
        r, m = self.solve_slim(*ctx, *lemmas, a != b)
        if r == z3.sat and unresolved:
            # a mismatching count/summand alone does not prove the folds differ (e.g. nvcc may
            # peel an iteration), so stay sound and report unknown
            return z3.unknown, None, "aggregates could not be matched" + (f" ({witness[1]})" if witness else "")
        return r, m, ""

    def check_functional(self):
        for t in self.tensors:
            if t.role != "output" or t.name not in self.spec.math:
                continue
            if self.mode != "int":
                self.add("functional", "unknown", f"{t.name}: skipped (integer overflow makes "
                         "addresses diverge from the spec layout)")
                continue
            fn = self.spec.math[t.name]
            status, n_obl, sites = "proved", 0, []
            for e, off, v in self.store_sites():
                if not isinstance(v, T.FV):
                    continue
                idx, dom = self.idx_vars(t)
                ctx = [*self.tc, *T.real_axioms(), self.PC(e), *dom, self.ADDR(e, off) == self.target(t, idx)]
                r, _ = self.solve(*ctx, timeout=20000)
                if r == z3.unsat:
                    continue              # this store never writes into t
                n_obl += 1
                want = fn(self.P, self.X, *idx)
                r, m, note = self.prove_equal(ctx, v.r, want)
                if r == z3.sat:
                    status = "bug"
                    self.add("functional", "bug", f"value written to {t.name} differs from spec_math "
                             f"(algebraic error != 0{'; ' + note if note else ''})", e,
                             self.witness(m, extra={f"{t.name}[{d}]": i for d, i in enumerate(idx)}),
                             query=([c for c in ctx if c.sort() == z3.BoolSort()], "int"))
                    break
                if r == z3.unknown:
                    status = "unknown"
                    self.add("functional", "unknown", f"could not prove {t.name} == spec_math {note}", e)
                    break
                sites.append((e, v.r, ctx))
            if status != "proved":
                continue
            if n_obl == 0:
                self.add("functional", "bug", f"no store writes {t.name}")
                continue
            self.add("functional", "proved", f"{t.name} == spec_math over the reals ({n_obl} store site(s))")
            if t.name in self.spec.tol:
                self.check_tolerance(t, sites)

    def check_tolerance(self, t, sites):
        kind, eps = self.spec.tol[t.name]
        worst = 0.0
        for e, expr, ctx in sites:
            b = roundoff.bound(self, expr, ctx, kind)
            if b is None:
                self.add("tolerance", "unknown", f"no {kind} round-off bound derivable for {t.name}", e)
                return
            worst = max(worst, b)
        self.add("tolerance", "proved" if worst <= eps else "bug",
                 f"|{t.name}_float - {t.name}_real| <= {worst:.3g} ({kind}; spec_tol {eps:g})")
