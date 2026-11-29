"""Tensor-level kernel specifications (the five parts of a TensorLean spec).

    spec_math    -> Spec.math     tensor function over the reals, per output tensor
    spec_mut     -> (not modelled: only read-only inputs and write-only outputs)
    spec_layout  -> Tensor.layout index -> element offset from the tensor's pointer
    spec_tol     -> Spec.tol      ('abs'|'rel', epsilon) per output
    requires     -> Spec.requires precondition over shape/scalar parameters

Integers in specs are *ideal* (128-bit, never wrap): this is what makes the lowered spec
catch 32-bit overflows in kernels.  Reals are exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import z3

from . import terms as T


@dataclass
class Tensor:
    name: str
    ptr: str                         # name of the pointer parameter
    shape: tuple
    layout: Callable                 # (*idx) -> element offset (ideal int)
    role: str = "input"              # input | output
    dtype: str = "f32"
    extent: object = None            # allocated elements (default: prod(shape))
    align: int | None = None         # guaranteed pointer alignment in bytes
    bound: float = 1e4               # |x| <= bound for inputs (round-off analysis)

    @property
    def esize(self):
        return {"f32": 4, "i32": 4, "i64": 8}[self.dtype]


@dataclass
class Spec:
    kernel: str
    source: str
    params: list                     # [(name, type)] in kernel-argument order; type in ptr/i32/u32/i64/f32
    tensors: Callable                # P -> [Tensor]
    launch: Callable                 # P -> {'grid': (x,y,z), 'block': (x,y,z)}
    requires: Callable = lambda P: []
    math: dict = field(default_factory=dict)   # output name -> (P, X, *idx) -> real term
    tol: dict = field(default_factory=dict)    # output name -> ('abs'|'rel', eps)
    param_bounds: dict = field(default_factory=dict)  # float param -> |p| bound
    description: str = ""
    expect: list = field(default_factory=list)  # expected finding kinds (for the test-suite)
    expect_unknown: list = field(default_factory=list)  # checks known to be beyond the tool
    reference: Callable = None       # optional NumPy oracle for GPU replay: (params, inputs) -> outputs
    nvcc_flags: tuple = ("-O3",)


class Params:
    """Spec-side view of kernel parameters: ints are ideal BV128, floats are reals."""

    def __init__(self, values: dict):
        self._v = values

    def __getattr__(self, k):
        try:
            return self._v[k]
        except KeyError:
            raise AttributeError(k)


class TensorView:
    def __init__(self, P, tensors):
        self._P = P
        self._t = {t.name: t for t in tensors}

    def __getattr__(self, name):
        t = self._t[name]
        P = self._P

        class _Idx:
            def __getitem__(_, idx):
                if not isinstance(idx, tuple):
                    idx = (idx,)
                addr = getattr(P, t.ptr) + t.esize * to_int(t.layout(*idx))
                a64 = z3.Extract(63, 0, addr)
                if t.dtype == "f32":
                    return T.MemF32L(a64, addr)
                raise NotImplementedError("non-f32 tensors in spec_math")
        return _Idx()


def to_int(x):
    return T.ival(x) if isinstance(x, int) else x


# ----- spec-level math helpers ---------------------------------------------------------
def Sum(n, f):
    j = z3.BitVec(T.fresh_name("js"), T.IW)
    return T.make_agg("+", to_int(n), j, f(j), origin="spec")


def Max(n, f):
    j = z3.BitVec(T.fresh_name("js"), T.IW)
    return T.make_agg("max", to_int(n), j, f(j), origin="spec")


def exp(x):
    return T.Exp(x)


def ceil_div(a, b):
    return (to_int(a) + to_int(b) - 1) / to_int(b)


def If(c, a, b):
    return z3.If(c, a, b)


def real(i):
    """ideal integer -> real"""
    return z3.ToReal(z3.BV2Int(to_int(i), is_signed=True))
