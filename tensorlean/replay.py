"""Replay verifier counterexamples on the real GPU.

For each bug the verifier reports, the bug's own SMT query is re-solved while *minimising*
the total tensor footprint, so the witness shape fits on the device.  The unmodified kernel
is then launched (CUDA driver API, PTX JIT) in a child process, optionally under
compute-sanitizer (memcheck / racecheck), and we record what the hardware actually does:
illegal addresses, sanitizer reports, output elements left unwritten (sentinel), or values
that differ from a NumPy reference of spec_math.

    python -m tensorlean.replay specs/gemm_like.py -k grouped_store_buggy
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys

import z3

from . import terms as T
from .intlift import Lifter, NotLiftable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SANITIZER = os.environ.get("TL_SANITIZER") or next(
    (p for p in ["/home/cheng/miniconda3/envs/gpu-learning/bin/compute-sanitizer"] if os.path.exists(p)),
    "compute-sanitizer")
MAX_BYTES = 20 << 30
SENTINEL_F = 0x7FC0DEAD      # NaN payload we never compute
SENTINEL_I = 0x7EADBEEF


# ----------------------------------------------------------------------------- parent side
def minimize(ver, finding):
    """re-solve the finding's query minimising sum of tensor bytes; return int params"""
    ptrs = {t.ptr for t in ver.tensors}
    fallback = {k: v for k, v in finding.witness.items() if k in ver.param_syms and k not in ptrs}
    if finding.query is None:
        return fallback
    cs, mode = finding.query
    total = sum((ver.nbytes(t) for t in ver.tensors), T.ival(0))
    o = z3.Optimize()
    o.set("timeout", 30000)
    try:
        if mode == "int":
            L = Lifter()
            o.add(*[L.lift(c) for c in list(ver.base) + list(cs)])
            obj = L.lift(total)
            o.add(*L.side, *L.links())
        else:
            raise NotLiftable("bv")
    except NotLiftable:
        L = None
        o.add(*ver.base, *cs)
        obj = total
    o.minimize(obj)
    if o.check() != z3.sat:
        return fallback
    m = o.model()
    ver._lifter = L
    out = {}
    for name, v in ver.param_syms.items():
        if isinstance(v, T.IV) and name not in {t.ptr for t in ver.tensors}:
            x = ver._eval_int(m, v.i)
            out[name] = x - (1 << T.IW) if x >= 1 << (T.IW - 1) else x
    return out


def run_child(spec_file, kernel, params, tool=None, timeout=600):
    cmd = [sys.executable, "-m", "tensorlean.replay", "--child", spec_file, kernel, json.dumps(params)]
    if tool:
        cmd = [SANITIZER, "--tool", tool, "--print-limit", "3", *cmd]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    obs = {}
    for line in p.stdout.splitlines():
        if line.startswith("TLJSON "):
            obs = json.loads(line[7:])
    if tool:
        out = p.stdout + p.stderr
        m = re.search(r"ERROR SUMMARY: (\d+) error", out) or re.search(r"RACECHECK SUMMARY: (\d+) hazard", out)
        obs["sanitizer_errors"] = int(m.group(1)) if m else None
        first = re.search(r"========= (Invalid [^\n]*|Misaligned [^\n]*|Error: Race reported[^\n]*|"
                          r"(?:Warning|Error): [^\n]*hazard[^\n]*)", out)
        obs["sanitizer_first"] = first.group(1).strip() if first else ""
    if p.returncode and "error" not in obs:
        obs["error"] = (p.stderr.strip().splitlines() or ["exit %d" % p.returncode])[-1]
    return obs


def replay(spec_file, spec, ver, findings, verbose=True):
    rows = []
    for f in findings:
        if f.status != "bug" or f.check in ("tolerance",):
            continue
        params = minimize(ver, f)
        nbytes = concrete_bytes(spec, params)
        rec = {"kernel": spec.kernel, "check": f.check, "params": params, "bytes": nbytes}
        if nbytes > MAX_BYTES:
            rec["observed"] = f"skipped: witness needs {nbytes / 2**30:.1f} GiB"
        else:
            tool = {"oob": "memcheck", "align": "memcheck", "race": "racecheck"}.get(f.check)
            if f.check == "race" and "global memory" in f.msg:
                tool = None          # racecheck only covers shared memory; compare outputs instead
            if f.check == "align":
                params = {**params, "_misalign": 4}   # GPU allocations are 256B-aligned; offset them
            obs = run_child(spec_file, spec.kernel, params, tool)
            rec["observed"] = describe(obs)
            rec["raw"] = obs
        rows.append(rec)
        if verbose:
            print(f"  replay {f.check:10} params={params}  ->  {rec['observed']}", flush=True)
    return rows


def describe(obs):
    parts = []
    if obs.get("error"):
        parts.append(obs["error"])
    if obs.get("sanitizer_errors"):
        parts.append(f"compute-sanitizer: {obs['sanitizer_errors']} error(s), e.g. {obs.get('sanitizer_first', '')}")
    for name, n in obs.get("unwritten", {}).items():
        if n:
            parts.append(f"{n} element(s) of {name} never written")
    for name, n in obs.get("mismatch", {}).items():
        if n:
            parts.append(f"{n} element(s) of {name} differ from the NumPy reference")
    if not parts and obs.get("sample"):
        parts.append("no fault; outputs " + ", ".join(f"{k}[:4]={v}" for k, v in obs["sample"].items()))
    return "; ".join(parts) or "no failure observed"


def concrete_params(spec, params):
    vals = {}
    for name, ty in spec.params:
        if ty == "f32":
            vals[name] = z3.RealVal(1.5)
        elif ty == "ptr":
            vals[name] = T.ival(1 << 32)
        else:
            vals[name] = T.ival(int(params[name]))
    from .spec import Params
    return Params(vals)


def ev(x):
    x = z3.simplify(x if isinstance(x, z3.ExprRef) else T.ival(x))
    return x.as_signed_long()


def concrete_bytes(spec, params):
    from .spec import to_int
    try:
        P = concrete_params(spec, params)
    except KeyError:
        return 1 << 62
    total = 0
    for t in spec.tensors(P):
        n = to_int(t.extent) if t.extent is not None else None
        if n is None:
            n = T.ival(1)
            for d in t.shape:
                n = n * to_int(d)
        total += t.esize * ev(n)
    return total


# ----------------------------------------------------------------------------- child side
def child(spec_file, kernel, params):
    import importlib.util

    import numpy as np

    from .gpu import GPU, CudaError
    from .spec import to_int
    import ctypes
    mod_spec = importlib.util.spec_from_file_location("s", spec_file)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    spec = [s for s in getattr(mod, "SPECS", [getattr(mod, "SPEC", None)]) if s.kernel == kernel][0]
    P = concrete_params(spec, params)
    tensors = spec.tensors(P)
    L = spec.launch(P)
    grid, block = [ev(g) for g in L["grid"]], [ev(b) for b in L["block"]]
    src = os.path.join(ROOT, "kernels", spec.source)
    ptx_path = os.path.join(ROOT, "build", os.path.splitext(spec.source)[0] + ".gpu.ptx")
    if not os.path.exists(ptx_path) or os.path.getmtime(ptx_path) < os.path.getmtime(src):
        subprocess.run(["nvcc", "-arch=sm_89", "-ptx", "-lineinfo", *spec.nvcc_flags, src, "-o", ptx_path], check=True)
    gpu = GPU()
    fn = gpu.function(gpu.module(open(ptx_path).read()), kernel)
    rng = np.random.default_rng(0)
    bufs, host = {}, {}
    for t in tensors:
        n = ev(to_int(t.extent)) if t.extent is not None else int(np.prod([ev(to_int(d)) for d in t.shape]))
        mis = int(params.get("_misalign", 0))
        d = gpu.alloc(n * t.esize + (16 if mis else 0)) + mis
        if t.role == "input":
            a = (rng.uniform(-1, 1, n).astype(np.float32) if t.dtype == "f32"
                 else rng.integers(0, 1000, n).astype(np.int32))
            gpu.h2d(d, a.tobytes())
            host[t.name] = a
        else:
            gpu.fill32(d, SENTINEL_F if t.dtype == "f32" else SENTINEL_I, n)
        bufs[t.name] = (d, n, t)
    args = []
    ptr_of = {t.ptr: bufs[t.name][0] for t in tensors}
    for name, ty in spec.params:
        if ty == "ptr":
            args.append(ctypes.c_uint64(ptr_of[name]))
        elif ty == "f32":
            args.append(ctypes.c_float(params.get(name, 1.5)))
        else:
            args.append(ctypes.c_int32(int(params[name])) if ty == "i32" else ctypes.c_uint32(int(params[name])))
    obs = {"grid": grid, "block": block}
    try:
        gpu.launch(fn, grid, block, args)
    except CudaError as e:
        obs["error"] = str(e)
        print("TLJSON " + json.dumps(obs))
        return
    obs["unwritten"], obs["mismatch"] = {}, {}
    outs = {}
    for name, (d, n, t) in bufs.items():
        if t.role != "output" or t.extent is not None:   # strided tensors have legitimate gaps
            continue
        raw = np.frombuffer(gpu.d2h(d, n * t.esize), dtype=np.uint32)
        sentinel = SENTINEL_F if t.dtype == "f32" else SENTINEL_I
        obs["unwritten"][name] = int((raw == sentinel).sum())
        outs[name] = raw.view(np.float32 if t.dtype == "f32" else np.int32)
        obs.setdefault("sample", {})[name] = outs[name][:4].tolist()
    if spec.reference is not None:
        ref = spec.reference({k: int(v) for k, v in params.items()}, host)
        for name, want in ref.items():
            got = outs[name][: want.size]
            bad = ~np.isclose(got, want.ravel(), rtol=1e-4, atol=1e-5)
            obs["mismatch"][name] = int(bad.sum())
    print("TLJSON " + json.dumps(obs))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("-k", "--kernel")
    ap.add_argument("-o", "--out", default=os.path.join(ROOT, "results", "replay.json"))
    a = ap.parse_args()
    from .__main__ import load_specs
    from .checks import Verifier
    rows = []
    for path in a.specs:
        for s in load_specs([path]):
            if a.kernel and a.kernel not in s.kernel:
                continue
            if not s.expect:
                continue
            print(f"=== {s.kernel}", flush=True)
            v = Verifier(s)
            rows += replay(os.path.abspath(path), s, v, v.check_all())
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1, default=str)


if __name__ == "__main__":
    main()
