"""python -m tensorlean [spec-module ...]   (default: every spec under specs/)"""
import argparse
import glob
import importlib.util
import os
import sys
import time

from .checks import ROOT, Verifier


def load_specs(paths):
    specs = []
    for p in paths:
        spec = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        specs += list(getattr(mod, "SPECS", [])) or [mod.SPEC]
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="*")
    ap.add_argument("-k", "--kernel", help="only kernels whose name contains this")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()
    paths = a.specs or sorted(glob.glob(os.path.join(ROOT, "specs", "*.py")))
    rows = []
    for s in load_specs(paths):
        if a.kernel and a.kernel not in s.kernel:
            continue
        print(f"\n=== {s.kernel}  ({s.source})  {s.description}")
        t0 = time.time()
        v = Verifier(s, verbose=not a.quiet)
        fs = v.check_all()
        bugs = sorted({f.check for f in fs if f.status == "bug"})
        unk = sorted({f.check for f in fs if f.status == "unknown"})
        dt = time.time() - t0
        verdict = "BUG" if bugs else ("UNKNOWN" if unk else "VERIFIED")
        if not bugs and unk and set(unk) <= set(s.expect_unknown):
            verdict = "PARTIAL"     # everything proved except checks declared beyond the tool
        exp = sorted(set(s.expect))
        ok = bugs == exp and (not unk or bool(bugs) or set(unk) <= set(s.expect_unknown))
        print(f"--> {verdict} {bugs or ''} in {dt:.1f}s   expected {exp or 'VERIFIED'}  {'OK' if ok else 'MISMATCH'}")
        for n in v.ex.notes:
            print("    note:", n)
        rows.append((s.kernel, verdict, bugs, exp, ok, dt))
    print("\n%-34s %-9s %-36s %s" % ("kernel", "verdict", "bug classes", "time"))
    for k, vd, b, e, ok, dt in rows:
        print("%-34s %-9s %-36s %5.1fs %s" % (k, vd, ",".join(b), dt, "" if ok else "  <-- expected " + ",".join(e)))
    sys.exit(0 if all(r[4] for r in rows) else 1)


if __name__ == "__main__":
    main()
