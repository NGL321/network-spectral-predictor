"""Compare two runs of one experiment number by number: committed results against a rerun.

    python tools/compare_runs.py <results root A> <results root B> <experiment> [--seed 0] [--rtol 1e-9]

Every number in metrics.json is compared (dicts by key, lists by position) and every array in arrays.npz. The report
gives how many numbers are bitwise identical, the largest absolute and relative differences, the paths that differ
beyond the tolerance, and anything present on one side only. Wall-clock timings (keys containing "seconds") are
skipped. Exit status 0 when everything agrees within the tolerance.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def number(x):
    """A JSON value as a float if it is a number (the results store inf and nan as strings)."""
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str) and x.lower() in ("inf", "-inf", "infinity", "-infinity", "nan"):
        return float(x.lower().replace("infinity", "inf"))
    return None


def walk(a, b, path, out):
    """Compare two JSON values, recording every number pair and every mismatch of shape or kind."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if "seconds" in str(k):
                continue
            if k not in a or k not in b:
                out["one_side"].append(f"{path}/{k} ({'B' if k not in a else 'A'} only)")
            else:
                walk(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["shape"].append(f"{path}: {len(a)} against {len(b)} items")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    else:
        x, y = number(a), number(b)
        if x is None or y is None:
            if a != b:
                out["other"].append(f"{path}: {a!r} against {b!r}")
            return
        out["pairs"].append((path, x, y))


def differences(pairs):
    """Absolute and relative difference of each pair (equal infinities and nans count as identical)."""
    rows = []
    for path, x, y in pairs:
        if x == y or (math.isnan(x) and math.isnan(y)):
            rows.append((path, 0.0, 0.0, True))
            continue
        d = abs(x - y)
        rows.append((path, d, d / max(abs(x), abs(y), 1e-300), False))
    return rows


def compare(root_a, root_b, experiment, seed=0, rtol=1e-9):
    da, db = Path(root_a) / experiment / f"seed-{seed}", Path(root_b) / experiment / f"seed-{seed}"
    out = {"pairs": [], "one_side": [], "shape": [], "other": []}
    walk(json.loads((da / "metrics.json").read_text()), json.loads((db / "metrics.json").read_text()), "metrics", out)
    na, nb = da / "arrays.npz", db / "arrays.npz"
    if na.exists() or nb.exists():
        A = dict(np.load(na)) if na.exists() else {}
        B = dict(np.load(nb)) if nb.exists() else {}
        for k in sorted(set(A) | set(B)):
            if k not in A or k not in B:
                out["one_side"].append(f"arrays/{k} ({'B' if k not in A else 'A'} only)")
            elif A[k].shape != B[k].shape:
                out["shape"].append(f"arrays/{k}: {A[k].shape} against {B[k].shape}")
            else:
                out["pairs"] += [(f"arrays/{k}[{i}]", float(x), float(y))
                                 for i, (x, y) in enumerate(zip(A[k].ravel(), B[k].ravel()))]
    rows = differences(out["pairs"])
    over = sorted((r for r in rows if r[2] > rtol), key=lambda r: -r[2])
    return {"numbers": len(rows), "identical": sum(r[3] for r in rows),
            "max_abs": max((r[1] for r in rows), default=0.0), "max_rel": max((r[2] for r in rows), default=0.0),
            "over": over, "one_side": out["one_side"], "shape": out["shape"], "other": out["other"]}


def report(experiment, c, rtol, show=12):
    ok = not (c["over"] or c["one_side"] or c["shape"] or c["other"])
    print(f"{experiment}: {c['numbers']} numbers, {c['identical']} bitwise identical; largest difference "
          f"{c['max_abs']:.3g} absolute, {c['max_rel']:.3g} relative; {len(c['over'])} beyond rtol {rtol:g}"
          f" -> {'AGREE' if ok else 'DIFFER'}")
    for path, d, r, _ in c["over"][:show]:
        print(f"    {path}: {d:.3g} absolute, {r:.3g} relative")
    for kind in ("one_side", "shape", "other"):
        for line in c[kind][:show]:
            print(f"    {kind}: {line}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root_a")
    ap.add_argument("root_b")
    ap.add_argument("experiment", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rtol", type=float, default=1e-9)
    args = ap.parse_args()
    ok = [report(e, compare(args.root_a, args.root_b, e, args.seed, args.rtol), args.rtol) for e in args.experiment]
    sys.exit(0 if all(ok) else 1)
