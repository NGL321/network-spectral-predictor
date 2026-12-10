"""Results on disk: one run, one folder.

    results/<experiment>/seed-<n>/metrics.json   scalars and small tables
    results/<experiment>/seed-<n>/arrays.npz     trajectories and curves for the figures
    results/<experiment>/seed-<n>/meta.json      config, code version, time, library versions
    results/<experiment>/seed-<n>/reproduced.json   (optional) a rerun's check of this run, from tools/compare_runs.py

Parallel runs never share a file, so seeds and configs can spread across machines later.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy


def to_jsonable(obj):
    """Convert NumPy containers and scalars (recursively) to plain Python."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    return obj


def git_version(cwd=None) -> str:
    """Short commit hash, with '+dirty' when the working tree differs from it; 'unknown' outside git.

    Untracked source files count as differences (new code that is not committed yet); generated outputs
    (results, notebooks, HTML exports) do not.
    """
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True,
                           check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=cwd,
                                capture_output=True, text=True).stdout.splitlines()
        generated = ("/results/", "/notebooks/", "notebooks/", "/validation/reruns/")
        dirty = [ln for ln in status if not any(g in ln[3:] or ln[3:].startswith(g) for g in generated)]
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


_PACKAGE = Path(__file__).resolve().parent


def code_version(fallback=None) -> str:
    """The version of the code that runs: this package's repository (an editable install or a checkout), wherever the
    results are written; else the repository holding `fallback` (the output folder, as before)."""
    v = git_version(_PACKAGE)
    return git_version(fallback) if v == "unknown" and fallback is not None else v


# Read when this module is imported, at the start of a run. Python has loaded the code by then, so a file edited while a
# run is going does not change that run: the version at the start is the version that ran.
AT_START = code_version()


def save_run(out_dir, metrics: dict, arrays: dict | None = None, config: dict | None = None) -> Path:
    """Write one run. meta.json records the code version at the start of the run (and, if the working tree changed
    while it ran, the version at the end as `code_at_save`), the time, and the libraries' versions: PyTorch's, and its
    thread count, when the run used it (a reduction split over a different number of threads rounds differently)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(to_jsonable(metrics), indent=1))
    if arrays:
        np.savez_compressed(out / "arrays.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    start = AT_START if AT_START != "unknown" else code_version(out)
    meta = {"code": start, "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    torch = sys.modules.get("torch")
    if torch is not None:
        meta["torch"], meta["threads"] = torch.__version__, torch.get_num_threads()
    end = code_version(out)
    if end != start:
        meta["code_at_save"] = end
    meta["config"] = config
    (out / "meta.json").write_text(json.dumps(to_jsonable(meta), indent=1))
    return out


def load_run(out_dir) -> dict:
    """One run: metrics, meta, arrays, and `reproduced`, the record of a rerun that checked it (None if none did)."""
    out = Path(out_dir)
    run = {"metrics": json.loads((out / "metrics.json").read_text()),
           "meta": json.loads((out / "meta.json").read_text()), "dir": out}
    npz = out / "arrays.npz"
    run["arrays"] = dict(np.load(npz, allow_pickle=False)) if npz.exists() else {}
    rep = out / "reproduced.json"
    run["reproduced"] = json.loads(rep.read_text()) if rep.exists() else None
    return run


def load_runs(root, experiment: str) -> list[dict]:
    """Every seed's run for one experiment, sorted by seed. A seed still running (its `seed-N.partial` folder of
    finished settings) is not a run and is left out."""
    base = Path(root) / experiment
    dirs = sorted((p for p in base.glob("seed-*") if p.name.split("-", 1)[1].isdigit()),
                  key=lambda p: int(p.name.split("-")[1]))
    return [load_run(p) for p in dirs]
