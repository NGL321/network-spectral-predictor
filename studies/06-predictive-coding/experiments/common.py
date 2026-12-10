"""Shared plumbing for Part 4's experiment scripts: paths, the command line, saving runs.

Every script is `config and seed in, results out`:

    python experiments/p0_readouts.py                      # every seed in configs/p0.toml
    python experiments/p0_readouts.py --seed 0 --seed 1    # chosen seeds

A run can be cut short (one command may run two hours here). A script that computes its settings through `finished`
saves each one as it ends, and the same command run again picks up where it stopped: a setting is reused only by a run
of the same committed code, configuration and thread count, so the run assembled is the run a single command would have
made, bit for bit. Its meta.json records how many settings each invocation contributed.

Part 4 builds on Parts 2 and 3 (the world, its streams, the references, the graph): their folders are put on the
path, so a script here can `from g4_readout import ...` as Part 2's own scripts do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from nsp import config
from nsp.results import AT_START, save_run, to_jsonable

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
CONFIGS = STUDY / "configs"
PART2 = STUDY.parent / "04-predictive-graph" / "experiments"
PART3 = STUDY.parent / "05-sentinel" / "experiments"
for _part in (PART2, PART3):
    if str(_part) not in sys.path:
        sys.path.append(str(_part))


class Settings:
    """One seed's finished settings, kept beside its results folder until the run is saved whole."""

    def __init__(self, folder: Path, cfg: dict):
        self.folder = folder
        self.config = hashlib.sha256(json.dumps(to_jsonable(cfg), sort_keys=True).encode()).hexdigest()[:16]
        self.reusable = "+dirty" not in AT_START and AT_START != "unknown"
        self.reused, self.made = 0, 0
        folder.mkdir(parents=True, exist_ok=True)

    @property
    def stamp(self) -> dict:
        """What a reused setting must share with this run: the code, the configuration, and the thread count (read when
        the setting is asked for, after the script has set it; a reduction split differently rounds differently)."""
        import torch

        return {"code": AT_START, "config": self.config, "threads": torch.get_num_threads()}

    def _paths(self, key):
        name = "_".join(str(k) for k in key)
        return self.folder / f"{name}.json", self.folder / f"{name}.npz"

    def get(self, key, compute):
        """The setting `key`, from an earlier invocation if one finished it at the same stamp; else computed now and
        saved. `compute()` returns (row, arrays)."""
        js, npz = self._paths(key)
        if self.reusable and js.exists():
            saved = json.loads(js.read_text())
            if saved["stamp"] == self.stamp:
                self.reused += 1
                arrays = dict(np.load(npz, allow_pickle=False)) if npz.exists() else {}
                return saved["row"], arrays
        row, arrays = compute()
        self.made += 1
        if self.reusable:
            if arrays:
                np.savez_compressed(npz.with_suffix(".tmp.npz"), **{k: np.asarray(v) for k, v in arrays.items()})
                os.replace(npz.with_suffix(".tmp.npz"), npz)
            tmp = js.with_suffix(".tmp")
            tmp.write_text(json.dumps(to_jsonable({"stamp": self.stamp, "row": row})))
            os.replace(tmp, js)                         # a run killed mid-write leaves no half-written setting
        return row, arrays


_CURRENT: Settings | None = None


def finished(key, compute):
    """`compute()` for one setting of the seed being run, or its result from an earlier invocation (`Settings`)."""
    if _CURRENT is None:
        return compute()
    return _CURRENT.get(tuple(key), compute)


def main(experiment: str, run) -> None:
    global _CURRENT
    ap = argparse.ArgumentParser(description=f"{experiment}: config and seed in, results out")
    ap.add_argument("--config", default=str(CONFIGS / f"{experiment}.toml"))
    ap.add_argument("--seed", type=int, action="append", help="seed to run (repeatable); default: [run] seeds")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()
    cfg = config.load(args.config)
    for seed in args.seed or cfg["run"]["seeds"]:
        t0 = time.time()
        folder = Path(args.out) / experiment / f"seed-{seed}"
        partial = folder.with_name(folder.name + ".partial")
        _CURRENT = Settings(partial, cfg)
        metrics, arrays = run(cfg, seed)
        if _CURRENT.reused:
            metrics["assembled"] = {"settings_reused": _CURRENT.reused, "settings_made_last": _CURRENT.made,
                                    "stamp": _CURRENT.stamp}
        out = save_run(folder, metrics, arrays, cfg)
        shutil.rmtree(partial, ignore_errors=True)
        _CURRENT = None
        print(f"{experiment} seed {seed}: {time.time() - t0:.1f} s -> {out}")
