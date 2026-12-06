"""Shared plumbing for Part 3's experiment scripts: paths, the command line, saving runs.

Every script is `config and seed in, results out`:

    python experiments/s0_edges.py                         # every seed in configs/s0.toml
    python experiments/s0_edges.py --seed 0 --seed 1       # chosen seeds

Part 3 builds on Part 2's experiments (the world, its streams, the references): their folder is put on the path, so a
script here can `from g4_readout import ...` as Part 2's own scripts do.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from nsp import config
from nsp.results import save_run

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
CONFIGS = STUDY / "configs"
PART2 = STUDY.parent / "04-predictive-graph" / "experiments"
if str(PART2) not in sys.path:
    sys.path.append(str(PART2))


def main(experiment: str, run) -> None:
    ap = argparse.ArgumentParser(description=f"{experiment}: config and seed in, results out")
    ap.add_argument("--config", default=str(CONFIGS / f"{experiment}.toml"))
    ap.add_argument("--seed", type=int, action="append", help="seed to run (repeatable); default: [run] seeds")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()
    cfg = config.load(args.config)
    for seed in args.seed or cfg["run"]["seeds"]:
        t0 = time.time()
        metrics, arrays = run(cfg, seed)
        out = save_run(Path(args.out) / experiment / f"seed-{seed}", metrics, arrays, cfg)
        print(f"{experiment} seed {seed}: {time.time() - t0:.1f} s -> {out}")
