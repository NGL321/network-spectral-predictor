"""S2b, an inspection after the run: is learning through the filter stopped by its objective or by its search?

For each setting, S2b's objective (the sensed copies' one-step error through the graph's own filter, the readout
solved on the complete bodies and the filter's gains recomputed at the angles; `nsp.pgraph_ss.sensed_error`) at
S2b's start and at the springs' true axes. S2b's results record it round by round, so where each setting stopped is
read there. If the objective at the true axes sits at the floor the successful settings reached while the failing
ones stopped well above it, the failures are places the search stopped, not a misleading objective.

    python experiments/s2b_objective_check.py                      # every setting of configs/s2b.toml's seeds
    python experiments/s2b_objective_check.py 0 1 1e-7 1           # seed, layout, level, number hidden (repeatable)
"""

import sys
import time

import numpy as np
import torch
from common import CONFIGS
from g1_memory import data, tank_reference
from s2b_learn_hidden import complete_readout, em

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import pgraph_ss as ss


def objective(g1, theta, Yt, X, complete, copies, prior, fit, b, T):
    """S2b's objective at the angles theta, the readout and the filter's gains recomputed there."""
    lg, prof = complete_readout(g1, theta, Yt, complete, fit, b)
    r, r0 = torch.as_tensor(lg.R[0, :lg.C * lg.N]), torch.tensor(lg.r0, dtype=torch.float64)
    G = ss.gains(lg, copies, prof, prior, T)
    with torch.no_grad():
        return float(ss.sensed_error(g1, theta, r, r0, X, copies, G, b))


def check(p, w, seed, k, q, h):
    """S2b's setting (the same named random streams) up to its start; the objective there and at the true axes."""
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all = slice(0, ntr)
    folds = pg.parts(ntr, p["folds"])
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    _, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
    prior = p["amplitude"] ** 2 + sigma**2
    hidden = sorted(np.random.default_rng([seed, k, 200]).permutation(n)[:h].tolist())
    sensed = np.ones(2 * n, bool)
    for v in hidden:
        sensed[2 * v:2 * v + 2] = False
    _, _, _, start = em(p, n, T, springs, hidden, tuple(mus) + (0j,), Y, train_all, fit, val, folds, b, P,
                        np.random.default_rng([seed, k, 400, len(hidden)]))
    theta0, _, _, g1, complete = start
    if g1 is None:
        return {"hidden": hidden, "complete": []}
    Yt = Y[train_all]
    X = torch.as_tensor(Yt.numpy().reshape(Yt.shape[0], 2 * n, T))
    nax = sheaf.axes(P, springs)
    truth = torch.as_tensor(np.arctan2(nax[:, 1], nax[:, 0]))
    return {"hidden": hidden, "complete": complete,
            "start": objective(g1, theta0.clone().double(), Yt, X, complete, sensed, prior, fit, b, T),
            "true_axes": objective(g1, truth.clone().double(), Yt, X, complete, sensed, prior, fit, b, T)}


def main():
    torch.set_num_threads(1)
    cfg = config.load(str(CONFIGS / "s2b.toml"))
    p, w = cfg["s2b"], config.world_from(cfg)
    args = sys.argv[1:]
    if args:
        todo = [(int(args[j]), int(args[j + 1]), float(args[j + 2]), int(args[j + 3])) for j in range(0, len(args), 4)]
    else:
        todo = [(s, k, q, h) for s in cfg["run"]["seeds"] for k in range(p["layouts"]) for q in p["levels"]
                for h in p["hidden_counts"]]
    for seed, k, q, h in todo:
        t0 = time.time()
        res = check(p, w, seed, k, q, h)
        if "start" not in res:
            print(f"seed {seed} layout {k} q {q:g} hidden {res['hidden']}: no complete body (not run)", flush=True)
            continue
        print(f"seed {seed} layout {k} q {q:g} hidden {res['hidden']}: objective at the start {res['start']:.4g}, at "
              f"the true axes {res['true_axes']:.4g} (complete bodies {res['complete']}) [{time.time() - t0:.0f} s]",
              flush=True)


if __name__ == "__main__":
    main()
