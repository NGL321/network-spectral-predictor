"""Part 3's learner, written once: how every stage after S0 learns a graph's edges (S0's verdict, set in each stage's
config as `objective` and `refine`).

    start     the closed-form joint fit (`nsp.pgraph.granger_init`), on the training runs it is given
    learn     Adam on the vertices' energy, cross-fitted over every training run or measured on the last few
              (`objective`), the readouts re-solved inside each step; then, if `refine`, L-BFGS over the edges' angles
    finish    the readouts' ridges chosen on the held-out runs and solved on every training run, as G4's were

With commands (U, the pushes the graph knows it made) every step reads them as one more channel of the pushed vertices.
"""

from __future__ import annotations

import numpy as np

from nsp import pgraph as pg


def energy_of(p, g, Yt, fit, val, folds, b, U=None):
    """The energy the edges learn from: (params, gates) -> energy."""
    if p["objective"] == "crossfit":
        return lambda prm, w=None: pg.crossfit_energy(g, Yt, folds, b, prm, p["stride"], w, U)
    return lambda prm, w=None: pg.energy(Yt, g.forward(Yt, fit, b, prm, mask=w, stride=p["stride"], U=U)["yhat"],
                                         val, b)


def choose_ridge(p, g, Yt, fit, val, folds, b, grid, mus, U=None):
    """The readouts' ridges, by the same energy."""
    if p["objective"] == "crossfit":
        return pg.select_ridge_crossfit(g, Yt, folds, b, grid, mus, p["stride"], U)
    return pg.select_ridge(g, Yt, fit, val, b, grid, mus, U)


def start(g, Yt, fit, b, U=None):
    """The closed-form start, on the training runs `fit` (G4's: the first 16)."""
    g.lam = 1e-8
    if g.spec is not None:
        g.params = pg.granger_init(g, Yt, fit, b, np.random.default_rng(0), U)
    return g


def learn(p, g, Yt, fit, val, folds, b, mus, U=None):
    """Adam on the chosen energy from the graph's current maps, then L-BFGS over the angles if `refine`. A graph
    without edges only chooses its ridges."""
    if g.spec is None:
        pg.select_ridge(g, Yt, fit, val, b, pg.RIDGES, mus, U)
        return g
    if p["objective"] == "crossfit":
        pg.train_crossfit(g, Yt, folds, b, p["adam_steps"], p["learning_rate"], p["stride"], mus=mus, U=U)
    else:
        pg.train(g, Yt, fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"], mus=mus, U=U)
    if p["refine"]:
        e = energy_of(p, g, Yt, fit, val, folds, b, U)
        pg.refine(g, lambda prm: e(prm), p["refine_iterations"])
    return g


def finish(g, Yt, fit, val, b, mus, U=None):
    """The final readouts' ridges, chosen as G4's were (held-out runs, the fine grid)."""
    pg.select_ridge(g, Yt, fit, val, b, pg.FINE_RIDGES, mus, U)
    return g
