"""G3s: G3's graphs with their edges set along the true spring axes instead of learned. A companion to G3, on its
layouts and runs.

Learned edges in G3 trail perfect edges (the true pulls fed to the vertices). Two things sit between them: learning
the axes, and the machinery itself (each edge's reservoir and readout, the embedding's scale, what is sent). Setting
every edge along its spring's axis, with nothing learned but the readouts (ridge chosen on the held-out training runs,
as in G3), measures the machinery alone. Tied edges read the difference across their spring, P^a = n / sqrt 2,
P^b = -n / sqrt 2, and write back with the transpose; free edges read the same and write along n.
"""

import numpy as np
import torch
from common import main
from g1_memory import data, tank_reference
from g3_closed import parse

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def true_params(spec, P):
    """Every edge along its spring's axis: reading the difference, writing back along the axis."""
    nax = sheaf.axes(P, [tuple(e) for e in spec.ends])           # from each edge's first end to its second
    t = lambda x: torch.from_numpy(np.asarray(x, float))
    zeros = t(np.zeros((spec.m, 0, 2)))
    E = t(nax[:, :, None])
    return pg.Params(t(nax[:, None, :]), t(-nax[:, None, :]), zeros, zeros, -E, E)


def run(cfg: dict, seed: int):
    p = cfg["g3s"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    rows = []
    for k in range(p["layouts"]):
        lrng = np.random.default_rng([seed, k])
        P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
        edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
        springs = [tuple(sorted(e)) for e in edges]
        Phi = sheaf.exact_step(w, P, edges)
        P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
        for q in p["levels"]:
            i = p["r1_levels"].index(q)
            _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
            Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
            clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
            _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
            exact = ((xpred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean()
            _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
            Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
            row = {"layout": k, "q": q, "true_axes": {}, "ridge": {}}
            for name in p["variants"]:
                kind, sent, hops = parse(name)
                spec = pg.Spec.build(n, springs, kind, 2, p["r"], 0)
                g = pg.Graph.make(spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tuple(mus) + (0j,),
                                  share=p["share"], split=p["split"], hops=hops, send=sent)
                g.params = true_params(spec, P)
                pg.select_ridge(g, Y[train_all], fit, val, b)
                with torch.no_grad():
                    yhat = g.forward(Y, train_all, b)["yhat"][test][..., b:-1].numpy().transpose(0, 3, 1, 2)
                row["true_axes"][name] = float(((yhat - clean_next) ** 2).mean() / exact - 1)
                row["ridge"][name] = g.lam
            rows.append(row)
            print(f"layout {k} q {q:g}: true axes " + ", ".join(f"{m} {100 * v:.1f}%"
                                                              for m, v in row["true_axes"].items()), flush=True)
    return {"rows": rows, "sigma": sigma}, {}


if __name__ == "__main__":
    main("g3s", run)
