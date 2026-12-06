"""S2: hidden bodies. Can the graph track bodies it does not sense? On S0's layouts, runs and graph.

Until now every body was sensed and every vertex clamped to its reading. Here one or two bodies go unsensed. The graph
keeps a vertex for each, and that vertex's state has to be inferred, tick by tick, from what the sensed vertices
predict wrongly. With linear readouts every piece of the graph is linear, so the graph is one linear Gaussian
state-space model in its own states (`nsp.pgraph_ss`), and its inference is the Kalman filter on that model: its own
beliefs about the hidden vertices, with the precisions carried from tick to tick.

This first part asks only about inference: the graph is learned with every body sensed (as S0 learns it, with a
linear readout) and then run with some bodies hidden. Learning without ever sensing them comes next.

Predictors of the sensed bodies' next tilts, all scored on the same test runs:
  exact_partial    the exact Kalman filter, true model, given the same partial readings: the yardstick
  exact_full       the exact filter given every body: what hiding costs the best possible predictor
  graph_full       the learned graph given every body (teacher-forced): what the graph does when it senses all
  graph_kalman     the learned graph's own Kalman filter, the hidden bodies' readings withheld
  perfect_kalman   the same with the true axes (readout solved with every body sensed): inference alone
  sensed_only      a graph of the sensed bodies alone (the springs among them), learned on their readings: the
                   hidden bodies left to the tanks' memory
"""

import os
import time

import numpy as np
import torch
from common import finished, main
from g1_memory import data, tank_reference
from g3s_true_axes import true_params
from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs


def learn_linear(p, g, Yt, fit, val, folds, b):
    """S0's learner with a linear readout (mu = inf): Adam on the chosen energy from the closed-form start."""
    g.lam = 1e-8
    if g.spec is None:                                  # no springs among the sensed bodies: vertices alone
        pg.select_ridge(g, Yt, fit, val, b, pg.FINE_RIDGES)
        return g
    g.params = pg.granger_init(g, Yt, fit, b, np.random.default_rng(0))
    if p["objective"] == "crossfit":
        pg.train_crossfit(g, Yt, folds, b, p["adam_steps"], p["learning_rate"], p["stride"])
    else:
        pg.train(g, Yt, fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"])
    pg.select_ridge(g, Yt, fit, val, b, pg.FINE_RIDGES)
    return g


def graph(p, n, T, pairs, tank_mus):
    spec = pg.Spec.build(n, pairs, "diff", 2, p["r"], 0) if pairs else None
    return pg.Graph.make(spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                         split=p["split"], hops=2, send="now", mu=float("inf"))


def setting(cfg, seed, k, q):
    p = cfg["s2"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    folds = pg.parts(ntr, p["folds"])
    lrng = np.random.default_rng([seed, k])                                 # R1's layout stream
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)   # (runs, T', n, 2)
    clean_q = clean_next.reshape(clean_next.shape[:2] + (2 * n,)).transpose(0, 2, 1)       # (runs, 2n, T')
    Yflat = Yte.reshape(Yte.shape[:2] + (-1,))
    _, xfull, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yflat)
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    tank_mus = tuple(mus) + (0j,)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())     # (runs, n, 2, T)
    Yt = Y[train_all]
    Xq = Y[test].numpy().reshape(p["test_runs"], 2 * n, T)                            # the copies' readings

    def err(pred, copies):
        """Mean squared error on the clean next tilt of the given copies, over sigma^2. pred (runs, 2n, T)."""
        return float(((pred[:, copies, b:-1] - clean_q[:, copies]) ** 2).mean() / sigma**2)

    t0 = time.time()
    gl = learn_linear(p, graph(p, n, T, springs, tank_mus), Yt, fit, val, folds, b)
    learned_seconds = time.time() - t0
    gp = graph(p, n, T, springs, tank_mus)
    gp.params = true_params(gp.spec, P)
    pg.select_ridge(gp, Yt, fit, val, b, pg.FINE_RIDGES)
    models = {}
    for name, g in (("graph", gl), ("perfect", gp)):
        with torch.no_grad():
            out = g.forward(Y, train_all, b)
        resid = (Yt[..., b + 1:] - out["yhat"][train_all][..., b:-1]) ** 2
        models[name] = {"lg": ss.linear_graph(g, out["Rv"]), "sigma2": float(resid.mean()),
                        "teacher": out["yhat"][test].numpy().reshape(p["test_runs"], 2 * n, T)}

    hrng = np.random.default_rng([seed, k, 200])                            # which bodies go unsensed
    order = hrng.permutation(n)
    rows = []
    for hidden in [sorted(order[:h].tolist()) for h in p["hidden_counts"]]:
        sensed_bodies = [v for v in range(n) if v not in hidden]
        sensed = np.ones(2 * n, bool)
        for v in hidden:
            sensed[2 * v:2 * v + 2] = False
        sc, hc = np.flatnonzero(sensed), np.flatnonzero(~sensed)
        res = {}
        t1 = time.time()
        _, xpart, _ = rs.kalman_partial(Phi, q, sigma**2, P0, Yflat, sensed)
        res["exact_partial"] = {"sensed": err(xpart.transpose(0, 2, 1), sc), "hidden": err(xpart.transpose(0, 2, 1), hc)}
        res["exact_full"] = {"sensed": err(xfull.transpose(0, 2, 1), sc)}
        res["graph_full"] = {"sensed": err(models["graph"]["teacher"], sc)}
        for name in ("graph", "perfect"):
            m = models[name]
            prior = p["amplitude"] ** 2 + sigma**2
            pred, est = ss.kalman(m["lg"], Xq, sensed, m["sigma2"], prior)
            res[f"{name}_kalman"] = {"sensed": err(pred, sc), "hidden": err(pred, hc),
                                     "hidden_estimate": float(((est[:, hc, b + 1:] - clean_q[:, hc]) ** 2).mean()
                                                              / sigma**2), "sigma2": m["sigma2"]}
        # the sensed bodies alone: a graph of their own springs, learned on their readings
        idx = {v: j for j, v in enumerate(sensed_bodies)}
        sub = [(idx[a], idx[c]) for a, c in springs if a in idx and c in idx]
        gs = learn_linear(p, graph(p, len(sensed_bodies), T, sub, tank_mus), Yt[:, sensed_bodies], fit, val, folds, b)
        with torch.no_grad():
            ys = gs.forward(Y[:, sensed_bodies], train_all, b)["yhat"][test].numpy()
        pred_s = np.zeros((p["test_runs"], 2 * n, T))
        pred_s[:, sc] = ys.reshape(p["test_runs"], 2 * len(sensed_bodies), T)
        res["sensed_only"] = {"sensed": err(pred_s, sc), "springs_kept": len(sub)}
        base = res["exact_partial"]["sensed"]
        for name in res:
            res[name]["over_exact_partial"] = res[name]["sensed"] / base
        res["seconds"] = time.time() - t1
        rows.append({"layout": k, "q": q, "springs": springs, "hidden": hidden, "arms": res,
                     "learned_seconds": learned_seconds})
        print(f"layout {k} q {q:g} hidden {hidden}: " + ", ".join(
            f"{a} {100 * (res[a]['over_exact_partial'] - 1):.3f}%" for a in
            ("exact_full", "graph_full", "graph_kalman", "perfect_kalman", "sensed_only")), flush=True)
    return rows


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s2"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows += finished((k, q), lambda k=k, q=q: (setting(cfg, seed, k, q), {}))[0]
    summary = {}
    for q in p["levels"]:
        for h in p["hidden_counts"]:
            sel = [r for r in rows if r["q"] == q and len(r["hidden"]) == h]
            summary[f"{q}/{h}"] = {a: float(np.median([r["arms"][a]["over_exact_partial"] for r in sel]))
                                   for a in sel[0]["arms"] if a != "seconds"}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s2", run)
