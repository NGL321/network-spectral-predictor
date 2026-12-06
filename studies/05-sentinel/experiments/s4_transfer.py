"""S4a: transfer to new layouts. Does the graph reuse what it knows? On S0's world, layouts and runs.

One readout serves every body, and it holds what is the same everywhere in this world: how a pendulum swings and
how a spring pulls. A new layout changes only where the bodies hang and which pairs are springs. So a graph that has
learned one layout should need little data for the next: its readout carries over, and only the new springs' angles
are left to learn.

Each of the seed's three layouts is a target once; its source is the seed's next layout (cyclically). The source is
learned from all 20 of its training runs as S0 learns (`learner`), giving its readout and its tanks. Then, from the
target's first n training runs (n in `curve_runs`, the springs given):

  scratch    S0's learner on the n runs alone: the closed-form start, Adam on the energy cross-fitted over as many
             parts as divide n (up to five), ridges chosen the same way; with one run, the closed-form start alone
             with a linear readout
  transfer   the source's readout and tanks, held fixed; the target's angles from the closed-form start on the n
             runs, then learned by L-BFGS on the vertices' energy with that readout (`nsp.pgraph.predict_with`):
             eight numbers, and nothing solved on the runs, so all of them teach and none is held out

Scores on the target's test runs: the excess over the exact Kalman filter and the springs' median angle error. The
data each needs: the fewest runs at which its excess is within `reach` times what scratch reaches with all 20.
"""

import math
import os

import numpy as np
import torch
from common import finished, main
from g1_memory import data, tank_reference
from g4_readout import READOUTS
from learner import finish, learn, start

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def layout(p, seed, k):
    lrng = np.random.default_rng([seed, k])                                 # R1's layout stream
    P = sheaf.layout(p["n"], lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    return P, edges, [tuple(sorted(e)) for e in edges]


def runs_of(w, p, seed, k, q, P, edges):
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, p["train_runs"], np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    return Ytr, Xte, Yte


def graph(p, springs, T, tank_mus, mu):
    spec = pg.Spec.build(p["n"], springs, "diff", 2, p["r"], 0)
    return pg.Graph.make(spec, p["n"], 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                         split=p["split"], hops=2, send="now", mu=mu)


def scratch(p, g, Yn, b, tried):
    """S0's learner on the runs Yn alone (see the module's description)."""
    n = Yn.shape[0]
    g.lam = 1e-8
    g.params = pg.granger_init(g, Yn, slice(0, n), b, np.random.default_rng(0))
    if n == 1:
        g.mu = math.inf                     # nothing to choose a ridge with: the readout linear, its ridge fixed
        return g
    folds = pg.parts(n, max(d for d in range(1, min(n, p["folds"]) + 1) if n % d == 0))
    pg.train_crossfit(g, Yn, folds, b, p["adam_steps"], p["learning_rate"], p["stride"], mus=tried)
    pg.select_ridge_crossfit(g, Yn, folds, b, pg.FINE_RIDGES, tried, 1)
    return g


def setting(cfg, seed, k, q):
    p = cfg["s4"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all = slice(0, ntr)
    folds = pg.parts(ntr, p["folds"])
    start_mu, tried = READOUTS["default"]

    # the source: the next layout, learned from all its training runs as S0 learns
    ks = (k + 1) % p["layouts"]
    Ps, edges_s, springs_s = layout(p, seed, ks)
    Ys_tr, _, Ys_te = runs_of(w, p, seed, ks, q, Ps, edges_s)
    _, mus_s = tank_reference(Ps, edges_s, Ys_tr, Ys_te, b, p)
    tank_s = tuple(mus_s) + (0j,)
    Ys = torch.from_numpy(Ys_tr.transpose(0, 2, 3, 1).copy())
    gs = start(graph(p, springs_s, T, tank_s, start_mu), Ys, fit, b)
    learn(p, gs, Ys, fit, val, folds, b, tried)
    finish(gs, Ys, fit, val, b, tried)
    with torch.no_grad():
        Rv_src = gs.forward(Ys, train_all, b)["Rv"]

    # the target
    P, edges, springs = layout(p, seed, k)
    Ytr, Xte, Yte = runs_of(w, p, seed, k, q, P, edges)
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    exact = float(((xpred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean() / sigma**2)
    clean_t = torch.from_numpy(clean_next.transpose(0, 2, 3, 1).copy())
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    tank = tuple(mus) + (0j,)
    Ytr_t = torch.from_numpy(Ytr.transpose(0, 2, 3, 1).copy())
    Yte_t = torch.from_numpy(Yte.transpose(0, 2, 3, 1).copy())
    nax = sheaf.axes(P, springs)
    true_theta = np.arctan2(nax[:, 1], nax[:, 0])
    over = lambda yhat_test: float(((yhat_test[..., b:-1] - clean_t) ** 2).mean() / sigma**2) / exact
    angle = lambda g: float(np.median(np.degrees(np.abs(pg.wrap(pg.angles(g.params).detach().numpy()
                                                                   - true_theta)))))
    curve = []
    for m in sorted(set(p["curve_runs"]) | {ntr}):
        Yn = Ytr_t[:m]
        Yall = torch.cat([Yn, Yte_t])
        g = scratch(p, graph(p, springs, T, tank, start_mu), Yn, b, tried)
        with torch.no_grad():
            ex_s = over(g.forward(Yall, slice(0, m), b)["yhat"][m:])
        row = {"runs": m, "scratch": {"over_exact": ex_s, "angle_deg": angle(g), "ridge": [g.lam, g.mu]}}
        if m in p["curve_runs"]:
            gt = graph(p, springs, T, tank_s, start_mu)
            gt.lam = 1e-8
            gt.params = pg.granger_init(gt, Yn, slice(0, m), b, np.random.default_rng(0))
            start_angle = angle(gt)
            frozen = lambda prm, gt=gt, Yn=Yn, m=m: pg.energy(Yn, pg.predict_with(gt, Yn, b, Rv_src, prm),
                                                              slice(0, m), b)
            pg.refine(gt, frozen, p["refine_iterations"])
            with torch.no_grad():
                ex_t = over(pg.predict_with(gt, Yall, b, Rv_src)[m:])
            row["transfer"] = {"over_exact": ex_t, "angle_deg": angle(gt), "start_angle_deg": start_angle}
        curve.append(row)
        print(f"  target {k} (source {ks}) q {q:g}, {m} runs: scratch {100 * (ex_s - 1):.3f}%"
              + (f", transfer {100 * (row['transfer']['over_exact'] - 1):.3f}%" if "transfer" in row else ""),
              flush=True)
    ref = next(c for c in curve if c["runs"] == ntr)["scratch"]["over_exact"]
    need = {}
    for arm in ("scratch", "transfer"):
        ok = [c["runs"] for c in curve if arm in c and c["runs"] in p["curve_runs"]
              and c[arm]["over_exact"] - 1 <= p["reach"] * (ref - 1)]
        need[arm] = min(ok) if ok else None
    return {"layout": k, "source": ks, "q": q, "springs": springs, "exact_clean": exact, "curve": curve,
            "scratch_all": ref, "runs_needed": need}, {}


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s4"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows.append(finished((k, q), lambda k=k, q=q: setting(cfg, seed, k, q))[0])
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {f"{arm}/{m}": float(np.median([c[arm]["over_exact"] for r in sel for c in r["curve"]
                                                          if c["runs"] == m and arm in c]))
                           for arm in ("scratch", "transfer") for m in p["curve_runs"]}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s4", run)
