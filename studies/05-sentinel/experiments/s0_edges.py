"""S0: closing the gap G4 left. What do learned difference edges lack: data, or the optimizer's resolution? And which
springs' errors cost the most? On G4's layouts, runs and graph (the same named random streams).

G4's best learned graph (difference edges along the springs, split vertices, the state alone, two hops, a readout
linear by default) leaves 1.0% (main level) and 4.7% (quietest) more error variance than the exact Kalman filter over
nine layouts; along the true axes the same graph leaves 0.65% and 4.3%. Its edges sit 0.015-0.05 degrees off their
springs, yet that costs 1.5 times at the main level, and the median angle explains little of it across layouts.

A difference edge in the plane has one free number, its angle. G4 learns the angles with 60 Adam steps on the
vertices' energy on 4 held-out training runs (readouts solved on the other 16). Two things could keep it off:

  data        4 runs fix the angles only so well: the held-out optimum sits off the true axes by sampling error
  resolution  Adam at a fixed step of 0.003 moves an angle by ~0.2 degrees a step, more than the errors that matter

Arms, every one from G4's closed-form start (`arms` in the config):
  adam              G4's learning, reproduced: 60 Adam steps on the last 4 runs' energy
  adam_refine       then L-BFGS over the angles on the same energy (resolution, same data)
  crossfit          60 Adam steps on the energy cross-fitted over all 20 training runs (5 parts of 4, each held out
                    once with the readouts solved on the other 16): five times the data
  crossfit_refine   then L-BFGS on the cross-fitted energy
  true              the true axes
Every arm's final readouts are chosen and solved as G4's were, so the arms differ only in their angles.

Diagnostics:
  - each training objective at the learned angles and at the true axes: below the truth means the edges fit their
    held-out runs better than the truth does (sampling error); above means the optimizer stopped short
  - what each spring's error costs: the gradient and curvature of the test error (over the exact filter's) in each
    spring's angle at the true axes, with the readouts re-solved at every point and their ridges held at the true
    axes' choice, by central differences; the cost of an arm's errors predicted from them, spring by spring, against
    its actual cost on the same footing
"""

import copy
import os
import time

import numpy as np
import torch
from common import main
from g1_memory import data, tank_reference
from g4_readout import READOUTS

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def setting(cfg, seed, k, q):
    p = cfg["s0"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr, grid = p["train_runs"], pg.FINE_RIDGES
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    folds = pg.parts(ntr, p["folds"])
    lrng = np.random.default_rng([seed, k])                                 # R1's layout stream
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)                                             # R1's stream for this level
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    exact = float(((xpred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean() / sigma**2)
    ref, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    tank_mus = tuple(mus) + (0j,)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())     # (runs, n, 2, T)
    Yt = Y[train_all]
    clean_t = torch.from_numpy(clean_next.transpose(0, 2, 3, 1).copy())              # (runs, n, 2, T')
    over = lambda yhat: float(((yhat[test][..., b:-1] - clean_t) ** 2).mean() / sigma**2) / exact
    start_mu, tried = READOUTS["default"]

    spec = pg.Spec.build(n, springs, "diff", 2, p["r"], 0)
    nax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    true_theta = torch.from_numpy(np.arctan2(nax[:, 1], nax[:, 0]))
    grng = np.random.default_rng([seed, k, i, 100 + p["g1_variants"].index("tied")])  # G3's stream for tied edges
    g0 = pg.Graph.make(spec, n, 2, T, grng, p["reservoir"], tank_mus, share=p["share"], split=p["split"], hops=2,
                       send="now", mu=start_mu)
    g0.lam = 1e-8
    t0 = time.time()
    g0.params = pg.granger_init(g0, Yt, fit, b, grng)
    start_params, start_seconds = g0.params, time.time() - t0
    holdout = lambda g: (lambda prm: pg.energy(Yt, g.forward(Yt, fit, b, prm, stride=p["stride"])["yhat"], val, b))
    crossed = lambda g: (lambda prm: pg.crossfit_energy(g, Yt, folds, b, prm, p["stride"]))

    graphs, info = {}, {}
    for arm in p["arms"]:
        t0 = time.time()
        if arm == "true":
            g = copy.copy(g0)
            g.params = pg.at_angles(start_params, true_theta)
            out = {}
        elif arm in ("adam", "crossfit"):
            g = copy.copy(g0)
            g.params, g.lam, g.mu = start_params, 1e-8, start_mu
            if arm == "adam":
                out = pg.train(g, Yt, fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"], mus=tried)
            else:
                out = pg.train_crossfit(g, Yt, folds, b, p["adam_steps"], p["learning_rate"], p["stride"], mus=tried)
        else:                                       # a refinement starts where its Adam arm ended, ridges and all
            src = graphs[arm.removesuffix("_refine")]
            g = copy.copy(src)
            out = pg.refine(g, (holdout if arm == "adam_refine" else crossed)(g), p["refine_iterations"])
        objective = holdout if arm.startswith("adam") else crossed
        with torch.no_grad():                       # the arm's own training objective, at its angles and at the truth
            trained = {"learned": float(objective(g)(g.params)),
                       "true": float(objective(g)(pg.at_angles(start_params, true_theta)))} if arm != "true" else {}
        graphs[arm] = g
        final = copy.copy(g)                        # every arm's final readouts chosen and solved as G4's were
        pg.select_ridge(final, Yt, fit, val, b, grid, tried)
        with torch.no_grad():
            yhat = final.forward(Y, train_all, b)["yhat"]
        theta = pg.angles(final.params).detach().numpy()
        off = np.degrees(pg.wrap(theta - true_theta.numpy()))
        spent = time.time() - t0 + {"true": 0.0, "adam": start_seconds, "crossfit": start_seconds}.get(
            arm, info.get(arm.removesuffix("_refine"), {}).get("seconds", 0.0))      # a refinement includes its Adam arm
        info[arm] = {"over_exact": over(yhat), "seconds": spent,
                     "ridge": [final.lam, final.mu], "angle_deg": off.tolist(),
                     "median_angle_deg": float(np.median(np.abs(off))), "max_angle_deg": float(np.max(np.abs(off))),
                     "objective": trained, "curve": out.get("curve", []),
                     "evaluations": out.get("evaluations", len(out.get("curve", [])))}

    # What each spring's error costs: the test error (over the exact filter's) as a function of the angles, readouts
    # re-solved on all training runs at every point, ridges held at the true axes' choice.
    ref_g = copy.copy(graphs["true"])
    pg.select_ridge(ref_g, Yt, fit, val, b, grid, tried)

    def cost(theta):
        with torch.no_grad():
            return over(ref_g.forward(Y, train_all, b, pg.at_angles(start_params, theta))["yhat"])

    h, m = p["hessian_step"], spec.m
    c0 = cost(true_theta)
    plus, minus = np.empty(m), np.empty(m)
    for j in range(m):
        e = torch.zeros(m, dtype=true_theta.dtype)
        e[j] = h
        plus[j], minus[j] = cost(true_theta + e), cost(true_theta - e)
    slope, curvature = (plus - minus) / (2 * h), (plus - 2 * c0 + minus) / h**2
    for arm in p["arms"]:
        if arm == "true":
            continue
        d = pg.wrap(pg.angles(graphs[arm].params).detach().numpy() - true_theta.numpy())
        per_spring = slope * d + 0.5 * curvature * d**2
        info[arm]["cost"] = {"actual": cost(true_theta + torch.from_numpy(d)) - c0,
                             "predicted": float(per_spring.sum()), "per_spring": per_spring.tolist()}
    row = {"layout": k, "q": q, "springs": springs, "exact_clean": exact, "arms": info,
           "part1": float(((ref["tank_shared2"] - clean_next) ** 2).mean() / sigma**2) / exact,
           "sensitivity": {"at_truth": c0, "slope": slope.tolist(), "curvature": curvature.tolist()}}
    arrays = {f"theta/{arm}/{k}/{q}": pg.angles(graphs[arm].params).detach().numpy() for arm in p["arms"]}
    show = ["part1"] + list(p["arms"])
    vals = {"part1": row["part1"], **{a: info[a]["over_exact"] for a in p["arms"]}}
    print(f"layout {k} q {q:g}: " + ", ".join(f"{a} {100 * (vals[a] - 1):.3f}%" for a in show)
          + " | median angle " + ", ".join(f"{a} {info[a]['median_angle_deg']:.4f}" for a in p["arms"] if a != "true"),
          flush=True)
    return row, arrays


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s0"]
    rows, arrays = [], {}
    for k in range(p["layouts"]):                       # one setting at a time: learning needs ~3.4 GB
        for q in p["levels"]:
            row, arr = setting(cfg, seed, k, q)
            rows.append(row)
            arrays.update(arr)
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {a: float(np.median([r["arms"][a]["over_exact"] for r in sel])) for a in p["arms"]}
        summary[str(q)]["part1"] = float(np.median([r["part1"] for r in sel]))
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, arrays


if __name__ == "__main__":
    main("s0", run)
