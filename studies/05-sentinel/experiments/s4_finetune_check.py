"""S4a, an inspection after the run: is the carried readout's floor its own, and does learning on from it lift it?

S4a's transfer holds the source's readout fixed and learns only the target's angles, so with more of the target's
runs it can only approach the floor that readout allows. This check rebuilds S4a's settings (the same named random
streams, so its frozen transfer reproduces the saved one) and adds one learner beside it:

  fine-tuned   the frozen transfer's angles, then the target's readout solved on its n runs with a ridge that pulls
               it toward the carried readout rather than toward zero,

                   R = argmin_R  sum ||y(t+1) - R^T f(t)||^2  +  lam' ||R - R_src||^2,

               lam' = lam times the linear block's mean power, as `nsp.pgraph.ridge` scales it; lam from a grid by
               cross-fitting over the n runs (each part of them held out in turn), lam = inf being the frozen readout

With few runs the cross-fit keeps it near the carried readout; with many it can move toward the target's own. Not a
registered stage: a check on whether the carried readout limits transfer, and so whether S8's transfer should learn
on from it.

    python experiments/s4_finetune_check.py                      # the main level's nine settings
    python experiments/s4_finetune_check.py 0 1 1e-7             # seed, layout, level (repeatable)
"""

import json
import math
import sys
import time

import numpy as np
import torch
from common import CONFIGS
from g1_memory import tank_reference
from g4_readout import READOUTS
from learner import finish, learn, start
from s4_transfer import graph, layout, runs_of

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs

LAMS = [10.0 ** e for e in range(-4, 5)] + [math.inf]


def solve_toward(gt, Yn, runs, b, R0, lam):
    """The vertices' shared readout solved on `runs` with its departure from R0 penalised (lam = inf: R0 itself)."""
    if math.isinf(lam):
        return R0
    fv, targets, rows, _ = gt.vertices(Yn, runs, b, gt.params)
    F_, Y_ = fv[runs][..., rows], targets[runs][..., rows + 1]
    G, C = pg.gram(F_, Y_, gt.share)
    return R0 + pg.solve(G, C - G @ R0, lam, lam, gt.linear(F_))


def finetune(gt, Yn, b, R0):
    """lam by cross-fitting over the n runs (as many parts as divide n, up to five; none with one run)."""
    m = Yn.shape[0]
    if m == 1:
        return R0, math.inf, {}
    folds = pg.parts(m, max(d for d in range(2, min(m, 5) + 1) if m % d == 0))
    score = {}
    for lam in LAMS:
        e = 0.0
        for held in folds:
            keep = np.setdiff1d(np.arange(m), held)
            R = solve_toward(gt, Yn, keep, b, R0, lam)
            with torch.no_grad():
                e += float(pg.energy(Yn, pg.predict_with(gt, Yn, b, R), held, b)) * len(held)
        score[lam] = e / m
    lam = min(score, key=score.get)
    return solve_toward(gt, Yn, np.arange(m), b, R0, lam), lam, score


def check(cfg, seed, k, q, saved):
    p = cfg["s4"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    folds = pg.parts(ntr, p["folds"])
    start_mu, tried = READOUTS["default"]
    ks = (k + 1) % p["layouts"]                                     # the source, as S4a learns it
    Ps, edges_s, springs_s = layout(p, seed, ks)
    Ys_tr, _, Ys_te = runs_of(w, p, seed, ks, q, Ps, edges_s)
    _, mus_s = tank_reference(Ps, edges_s, Ys_tr, Ys_te, b, p)
    tank_s = tuple(mus_s) + (0j,)
    Ys = torch.from_numpy(Ys_tr.transpose(0, 2, 3, 1).copy())
    gs = start(graph(p, springs_s, T, tank_s, start_mu), Ys, fit, b)
    learn(p, gs, Ys, fit, val, folds, b, tried)
    finish(gs, Ys, fit, val, b, tried)
    with torch.no_grad():
        Rv_src = gs.forward(Ys, slice(0, ntr), b)["Rv"]
    R0 = Rv_src[:1]

    P, edges, springs = layout(p, seed, k)                          # the target
    Ytr, Xte, Yte = runs_of(w, p, seed, k, q, P, edges)
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    exact = float(((xpred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean() / sigma**2)
    clean_t = torch.from_numpy(clean_next.transpose(0, 2, 3, 1).copy())
    Ytr_t = torch.from_numpy(Ytr.transpose(0, 2, 3, 1).copy())
    Yte_t = torch.from_numpy(Yte.transpose(0, 2, 3, 1).copy())
    over = lambda yhat_test: float(((yhat_test[..., b:-1] - clean_t) ** 2).mean() / sigma**2) / exact
    out = []
    for m in p["curve_runs"]:
        Yn = Ytr_t[:m]
        Yall = torch.cat([Yn, Yte_t])
        gt = graph(p, springs, T, tank_s, start_mu)
        gt.lam = 1e-8
        gt.params = pg.granger_init(gt, Yn, slice(0, m), b, np.random.default_rng(0))
        frozen = lambda prm, gt=gt, Yn=Yn, m=m: pg.energy(Yn, pg.predict_with(gt, Yn, b, Rv_src, prm), slice(0, m), b)
        pg.refine(gt, frozen, p["refine_iterations"])
        with torch.no_grad():
            ex_t = over(pg.predict_with(gt, Yall, b, Rv_src)[m:])
        R, lam, _ = finetune(gt, Yn, b, R0)
        with torch.no_grad():
            ex_f = over(pg.predict_with(gt, Yall, b, R)[m:])
        was = next((c["transfer"]["over_exact"] for c in saved["curve"] if c["runs"] == m), float("nan")) if saved else float("nan")
        sc = next((c["scratch"]["over_exact"] for c in saved["curve"] if c["runs"] == m), float("nan")) if saved else float("nan")
        out.append({"runs": m, "frozen": ex_t, "frozen_saved": was, "fine_tuned": ex_f, "lam": lam, "scratch_saved": sc})
        print(f"  seed {seed} target {k} (source {ks}) q {q:g}, {m} runs: frozen {100 * (ex_t - 1):.3f}% (saved "
              f"{100 * (was - 1):.3f}%), fine-tuned {100 * (ex_f - 1):.3f}% (lam {lam:g}), scratch {100 * (sc - 1):.3f}%",
              flush=True)
    return out


def main():
    cfg = config.load(str(CONFIGS / "s4.toml"))
    torch.set_num_threads(1)
    args = sys.argv[1:]
    todo = ([(int(args[i]), int(args[i + 1]), float(args[i + 2])) for i in range(0, len(args), 3)] if args else
            [(s, k, cfg["s4"]["main_q"]) for s in cfg["run"]["seeds"] for k in range(cfg["s4"]["layouts"])])
    results = {}
    for seed, k, q in todo:
        f = CONFIGS.parent / "results" / "s4" / f"seed-{seed}" / "metrics.json"
        saved = None
        if f.exists():
            with open(f) as fh:
                saved = next((r for r in json.load(fh)["rows"] if r["layout"] == k and float(r["q"]) == q), None)
        t0 = time.time()
        results[f"{seed} {k} {q:g}"] = {"curve": check(cfg, seed, k, q, saved),
                                        "scratch_all": saved["scratch_all"] if saved else None}
        print(f"  [{time.time() - t0:.0f} s]", flush=True)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
