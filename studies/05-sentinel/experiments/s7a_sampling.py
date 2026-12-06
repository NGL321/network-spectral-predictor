"""S7a: the new graph as a sampler. Before the sentinel plans by rolling its model forward (S7), does that model run
like the world? G2's test, now with G4's graph learned as S0 learns. On S0's world, layouts and runs.

The graph (difference edges along the springs, split vertices, the state alone, two hops, a readout linear by default)
is learned by S0's learner (`learner`) and used two ways, as G2 used G1's graph:

  one step     its prediction as the mean of a Gaussian whose covariance is its own one-step error covariance on the
               training runs (all 2n tilts jointly), against the exact Kalman filter's predictive distribution: the
               negative log-likelihood of the next reading, and how often it falls in the central 90% interval
  free running from the end of the burn, it runs on its own for the rest of the run, its prediction plus noise becoming
               the next reading: noise at the senses (a draw from that covariance), or mostly in the vertices'
               reservoirs (the senses keep only their own white noise; Gaussian noise on every vertex reservoir unit
               supplies the rest, scaled so that, teacher-forced, it adds that much variance). Its runs against the
               real test runs: variance, spectrum, and how strongly each spring's two ends move together.

Samplers: the graph (sense noise; reservoir noise); its vertices alone (sense noise); Part 1's best readout stepped in
closed loop; the true model from the exact filter's state, whose distance from the real runs is the sampling noise.
"""

import os

import numpy as np
import torch
from common import finished, main
from g1_memory import data
from g2_sampling import (
    TankStepper,
    compare,
    gaussian_scores,
    kalman_predictive,
    statistics,
)
from g4_readout import READOUTS
from learner import finish, learn, start

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def setting(cfg, seed, k, q):
    p = cfg["s7a"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr, H = p["train_runs"], p["steps"] - p["burn"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    folds = pg.parts(ntr, p["folds"])
    start_mu, tried = READOUTS["default"]
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    axes = sheaf.axes(P, springs)
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    _, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    nrng = np.random.default_rng([seed, k, i, 200])                         # the samplers' noise, G2's stream
    row = {"layout": k, "q": q, "one_step": {}, "free_run": {}}

    # the exact filter: its predictive distribution, and the best possible sampler
    Xf, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    S = kalman_predictive(Phi, q, sigma**2, P0, T)
    err = Yte[:, b + 1:].reshape(len(Yte), -1, 2 * n) - xpred[:, b:-1]
    row["one_step"]["exact"] = dict(zip(("nll", "coverage"), gaussian_scores(err, S[b:-1])))
    x0 = Xf[:, b - 1] @ Phi.T
    X = rs.simulate_noisy(Phi, x0, H - 1, q, nrng)
    gen = {"true_model": X[..., rs.position_index(n)].reshape(len(Yte), H, n, 2)
           + nrng.normal(0.0, sigma, (len(Yte), H, n, 2))}

    # Part 1's best readout as a sampler
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ytr, axis=1) * p["ring_scale"], p["ring_decay"])
    R = rs.spring_frames(P, edges)
    Lf = rs.laplacian_in_frames(sheaf.sheaf_laplacian(P, edges), R)
    Ftr = tank.run(rs.to_frames(Ytr, R), axis=1)
    w2 = rs.fit_shared(Ftr[:, b:-1], rs.to_frames(Ytr, R)[:, b + 1:], Lf, 2)
    res_tr = (Ytr[:, b + 1:] - rs.from_frames(rs.predict_shared(Ftr[:, b:-1], Lf, w2, 2), R)).reshape(-1, 2 * n)
    Sig = np.cov(res_tr.T)
    Fte = tank.run(rs.to_frames(Yte, R), axis=1)
    err = (Yte[:, b + 1:] - rs.from_frames(rs.predict_shared(Fte[:, b:-1], Lf, w2, 2), R)).reshape(len(Yte), -1, 2 * n)
    row["one_step"]["part1"] = dict(zip(("nll", "coverage"), gaussian_scores(err, Sig)))
    gen["part1"] = TankStepper(tank, R, Lf, w2).run(Yte, b, H, nrng, Sig)

    # the graph, and its vertices alone, learned as S0 learns
    tank_mus = tuple(tank.mus) + (0j,)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
    Yt = Y[train_all]
    for name, pairs in (("graph", springs), ("vertices", None)):
        spec = pg.Spec.build(n, pairs, "diff", 2, p["r"], 0) if pairs else None
        g = pg.Graph.make(spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                          split=p["split"], hops=2, send="now", mu=start_mu)
        learn(p, start(g, Yt, fit, b), Yt, fit, val, folds, b, tried)
        finish(g, Yt, fit, val, b, tried)
        with torch.no_grad():
            out = g.forward(Y, train_all, b)
        yhat = out["yhat"].numpy().transpose(0, 3, 1, 2)                    # (runs, T, n, 2), index t predicts t + 1
        res_tr = (Ytr[:, b + 1:] - yhat[train_all][:, b:-1]).reshape(-1, 2 * n)
        Sig = np.cov(res_tr.T)
        err = (Yte[:, b + 1:] - yhat[test][:, b:-1]).reshape(len(Yte), -1, 2 * n)
        row["one_step"][name] = dict(zip(("nll", "coverage"), gaussian_scores(err, Sig)))
        st = pg.Stepper(g, out)
        gen[f"{name}_sense"] = st.run(Yte, b, H, nrng, sense_cov=Sig)
        if name == "graph":
            # reservoir noise: the senses keep their own white noise, the reservoirs supply the rest of Sig. Its
            # effect is measured once (teacher-forced, training runs), then the noise is rescaled (G2's method).
            rest = max(np.trace(Sig) / (2 * n) - sigma**2, 0.05 * sigma**2)
            s0 = p["calibration_scale"]
            st.reset(ntr)
            plain = np.stack([st.step(Ytr[:, t]) for t in range(T - 1)], 1)
            st.reset(ntr)
            noisy = np.stack([st.step(Ytr[:, t], nrng.normal(0.0, s0, st.cv.shape)) for t in range(T - 1)], 1)
            added = (noisy[:, b:] - plain[:, b:]).var(axis=(0, 1)).mean()
            scale = s0 * np.sqrt(rest / added)
            row["reservoir_noise_scale"], row["reservoir_share"] = float(scale), float(rest / (np.trace(Sig) / (2 * n)))
            gen["graph_reservoir"] = st.run(Yte, b, H, nrng, sense_cov=sigma**2 * np.eye(2 * n), reservoir_scale=scale)
    real = statistics(Yte[:, b:], springs, axes, p["band"], p["segment"])
    row["free_run"] = {m: compare(statistics(v, springs, axes, p["band"], p["segment"]), real) for m, v in gen.items()}
    for m in row["one_step"]:
        row["one_step"][m]["excess_nll"] = row["one_step"][m]["nll"] - row["one_step"]["exact"]["nll"]
    print(f"layout {k} q {q:g}: excess nll " + ", ".join(f"{m} {v['excess_nll']:+.4f}" for m, v in
                                                         row["one_step"].items())
          + " | spectrum distance " + ", ".join(f"{m} {v['spectrum_distance']:.3f}" for m, v in
                                                row["free_run"].items()), flush=True)
    arrays = {}
    if k == 0 and q == p["main_q"]:
        arrays["example/real"] = Yte[0, b:, 0, 0]
        arrays["psd/freqs"], arrays["psd/real"] = real["freqs"], real["psd"]
        for m, v in gen.items():
            arrays[f"example/{m}"] = v[0, :, 0, 0]
            arrays[f"psd/{m}"] = statistics(v, springs, axes, p["band"], p["segment"])["psd"]
    return row, arrays


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s7a"]
    rows, arrays = [], {}
    for k in range(p["layouts"]):
        for q in p["levels"]:
            row, arr = finished((k, q), lambda k=k, q=q: setting(cfg, seed, k, q))
            rows.append(row)
            arrays.update(arr)
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {
            "excess_nll": {m: float(np.median([r["one_step"][m]["excess_nll"] for r in sel])) for m in sel[0]["one_step"]},
            "coverage": {m: float(np.median([r["one_step"][m]["coverage"] for r in sel])) for m in sel[0]["one_step"]},
            "free_run": {m: {s: float(np.median([r["free_run"][m][s] for r in sel])) for s in sel[0]["free_run"][m]}
                         for m in sel[0]["free_run"]}}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, arrays


if __name__ == "__main__":
    main("s7a", run)
