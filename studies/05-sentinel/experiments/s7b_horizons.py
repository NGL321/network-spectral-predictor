"""S7b: the new graph rolled forward. Before the sentinel plans by rolling its model forward (S7), how far ahead does
the model hold, and where the world bends, does a readout linear by default keep its bend many steps ahead?

(a) S0's world, layouts and runs. The graph learned as S0 learns, then run on its own from a tick of each test run:
    teacher-forced up to that tick, then each prediction becomes the next reading (no noise): the model rolled
    forward h ticks. Against the exact Kalman filter's h-step prediction (the true model rolled forward from its
    filtered state), and against the graph's own direct h-step readout (a readout solved for x(t+h) from the same
    features at t, as R2 did): the error variance on the clean tilt h ticks ahead, over the exact filter's.
(b) N1's world of large swings (A4's world, swings of 0.1, 0.3 and 0.5 rod lengths, N1's layouts and runs). Perfect
    edges in G4's design (the true spring pull through two hops), read h ticks ahead (direct readouts) linear, or
    linear by default (G4's readout, its nonlinear block's ridge chosen on held-out runs): does the default readout's
    gain over a linear one grow with the horizon, as N1's trained networks' did (0.60 to 0.72 times the linear
    readout's error variance 16 steps ahead)?
"""

import os

import numpy as np
import torch
from common import finished, main
from g1_memory import data
from g1s_sensitivity import oracle_features
from g4_readout import FORMS, READOUTS, swing_data
from learner import finish, learn, start

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def pick_h(F, target, b, h, fit, val, train, grid, mus=None):
    """`g4_readout.pick` for a readout h ticks ahead: solved on the runs `fit`, its ridges chosen on `val`, solved again
    on `train`. Returns the predictions (index t predicts t + h) and the ridges."""
    linear = None if mus is None else (F.shape[2] - 1) // 4 + 1
    pairs = [(lam, None) for lam in grid] if mus is None else [(lam, mu) for mu in mus for lam in grid]
    G, C = pg.gram(F[fit][..., b:-h], target[fit][..., b + h:], True)
    scores = []
    for lam, mu in pairs:
        R = pg.solve(G, C, lam, mu, linear).expand(F.shape[1], -1, -1)
        yv = torch.einsum("vfd,bvft->bvdt", R, F[val][..., b:-h])
        scores.append(float(((yv - target[val][..., b + h:]) ** 2).mean()))
    lam, mu = pairs[int(np.argmin(scores))]
    R = pg.solve(*pg.gram(F[train][..., b:-h], target[train][..., b + h:], True), lam, mu, linear)
    return torch.einsum("vfd,bvft->bvdt", R.expand(F.shape[1], -1, -1), F), lam, mu


def linear_setting(cfg, seed, k, q):
    """(a): the graph rolled forward in S0's world, against the exact filter and against direct readouts."""
    p = cfg["s7b"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    folds = pg.parts(ntr, p["folds"])
    start_mu, tried = READOUTS["default"]
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    clean = Xte[..., rs.position_index(n)].reshape(Yte.shape)                  # (runs, T, n, 2)
    Xf, _, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ytr, axis=1) * p["ring_scale"], p["ring_decay"])
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
    Yt = Y[train_all]
    g = pg.Graph.make(pg.Spec.build(n, springs, "diff", 2, p["r"], 0), n, 2, T, np.random.default_rng(0),
                      p["reservoir"], tuple(tank.mus) + (0j,), share=p["share"], split=p["split"], hops=2,
                      send="now", mu=start_mu)
    learn(p, start(g, Yt, fit, b), Yt, fit, val, folds, b, tried)
    finish(g, Yt, fit, val, b, tried)
    with torch.no_grad():
        out = g.forward(Y, train_all, b)
        fv, targets, _, _ = g.vertices(Y, train_all, b)
    st = pg.Stepper(g, out)
    H = max(p["horizons"])
    starts = list(range(b, T - H, p["start_every"]))
    res = {h: {"rolled": [], "exact": [], "direct": None} for h in p["horizons"]}
    for t0 in starts:
        roll = st.run(Yte, t0, H)                       # (runs, H, n, 2): index j is the reading at t0 + j
        for h in p["horizons"]:
            truth = clean[:, t0 + h - 1]
            res[h]["rolled"].append(((roll[:, h - 1] - truth) ** 2).mean())
            xh = Xf[:, t0 - 1] @ np.linalg.matrix_power(Phi, h).T          # the true model rolled from x(t0-1|t0-1)
            res[h]["exact"].append(((xh[:, rs.position_index(n)].reshape(truth.shape) - truth) ** 2).mean())
    row = {"layout": k, "q": q, "starts": len(starts), "horizons": {}}
    for h in p["horizons"]:
        yh, lam, mu = pick_h(fv, targets, b, h, fit, val, train_all, pg.FINE_RIDGES, tried)
        pred = yh[test].numpy().reshape(p["test_runs"], 2 * n, T).transpose(0, 2, 1).reshape(p["test_runs"], T, n, 2)
        direct = [((pred[:, t0 - 1] - clean[:, t0 + h - 1]) ** 2).mean() for t0 in starts]
        ex, ro = float(np.mean(res[h]["exact"])) / sigma**2, float(np.mean(res[h]["rolled"])) / sigma**2
        row["horizons"][str(h)] = {"exact": ex, "rolled": ro / ex, "direct": float(np.mean(direct)) / sigma**2 / ex,
                                   "direct_ridge": [lam, mu]}
    print(f"layout {k} q {q:g}: " + ", ".join(f"h {h}: rolled {row['horizons'][str(h)]['rolled']:.3f}, direct "
                                              f"{row['horizons'][str(h)]['direct']:.3f}" for h in p["horizons"]),
          flush=True)
    return row


def swing_setting(cfg, seed, k, amp, wi):
    """(b): perfect edges in N1's large swings, read h ticks ahead, linear or linear by default."""
    p = cfg["s7b"]
    w = config.world_from(cfg)
    b, n, ntr, grid = p["burn"], p["n"], p["train_runs"], pg.FINE_RIDGES
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    lrng = np.random.default_rng([seed, 100 + k])                           # N1's layout stream for its swing worlds
    P = sheaf.layout(n, lrng, p["swing_box"], p["swing_min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    _, Ytr = swing_data(w, P, edges, p, amp, ntr, np.random.default_rng([seed, 100 + k, wi, 0]))
    Xte, Yte = swing_data(w, P, edges, p, amp, p["test_runs"], np.random.default_rng([seed, 100 + k, wi, 1]))
    sigma = p["noise"] * amp
    clean = torch.from_numpy(Xte[..., rs.position_index(n)].reshape(Yte.shape).transpose(0, 2, 3, 1).copy())
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ytr, axis=1) * p["ring_scale"], p["ring_decay"])
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
    row = {"layout": k, "swing": amp, "horizons": {}}
    with torch.no_grad():
        for readout in ("linear", "default"):
            F, target = oracle_features(P, edges, Y, tuple(tank.mus) + (0j,), 2, 1, FORMS[readout])
            for h in p["horizons"]:
                yh, lam, mu = pick_h(F, target, b, h, fit, val, train_all, grid, READOUTS[readout][1])
                pred = yh.reshape(Y.shape)[test][..., b:-h]
                err = float(((pred - clean[..., b + h:]) ** 2).mean() / sigma**2)
                row["horizons"].setdefault(str(h), {})[readout] = {"error": err, "ridge": [lam, mu]}
            del F, target
    for h in p["horizons"]:
        d = row["horizons"][str(h)]
        d["default_over_linear"] = d["default"]["error"] / d["linear"]["error"]
    print(f"swing {amp:g} layout {k}: default / linear " + ", ".join(
        f"h {h}: {row['horizons'][str(h)]['default_over_linear']:.3f}" for h in p["horizons"]), flush=True)
    return row


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s7b"]
    rows, swings = [], []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows.append(finished((k, q), lambda k=k, q=q: (linear_setting(cfg, seed, k, q), {}))[0])
    for amp, wi in zip(p["swing_amplitudes"], p["swing_world_index"]):
        for k in range(p["swing_layouts"]):
            swings.append(finished((f"swing{amp:g}", k), lambda k=k, amp=amp, wi=wi:
                                   (swing_setting(cfg, seed, k, amp, wi), {}))[0])
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {str(h): {m: float(np.median([r["horizons"][str(h)][m] for r in sel]))
                                    for m in ("rolled", "direct")} for h in p["horizons"]}
    for amp in p["swing_amplitudes"]:
        sel = [r for r in swings if r["swing"] == amp]
        summary[f"swing_{amp:g}"] = {str(h): float(np.median([r["horizons"][str(h)]["default_over_linear"]
                                                              for r in sel])) for h in p["horizons"]}
    return {"rows": rows, "swings": swings, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s7b", run)
