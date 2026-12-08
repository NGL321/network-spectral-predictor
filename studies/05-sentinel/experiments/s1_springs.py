"""S1: finding the springs among all pairs. On S0's layouts, runs and graph (the same named random streams).

Until now every graph was given the springs. Here it is given every pair of bodies (15 for 6 bodies, 8 of them
springs) and must find which ones are springs. Three ways to rank the pairs:

  closed      the closed-form start's joint least squares (`nsp.pgraph.granger_blocks`), fitted over every pair at
              once: each pair's block strength, how strongly one body's next reading depends on the other's
              difference to it, conditioned on everything else (Granger's question, asked of all pairs together)
  gated       difference edges on every pair, each with a gate, learned together by gradient of the vertices'
              energy plus a penalty on the sum of the gates (`nsp.pgraph.train_gated`): whole edges pushed shut
              unless their messages pay for them. Angles from the closed-form start, gates from its strengths.
  gated_pos   (optional: `rankings`) the same, with every edge's axis drawn from learned positions of the bodies
              (9 numbers for 15 axes): the path-independence idea in this world's form. With 8 springs on 6 bodies the
              positions constrain only the pairs that are not springs, so it is left out of the main runs.
  lagged      (S1's addendum, `s1l_lagged.py`) a time-symmetric fit of every tilt at once: x(t + L) + x(t - L)
              from x(t), which in a world of undamped linear oscillators is exactly 2 cos(sqrt(K) L dt) x(t), K the
              stiffnesses (`lagged_stiffness`); a pair's 2 x 2 block of K is its spring's pull (rank one along its
              axis), zero for a pair that is not a spring. Each pair's strength is its block's top singular value,
              its angle the block's axis.

Each ranking then chooses how many pairs to keep: for k = 0 .. 15, the top k pairs as difference edges (at the
ranking's angles, readouts re-solved) scored by the energy S0's learner trains on; the best k is kept, and the graph
on those pairs is learned from its closed-form start as S0 learns the true springs (`known`). Scores: AUROC of each
ranking (springs against the rest), the pairs kept against the springs, and the kept graph's excess over the exact
Kalman filter against the known springs' graph.
"""

import copy
import os
import time

import numpy as np
import torch
from common import finished, main
from g1_memory import data, tank_reference
from g4_readout import READOUTS
from learner import choose_ridge, energy_of, finish, learn, start

from nsp import config, metrics, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def graph_on(p, n, T, pairs, tank_mus, mu):
    """G4's graph on the given pairs (difference edges), or the vertices alone if there are none."""
    spec = pg.Spec.build(n, pairs, "diff", 2, p["r"], 0) if pairs else None
    return pg.Graph.make(spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                         split=p["split"], hops=2, send="now", mu=mu)


def positions_from(angles, strengths, n, pairs, steps, rng):
    """Positions whose pair axes agree with given angles, weighted by the pairs' strengths (sin^2 of the misfit: an
    axis and its reverse agree). A start for the positional edges."""
    Q = torch.tensor(rng.normal(0.0, 1.0, (n, 2)), requires_grad=True)
    a, b = torch.tensor([u for u, _ in pairs]), torch.tensor([v for _, v in pairs])
    target, wt = torch.as_tensor(angles), torch.as_tensor(strengths / strengths.max()) ** 2
    opt = torch.optim.Adam([Q], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        d = Q[b] - Q[a]
        loss = (wt * torch.sin(torch.atan2(d[:, 1], d[:, 0]) - target) ** 2).sum()
        loss.backward()
        opt.step()
    return Q.detach()


def lagged_stiffness(Y: np.ndarray, lag: int, dt: float) -> np.ndarray:
    """K from the readings Y (runs, T, channels): the least-squares map M from x(t) to x(t + lag) + x(t - lag),
    symmetrised, then K = (arccos(M / 2) / (lag dt))^2 through M's eigenvectors. In a world of undamped linear
    oscillators M = 2 cos(sqrt(K) lag dt) exactly, and the regression is far better conditioned than one tick's: the
    springs move the sum by about (lag dt)^2 times their stiffness, against one tick's dt^2 (lag^2 = 64 times more)."""
    c = Y.shape[2]
    X = Y[:, lag:-lag].reshape(-1, c)
    Z = (Y[:, 2 * lag:] + Y[:, :-2 * lag]).reshape(-1, c)
    M = np.linalg.lstsq(X, Z, rcond=None)[0].T
    ev, V = np.linalg.eigh(0.5 * (M + M.T))
    omega = np.arccos(np.clip(ev / 2.0, -1.0, 1.0)) / (lag * dt)
    return V @ np.diag(omega**2) @ V.T


def lagged_ranking(Y: np.ndarray, pairs, lag: int, dt: float):
    """Every pair's strength (its block of K's top singular value) and angle (the axis of minus its block), from
    `lagged_stiffness`. Y (runs, T, n, 2)."""
    K = lagged_stiffness(Y.reshape(Y.shape[0], Y.shape[1], -1), lag, dt)
    strength, angle = [], []
    for a, b in pairs:
        blk = K[2 * a:2 * a + 2, 2 * b:2 * b + 2]
        _, V = np.linalg.eigh(-0.5 * (blk + blk.T))                # a spring's block is -kappa n n^T
        strength.append(float(np.linalg.svd(blk, compute_uv=False)[0]))
        angle.append(float(np.arctan2(V[1, -1], V[0, -1])))
    return np.array(strength), np.array(angle)


def axis_angles(Q, ends):
    d = Q[torch.as_tensor(ends[:, 1])] - Q[torch.as_tensor(ends[:, 0])]
    return torch.atan2(d[:, 1], d[:, 0])


def setting(cfg, seed, k, q):
    p = cfg["s1"]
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
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    exact = float(((xpred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean() / sigma**2)
    ref, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    tank_mus = tuple(mus) + (0j,)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
    Yt = Y[train_all]
    clean_t = torch.from_numpy(clean_next.transpose(0, 2, 3, 1).copy())
    over = lambda yhat: float(((yhat[test][..., b:-1] - clean_t) ** 2).mean() / sigma**2) / exact
    start_mu, tried = READOUTS["default"]
    allpairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    labels = np.array([pr in set(springs) for pr in allpairs])

    finals = {}                                     # every distinct set of pairs learned once, from its own start

    def final(pairs):
        key = tuple(sorted(pairs))
        if key not in finals:
            t0 = time.time()
            g = start(graph_on(p, n, T, list(key), tank_mus, start_mu), Yt, fit, b)
            learn(p, g, Yt, fit, val, folds, b, tried)
            finish(g, Yt, fit, val, b, tried)
            with torch.no_grad():
                finals[key] = {"over_exact": over(g.forward(Y, train_all, b)["yhat"]), "seconds": time.time() - t0}
        return finals[key]

    def keep(order, angles):
        """For k = 0 .. 15: the top k pairs at the ranking's angles, readouts re-solved, scored by the energy the
        learner trains on. Returns the best k and every k's energy."""
        scores = []
        for kk in range(len(order) + 1):
            pairs = [allpairs[j] for j in order[:kk]]
            g = graph_on(p, n, T, pairs, tank_mus, start_mu)
            if g.spec is not None:
                th = torch.as_tensor(np.asarray(angles)[order[:kk]])
                g.params = pg.at_angles(g.params, th)
            obj = energy_of(p, g, Yt, fit, val, folds, b)
            choose_ridge(p, g, Yt, fit, val, folds, b, pg.RIDGES, tried)
            with torch.no_grad():
                scores.append(float(obj(g.params)))
        return int(np.argmin(scores)), scores

    info = {}
    known = final(springs)
    info["known"] = {**known}

    # the closed-form ranking (gated learning starts from it)
    rankings = {}
    if {"closed", "gated", "gated_pos"} & set(p["rankings"]):
        t0 = time.time()
        gall = graph_on(p, n, T, allpairs, tank_mus, start_mu)
        gall.lam = 1e-8
        M = pg.granger_blocks(gall, Yt, fit, b)
        strengths = pg.block_strengths(gall.spec, M)
        start_all = pg.granger_init(gall, Yt, fit, b, np.random.default_rng(0), blocks=M)
        start_angles = pg.angles(start_all).numpy()
        rankings["closed"] = (strengths, start_angles, time.time() - t0)

    # the time-symmetric fit (S1's addendum)
    if "lagged" in p["rankings"]:
        t0 = time.time()
        strength, angle = lagged_ranking(Ytr[fit], allpairs, p["lag"], w.dt)
        rankings["lagged"] = (strength, angle, time.time() - t0)

    # gated learning, free angles (and, if asked for, positional axes)
    for arm in [a for a in p["rankings"] if a in ("gated", "gated_pos")]:
        t1 = time.time()
        g = copy.copy(gall)
        g.params, g.lam, g.mu = start_all, 1e-8, start_mu
        choose_ridge(p, g, Yt, fit, val, folds, b, pg.RIDGES, tried)
        obj = energy_of(p, g, Yt, fit, val, folds, b)
        maps = None
        if arm == "gated_pos":
            Q0 = positions_from(start_angles, strengths, n, allpairs, p["position_steps"], np.random.default_rng(1))
            maps = ([Q0], lambda lv, base=start_all: pg.at_angles(base, axis_angles(lv[0], gall.spec.ends)))
        out = pg.train_gated(g, obj, strengths / strengths.max(), p["adam_steps"], p["learning_rate"],
                             p["gate_lr"], p["l1"], maps)
        rankings[arm] = (out["gates"], pg.angles(g.params).detach().numpy(), time.time() - t1)

    nax = sheaf.axes(P, allpairs)
    true_angles = np.arctan2(nax[:, 1], nax[:, 0])
    for arm, (score, angles, seconds) in [(a, rankings[a]) for a in p["rankings"]]:
        order = np.argsort(-np.asarray(score), kind="stable")
        kbest, energies = keep(order, angles)
        chosen = sorted(allpairs[j] for j in order[:kbest])
        res = final(chosen)
        hit = np.array([pr in set(springs) for pr in chosen], bool)
        off = np.degrees(np.abs(pg.wrap(np.asarray(angles) - true_angles)))[labels]
        info[arm] = {"auroc": metrics.auroc(list(np.asarray(score, float)), list(labels)),
                     "score": [float(x) for x in score], "kept": [list(pr) for pr in chosen], "k": kbest,
                     "true_kept": int(hit.sum()), "false_kept": int((~hit).sum()),
                     "springs_missed": int(labels.sum() - hit.sum()), "exact_graph": chosen == sorted(springs),
                     "energies": energies, "over_exact": res["over_exact"],
                     "ratio_to_known": (res["over_exact"] - 1) / (known["over_exact"] - 1),
                     "spring_angle_median_deg": float(np.median(off)), "seconds": seconds + res["seconds"]}
    row = {"layout": k, "q": q, "springs": springs, "pairs": allpairs, "exact_clean": exact, "arms": info,
           "part1": float(((ref["tank_shared2"] - clean_next) ** 2).mean() / sigma**2) / exact}
    print(f"layout {k} q {q:g}: known {100 * (known['over_exact'] - 1):.3f}% | " + "; ".join(
        f"{a} AUROC {info[a]['auroc']:.3f}, kept {info[a]['true_kept']}+{info[a]['false_kept']} of 8, "
        f"{100 * (info[a]['over_exact'] - 1):.3f}%" for a in p["rankings"]), flush=True)
    return row, {}


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s1"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            row, _ = finished((k, q), lambda k=k, q=q: setting(cfg, seed, k, q))
            rows.append(row)
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {a: {"auroc": float(np.median([r["arms"][a]["auroc"] for r in sel])),
                               "exact_graphs": int(sum(r["arms"][a]["exact_graph"] for r in sel)),
                               "ratio_to_known": float(np.median([r["arms"][a]["ratio_to_known"] for r in sel]))}
                           for a in p["rankings"]}
        summary[str(q)]["known"] = float(np.median([r["arms"]["known"]["over_exact"] for r in sel]))
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s1", run)
