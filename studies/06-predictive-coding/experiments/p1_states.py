"""P1: the states run themselves. Told its structure and readouts, can the graph infer a body it never senses by
relaxing its own energy, as its Kalman filter does in closed form?

S2a's setting: S0's world, layouts and runs, the graph told the true axes with its closed-form readout (S2's
`perfect` arm; P0 found recursive least squares, local to the vertex, reaches that readout in one pass), and one or
two bodies left unsensed (S2's stream). The sensor edges stay at infinite precision: a sensed copy's state is its
reading. The graph's energy over the last L + 1 ticks,

    E = sum_{t = T-L}^{T} sum_q w(t) (x_q(t) - xhat_q(t))^2,        w(t) = 1 / s2(t), the innovations' variance

has the hidden copies' states free; states leaving the window are committed. With linear readouts and tanks, xhat
moves linearly with the hidden states: a hidden state at tau moves every copy's prediction at tau + 1 + k by H[k], the
graph's impulse response, so a hidden state's gradient is its own error and its neighbours' later errors returned
through the edges and the tanks' memory (local in space, back over L ticks in time). Each tick, warm-started from the
last:

    exact        the window's minimum, solved (the ceiling for each L)
    states       K steps of gradient descent on the hidden states (value units move, error units follow)
    errors       K steps on the hidden copies' own errors (their error units), the states following from them: the
                 same minimum, far better conditioned, since a hidden copy's own prior is then the identity

L = 0 is one-step temporal predictive coding (Millidge, Tang, Osanlouy, Harper and Bogacz 2024): the hidden state at T
enters no error but its own, so it stays at its prediction. Scored as S2 scores: the sensed copies' one-tick error on
the clean next tilt, over the exact partial filter's (the true model given the same readings); and the hidden copies'
latest estimate, over the sense noise.

Built on `experiments/s2a_relax_check.py` (Part 3), with the tanks run in their block form.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.linalg
import torch
from common import finished, main
from g1_memory import data, tank_reference
from g3s_true_axes import true_params

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs


def world(cfg, seed, k, q, hidden_count):
    """S2's setting for one layout and level, `hidden_count` bodies unsensed (S2's stream: the 2 include the 1), the
    graph told the true axes with its closed-form readout."""
    p = cfg["p1"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    clean_q = clean_next.reshape(clean_next.shape[:2] + (2 * n,)).transpose(0, 2, 1)
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
    g = pg.Graph.make(pg.Spec.build(n, springs, "diff", 2, p["r"], 0), n, 2, T, np.random.default_rng(0),
                      p["reservoir"], tuple(mus) + (0j,), share=p["share"], split=p["split"], hops=2, send="now",
                      mu=float("inf"))
    g.params = true_params(g.spec, P)
    pg.select_ridge(g, Y[train], fit, val, b, pg.FINE_RIDGES)
    with torch.no_grad():
        out = g.forward(Y, train, b)
    order = np.random.default_rng([seed, k, 200]).permutation(n)
    hidden = sorted(int(v) for v in order[:hidden_count])
    sensed = np.ones(2 * n, bool)
    for v in hidden:
        sensed[2 * v:2 * v + 2] = False
    _, xpart, _ = rs.kalman_partial(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)), sensed)
    return {"b": b, "sigma": sigma, "lg": ss.linear_graph(g, out["Rv"]), "hidden": hidden,
            "s2": ss.innovations(Y[train], out["yhat"][train], b), "Xq": Y[test].numpy().reshape(p["test_runs"], 2 * n, T),
            "clean_q": clean_q, "sensed": sensed, "xpart": xpart.transpose(0, 2, 1),
            "prior": p["amplitude"] ** 2 + sigma**2}


def score(S, pred, copies):
    """S2's score: mean squared error on the clean next tilt of the given copies, over sigma^2. pred (runs, 2n, T)."""
    return float(((pred[:, copies, S["b"]:-1] - S["clean_q"][:, copies]) ** 2).mean() / S["sigma"] ** 2)


def impulse(lg, hid, L):
    """H[k] (Q, H): a unit change in hidden copy j's state at tau moves every copy's prediction at tau + 1 + k."""
    E = np.zeros((lg.Q, len(hid)))
    E[hid, np.arange(len(hid))] = 1.0
    dz = lg.B1 @ E
    out = [lg.R @ dz]
    dz = lg.A @ dz + lg.B2 @ E
    for _ in range(L):
        out.append(lg.R @ dz)
        dz = lg.A @ dz
    return np.stack(out)


def largest(M):
    """The largest eigenvalue of a symmetric matrix."""
    return float(scipy.linalg.eigh(M, eigvals_only=True, subset_by_index=[len(M) - 1, len(M) - 1])[0])


def window(nw, first, ticks, H, hid, obs, Q, wt, prior, form):
    """The window's linear least squares, errors e = c - D u over the hidden states u (tau-major): D's sensed and
    hidden rows, their weights, and what the relaxation `form` needs."""
    Hn = len(hid)
    D4 = np.zeros((nw, Q, nw, Hn))
    for lag in range(nw - 1):                       # a state at tau moves every prediction at tau + 1 + lag
        tau = np.arange(nw - 1 - lag)
        D4[tau + 1 + lag, :, tau, :] = H[lag]
    Dh = D4[:, hid].reshape(nw * Hn, nw * Hn).copy()
    Dh[np.arange(nw * Hn), np.arange(nw * Hn)] -= 1.0
    keep = slice(1, nw) if first else slice(0, nw)  # the first tick of a run has no sensed prediction
    Ds = D4[keep][:, obs].reshape(-1, nw * Hn)
    w_t = np.array([wt(t) for t in ticks])
    Wh = np.repeat(w_t, Hn)
    if first:
        Wh[:Hn] = 1.0 / prior
    Ws = np.repeat(w_t[keep], len(obs))
    out = {"Ds": Ds, "Dh": Dh, "Ws": Ws, "Wh": Wh}
    if form in ("exact", "states"):
        A = Ds.T @ (Ws[:, None] * Ds) + Dh.T @ (Wh[:, None] * Dh)
        out.update(Ainv=np.linalg.inv(A)) if form == "exact" else out.update(A=A, eta=1.0 / largest(A))
    else:
        Dh_inv = np.linalg.inv(Dh)
        M = Ds @ Dh_inv
        out.update(Dh_inv=Dh_inv, M=M, eta_err=1.0 / largest(np.diag(Wh) + M.T @ (Ws[:, None] * M)))
    return out


def relax(S, L, form="exact", K=0):
    """Online inference over the test runs, one tick at a time. Returns (predictions (runs, Q, T): index t predicts
    t + 1; the hidden copies' latest estimates (runs, Q, T))."""
    lg, X, sensed, prof, prior = S["lg"], S["Xq"], S["sensed"], S["s2"], S["prior"]
    runs, Q, T = X.shape
    C, N = lg.C, lg.N
    Wc, uc, r, r0 = lg.A[:N, :N], lg.B1[:N, 0], lg.R[0, :C * N], lg.r0
    K1, K2 = lg.K, lg.K @ lg.K
    hid, obs = np.flatnonzero(~sensed), np.flatnonzero(sensed)
    Hn = len(hid)
    H = impulse(lg, hid, L)

    def wt(t):
        return 1.0 / (prof[t] if t < len(prof) - 1 else prof[-1])

    def step(z, x, x_prev):
        """One tick of every copy's tank, block by block: z (runs, Q, C, N); x, x_prev (runs, Q)."""
        inp = np.stack([x, x @ K1.T, x_prev @ K2.T], -1)
        return z @ Wc.T + inp[..., None] * uc

    pred_out, est_out = np.empty((runs, Q, T)), np.array(X, copy=True)
    zc, xc_prev = np.zeros((runs, Q, C, N)), np.zeros((runs, Q))   # the tanks and x before the window, committed
    w0, u, cache = 0, np.zeros((runs, 0)), {}
    for t in range(T):
        nw = t - w0 + 1
        xb = X[:, :, w0:t + 1].copy()
        xb[:, hid] = 0.0
        z, prev = zc, xc_prev
        pb = np.empty((runs, Q, nw + 1))                            # pb[..., i]: x(w0 + i) predicted, hidden at 0
        pb[:, :, 0] = (z.reshape(runs, Q, C * N) @ r + r0) if w0 > 0 else r0
        for i in range(nw):
            z = step(z, xb[:, :, i], prev)
            prev = xb[:, :, i]
            pb[:, :, i + 1] = z.reshape(runs, Q, C * N) @ r + r0
        key = nw if w0 >= len(prof) - 1 else None                   # weights stationary: build once
        if key is None or key not in cache:
            Cw = window(nw, w0 == 0, range(w0, t + 1), H, hid, obs, Q, wt, prior, form)
            if key is not None:
                cache[key] = Cw
        else:
            Cw = cache[key]
        cs = (np.concatenate([X[:, obs, w0 + i] - pb[:, obs, i] for i in range(nw) if w0 + i > 0], 1)
              if Cw["Ds"].shape[0] else np.zeros((runs, 0)))
        ch = np.concatenate([-pb[:, hid, i] for i in range(nw)], 1)
        bvec = Cw["Ds"].T @ (Cw["Ws"][:, None] * cs.T) + Cw["Dh"].T @ (Cw["Wh"][:, None] * ch.T)
        if form == "exact":
            u = (Cw["Ainv"] @ bvec).T
        else:
            new = pb[:, hid, nw - 1] + 0.0                            # the new state starts at its prediction
            u = np.concatenate([u, new], 1) if u.shape[1] == (nw - 1) * Hn else u
            if form == "states":
                for _ in range(K):
                    u = u - Cw["eta"] * (Cw["A"] @ u.T - bvec).T
            else:
                a = ch - u @ Cw["Dh"].T                              # the hidden copies' own errors
                for _ in range(K):
                    es = cs - ((ch - a) @ Cw["Dh_inv"].T) @ Cw["Ds"].T
                    a = a - Cw["eta_err"] * (Cw["Wh"] * a + (es * Cw["Ws"]) @ Cw["M"])
                u = (ch - a) @ Cw["Dh_inv"].T
        nxt = pb[:, :, nw].copy()
        for tau in range(nw):
            nxt += u[:, tau * Hn:(tau + 1) * Hn] @ H[nw - 1 - tau].T
        pred_out[:, :, t] = nxt
        est_out[:, hid, t] = u[:, (nw - 1) * Hn:]
        if nw == L + 1:                                             # the oldest state leaves: commit it
            xw = X[:, :, w0].copy()
            xw[:, hid] = u[:, :Hn]
            zc = step(zc, xw, xc_prev)
            xc_prev, u, w0 = xw, u[:, Hn:], w0 + 1
    return pred_out, est_out


def setting(cfg, seed, k, q, hidden_count):
    t0 = time.time()
    S = world(cfg, seed, k, q, hidden_count)
    sc, hc = np.flatnonzero(S["sensed"]), np.flatnonzero(~S["sensed"])
    base = score(S, S["xpart"], sc)

    def hidden_err(est):
        return float(((est[:, hc, S["b"] + 1:] - S["clean_q"][:, hc]) ** 2).mean() / S["sigma"] ** 2)

    pk, ek = ss.kalman(S["lg"], S["Xq"], S["sensed"], S["s2"], S["prior"])
    row = {"layout": k, "q": q, "hidden_count": hidden_count, "hidden": S["hidden"],
           "exact_partial_over_sigma2": base, "kalman": {"ratio": score(S, pk, sc) / base, "hidden": hidden_err(ek)},
           "arms": {}}
    for L, form, K in cfg["p1"]["arms"]:
        t1 = time.time()
        pr, es = relax(S, int(L), form, int(K))
        row["arms"][f"{form}_{L}_{K}"] = {"ratio": score(S, pr, sc) / base, "hidden": hidden_err(es),
                                          "seconds": time.time() - t1}
    row["seconds"] = time.time() - t0
    print(f"layout {k} q {q:g} hidden {hidden_count}: kalman {row['kalman']['ratio']:.4f} "
          f"[{row['kalman']['hidden']:.2f}]; " + ", ".join(f"{a} {v['ratio']:.4f} [{v['hidden']:.2f}]"
                                                          for a, v in row["arms"].items())
          + f" ({row['seconds']:.0f} s)", flush=True)
    return row


def run(cfg: dict, seed: int):
    torch.set_num_threads(1)
    p = cfg["p1"]
    rows = []
    for k in range(p["layouts"]):
        for q, hc in p["settings"]:
            row, _ = finished((k, f"{q:g}", hc), lambda k=k, q=q, hc=hc: (setting(cfg, seed, k, float(q), int(hc)), {}))
            rows.append(row)
    return {"rows": rows}, {}


if __name__ == "__main__":
    main("p1", run)
