"""P1b: sensor edges of finite precision. With every body sensed and the restriction maps told, give each sensed copy
a sensor edge of finite precision instead of clamping it to its reading, and relearn the readout with inference in the
loop: does the graph then predict better than clamped, where the clamped graph sits furthest from the best possible
(the quietest level)?

Every copy's state x_q is a value unit. Its sensor edge adds pi_s (y_q - x_q)^2 to the energy; the tanks run on the
states, not the readings. Over the last L + 1 ticks the window's energy,

    E = sum_tau sum_q pi_dyn(tau) (x_q(tau) - xhat_q(tau))^2 + pi_s (y_q(tau) - x_q(tau))^2,

is minimized each tick (solved: the ceiling of any relaxation, as P1a's window minimum), and the oldest state is
committed as it leaves. pi_s = 1 / sigma^2 (the sense noise, told); pi_dyn is the clamped graph's innovations profile
scaled by c, held fixed (precision does not learn yet).

Learning, pass by pass through the 20 training runs: the readout is re-solved at the end of each pass by recursive least
squares (P0: one pass equals the closed form, its ridge S0's) on pairs (the tank state the prediction was read from,
the committed state it predicted). The inference uses the previous pass's readout, so the readout learns every tick and
the energy it defines changes once a pass.

Arms (pass 0 is inference alone, the closed-form readout fitted to readings):
  clamped     the clamped graph, S0's closed form (P0's reference): infinite precision
  check       pi_s 10^4 / sigma^2, one pass: must reproduce the clamped graph
  live        L and c from [p1b] live, the readout learned from the live tank states, `passes` passes
  committed   the readout learned from tanks re-run on the committed (smoothed) states instead
  measured    pi_dyn re-measured each pass from the committed states' errors (precision learning from point errors)

Scored on the 10 test runs after the burn, online with the latest estimates: the error on the clean next tilt over the
exact Kalman filter's (P0's score).
"""

from __future__ import annotations

import time

import numpy as np
import torch
from common import finished, main
from p0_readouts import closed, ridge, score_one, tanks, with_one, world

from nsp import pgraph_ss as ss


def impulse_all(lg, L):
    """H[k] (Q, Q): a unit change in copy j's state at tau moves copy i's prediction at tau + 1 + k."""
    E = np.eye(lg.Q)
    dz = lg.B1 @ E
    out = [lg.R @ dz]
    dz = lg.A @ dz + lg.B2 @ E
    for _ in range(L):
        out.append(lg.R @ dz)
        dz = lg.A @ dz
    return np.stack(out)


def with_readout(lg, r):
    """The same graph with the shared readout r (weights, then r0)."""
    return ss.LinearGraph(lg.A, lg.B1, lg.B2, np.kron(np.eye(lg.Q), r[None, :-1]), float(r[-1]), lg.K, lg.Bu, lg.Q,
                          lg.N, lg.C)


def infer(lg, Y, L, pi_s, prof, prior, live=False):
    """Online inference over runs of readings Y (runs, T, Q). Returns (predictions (runs, T, Q), index t predicting
    t + 1; committed states (runs, T, Q), the final window's estimates filling the last ticks; the live tank states
    the predictions were read from (runs, T, Q, C N), or None)."""
    runs, T, Q = Y.shape
    C, N = lg.C, lg.N
    Wc, uc, r, r0 = lg.A[:N, :N], lg.B1[:N, 0], lg.R[0, :C * N], lg.r0
    K1, K2 = lg.K, lg.K @ lg.K
    H = impulse_all(lg, L)

    def wt(t):
        return 1.0 / (prof[t] if t < len(prof) - 1 else prof[-1])

    def step(z, x, x_prev):
        inp = np.stack([x, x @ K1.T, x_prev @ K2.T], -1)
        return z @ Wc.T + inp[..., None] * uc

    pred, com = np.empty((runs, T, Q)), np.empty((runs, T, Q))
    Zl = np.empty((runs, T, Q, C * N)) if live else None
    zc, xc_prev = np.zeros((runs, Q, C, N)), np.zeros((runs, Q))
    zero = np.zeros((runs, Q))
    w0, cache = 0, {}
    for t in range(T):
        nw = t - w0 + 1
        z, prev = zc, xc_prev
        pb = np.empty((runs, nw + 1, Q))                     # predictions with every window state at zero
        pb[:, 0] = (z.reshape(runs, Q, C * N) @ r + r0) if w0 > 0 else r0
        for i in range(nw):
            z = step(z, zero, prev)
            prev = zero
            pb[:, i + 1] = z.reshape(runs, Q, C * N) @ r + r0
        key = nw if w0 >= len(prof) - 1 else None           # weights stationary: build once
        if key is None or key not in cache:
            n = nw * Q
            D = np.eye(n)                                    # e_dyn = D u - c
            for i in range(1, nw):
                for tau in range(i):
                    D[i * Q:(i + 1) * Q, tau * Q:(tau + 1) * Q] = -H[i - 1 - tau]
            wd = np.repeat([wt(w0 + i) for i in range(nw)], Q)
            if w0 == 0:
                wd[:Q] = 1.0 / prior
            Cw = {"D": D, "wd": wd, "Ainv": np.linalg.inv(D.T @ (wd[:, None] * D) + pi_s * np.eye(n))}
            if key is not None:
                cache[key] = Cw
        else:
            Cw = cache[key]
        c = pb[:, :nw].reshape(runs, -1)
        bvec = (Cw["D"].T @ (Cw["wd"][:, None] * c.T)).T + pi_s * Y[:, w0:t + 1].reshape(runs, -1)
        u = (Cw["Ainv"] @ bvec.T).T.reshape(runs, nw, Q)
        nxt = pb[:, nw].copy()
        for tau in range(nw):
            nxt += u[:, tau] @ H[nw - 1 - tau].T
        pred[:, t] = nxt
        if live:
            zl, pv = zc, xc_prev
            for i in range(nw):
                zl = step(zl, u[:, i], pv)
                pv = u[:, i]
            Zl[:, t] = zl.reshape(runs, Q, C * N)
        if nw == L + 1:                                     # the oldest state leaves: commit it
            com[:, w0] = u[:, 0]
            zc = step(zc, u[:, 0], xc_prev)
            xc_prev, w0 = u[:, 0], w0 + 1
    com[:, w0:] = u[:, u.shape[1] - (T - w0):]
    return pred, com, Zl


def profile(lg, Xs, b):
    """The dynamics' error variance tick by tick from states Xs (runs, T, Q), laid out as `ss.innovations`."""
    yhat = tanks(lg, Xs) @ lg.R[0, :lg.C * lg.N] + lg.r0
    err = ((Xs[:, 1:] - yhat[:, :-1]) ** 2).mean(axis=(0, 2))
    return np.concatenate([[np.nan], err[:b], [err[b:].mean()]])


def learn(S, lg0, r, L, pi_s, prof, passes, how):
    """Passes of learning in the loop from readout r. how: 'live', 'committed' or 'measured'. Returns the test ratio
    after each pass (pass 0: inference alone) and the dynamics' variance after the burn (over sigma^2) per pass."""
    b, ntr, sig2, X = S["b"], S["ntr"], S["sigma"] ** 2, S["X"]
    prior = S["p"]["amplitude"] ** 2 + sig2
    lg = with_readout(lg0, r)
    pr, _, _ = infer(lg, X[ntr:], L, pi_s, prof, prior)
    ratios, dyn = [score_one(S, pr)[0]], [float(prof[-1] / sig2)]
    for _ in range(passes):
        _, com, Zl = infer(lg, X[:ntr], L, pi_s, prof, prior, live=how == "live")
        F = with_one(Zl) if how == "live" else with_one(tanks(lg, com))
        r = ridge(F[:, b:-1].reshape(-1, F.shape[-1]), com[:, b + 1:].reshape(-1), S["lam"])
        lg = with_readout(lg0, r)
        if how == "measured":
            prof = profile(lg, com, b)
        pr, _, _ = infer(lg, X[ntr:], L, pi_s, prof, prior)
        ratios.append(score_one(S, pr)[0])
        dyn.append(float(prof[-1] / sig2))
    return ratios, dyn


def setting(cfg, seed, k, q):
    t0 = time.time()
    p = cfg["p1b"]
    S = world({**cfg, "p0": p}, seed, k, q)
    sig2, ntr = S["sigma"] ** 2, S["ntr"]
    rc, _ = closed(S, choose=False)
    lg0 = S["lg"]
    prof0 = profile(with_readout(lg0, rc), S["X"][:ntr], S["b"])
    row = {"layout": k, "q": q, "clamped": score_one(S, S["yhat_graph"][ntr:])[0],
           "exact_over_sigma2": score_one(S, S["yhat_graph"][ntr:])[1], "arms": {}}
    arms = [("check", p["check_L"], p["check_precision"], 1.0, 1, "live")]
    arms += [(f"live_{L}_{c:g}", L, 1.0, c, p["passes"], "live") for L, c in p["live"]]
    arms += [("committed", p["contrast_L"], 1.0, 1.0, p["contrast_passes"], "committed"),
             ("measured", p["contrast_L"], 1.0, 1.0, p["contrast_passes"], "measured")]
    for name, L, f, c, passes, how in arms:
        t1 = time.time()
        ratios, dyn = learn(S, lg0, rc.copy(), int(L), f / sig2, prof0 * c, int(passes), how)
        row["arms"][name] = {"L": int(L), "precision_factor": f, "dyn_scale": c, "ratios": ratios, "dyn_var": dyn,
                             "seconds": time.time() - t1}
    row["seconds"] = time.time() - t0
    print(f"layout {k} q {q:g}: clamped {row['clamped']:.4f}; " + "; ".join(
        f"{a} " + " ".join(f"{v:.4f}" for v in d["ratios"]) for a, d in row["arms"].items())
        + f" ({row['seconds']:.0f} s)", flush=True)
    return row


def run(cfg: dict, seed: int):
    torch.set_num_threads(1)
    p = cfg["p1b"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            row, _ = finished((k, f"{q:g}"), lambda k=k, q=q: (setting(cfg, seed, k, float(q)), {}))
            rows.append(row)
    return {"rows": rows}, {}


if __name__ == "__main__":
    main("p1b", run)
