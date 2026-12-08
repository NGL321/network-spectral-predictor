"""S9a: reading the springs in a damped world. S0's world, layouts and runs (S1's streams), every body sensed, with
friction: each body's rate loses gamma times itself per second.

In an undamped world x(t + L) + x(t - L) = 2 cos(sqrt(K) L dt) x(t) exactly, and S1's addendum reads the springs from
that time-symmetric fit. With friction the identity no longer holds. Three fits of the same runs:

  time_symmetric  S1L's: x(t + L) + x(t - L) on x(t), K = (arccos(M / 2) / (L dt))^2; assumes no friction
  damped          x(t + L) + beta x(t - L) on x(t), beta fitted (the swing's decay over 2L ticks): exact when friction
                  is the same for every body, where M = 2 sqrt(beta) cos(sqrt(K - gamma^2 / 4) L dt) and
                  gamma = -ln(beta) / (L dt)
  two_time        x(t + L) on x(t) and x(t - L): exact for any linear world of second order; K and the friction
                  matrix from the eigenpairs of its companion matrix (lambda^2 + lambda Gamma + K) phi = 0

Frictions: none; the same for every body at `frictions`; each body its own, drawn from [0, `per_body_max`] per layout
(its own stream). The same initial states, jolts and sense noise under every friction (S1's training stream), so the
fits differ only by the world. Each fit reads the first m runs for m in `run_counts`; scores as S1's ranking: the
springs' AUROC from their blocks' strength, whether the top eight pairs are exactly the springs, the springs' median
angle error; and the friction it reads (the damped fit's gamma, the two-time fit's mean friction on the diagonal).
"""

import numpy as np
from common import finished, main
from s1_springs import lagged_stiffness

from nsp import config, metrics, sheaf, sphere
from nsp import reservoir as rs

FITS = ("time_symmetric", "damped", "two_time")


def damped_stiffness(Y: np.ndarray, lag: int, dt: float):
    """K and gamma from x(t + L) + beta x(t - L) ~ M x(t) over the readings Y (runs, T, c): beta by least squares
    jointly with M (the part of x(t + L) and x(t - L) that x(t) cannot explain fixes it), then K through M's
    eigenvectors. Returns (K, gamma)."""
    c = Y.shape[2]
    X = Y[:, lag:-lag].reshape(-1, c)
    Yp, Ym = Y[:, 2 * lag:].reshape(-1, c), Y[:, :-2 * lag].reshape(-1, c)
    coef = np.linalg.lstsq(X, np.concatenate([Yp, Ym], 1), rcond=None)[0]
    Rp, Rm = Yp - X @ coef[:, :c], Ym - X @ coef[:, c:]                  # what x(t) leaves of each
    beta = float(np.clip(-(Rp * Rm).sum() / (Rm * Rm).sum(), 1e-6, 1.0))
    M = np.linalg.lstsq(X, Yp + beta * Ym, rcond=None)[0].T
    gamma = -np.log(beta) / (lag * dt)
    ev, V = np.linalg.eigh(0.5 * (M + M.T))
    omega = np.arccos(np.clip(ev / (2 * np.sqrt(beta)), -1.0, 1.0)) / (lag * dt)
    return V @ np.diag(omega**2 + gamma**2 / 4) @ V.T, gamma


def two_time_stiffness(Y: np.ndarray, lag: int, dt: float):
    """K and the friction matrix G from x(t + L) ~ A x(t) + B x(t - L) over the readings Y (runs, T, c): the companion
    matrix [[A, B], [I, 0]] steps (x(t), x(t - L)) by L ticks, so its eigenvalues are e^{lambda L dt} for the world's
    own lambda and the top halves of its eigenvectors are the modes phi; each satisfies (lambda^2 + lambda G + K) phi
    = 0, which fixes [K G] = -Phi Lambda^2 [Phi; Phi Lambda]^{-1}. Returns (K, G), symmetrised."""
    c = Y.shape[2]
    X = np.concatenate([Y[:, lag:-lag], Y[:, :-2 * lag]], 2).reshape(-1, 2 * c)
    AB = np.linalg.lstsq(X, Y[:, 2 * lag:].reshape(-1, c), rcond=None)[0].T
    C = np.zeros((2 * c, 2 * c))
    C[:c], C[c:, :c] = AB, np.eye(c)
    mu, W = np.linalg.eig(C)
    lam = np.log(mu.astype(complex)) / (lag * dt)
    Phi = W[:c]
    KG = -(Phi * lam**2) @ np.linalg.inv(np.concatenate([Phi, Phi * lam], 0))
    K, G = KG[:, :c].real, KG[:, c:].real
    return 0.5 * (K + K.T), 0.5 * (G + G.T)


def score(K, P, springs):
    """S1's ranking read off K: the springs' AUROC, whether the top len(springs) pairs are the springs, and the springs'
    median angle error (degrees)."""
    n = len(P)
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    strength, angle = [], []
    for a, b in pairs:
        blk = K[2 * a:2 * a + 2, 2 * b:2 * b + 2]
        _, V = np.linalg.eigh(-0.5 * (blk + blk.T))                    # a spring's block is -kappa n n^T
        strength.append(float(np.linalg.svd(blk, compute_uv=False)[0]))
        angle.append(float(np.arctan2(V[1, -1], V[0, -1])))
    lab = np.array([pr in set(springs) for pr in pairs])
    top = sorted(pairs[j] for j in np.argsort(strength)[::-1][:len(springs)])
    ax = sheaf.axes(P, pairs)
    err = np.degrees(np.abs((np.array(angle) - np.arctan2(ax[:, 1], ax[:, 0]) + np.pi / 2) % np.pi - np.pi / 2))
    return {"auroc": metrics.auroc(strength, lab.tolist()), "exact": top == sorted(springs),
            "angle_deg": float(np.median(err[lab]))}


def setting(cfg, seed, k, q):
    p = cfg["s9a"]
    w = config.world_from(cfg)
    n, T, lag = p["n"], p["steps"], p["lag"]
    lrng = np.random.default_rng([seed, k])                                 # R1's layout stream
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    i = p["r1_levels"].index(q)
    worlds = [("none", np.zeros(n))] + [(f"{g:g}", np.full(n, g)) for g in p["frictions"]]
    worlds.append(("per_body", np.random.default_rng([seed, k, 900]).uniform(0.0, p["per_body_max"], n)))
    rows = []
    for name, ga in worlds:
        Phi = sheaf.exact_step(w, P, edges, gammas=ga)
        rng = np.random.default_rng([seed, k, i, 0])                        # S1's training runs (as g1_memory.data)
        X = rs.simulate_noisy(Phi, sphere.initial_states(n, p["train_runs"], p["amplitude"], rng, w.omega0), T - 1,
                              q, rng)
        Y = X[..., rs.position_index(n)]
        Y = Y + rng.normal(0.0, p["noise"] * p["amplitude"], Y.shape)
        swing = float(np.sqrt((X[:, -50:][..., rs.position_index(n)] ** 2).mean()
                              / (X[:, :50][..., rs.position_index(n)] ** 2).mean()))
        curve = []
        for m in p["run_counts"]:
            Ym = Y[:m]
            Kd, gd = damped_stiffness(Ym, lag, w.dt)
            Kt, Gt = two_time_stiffness(Ym, lag, w.dt)
            res = {"time_symmetric": score(lagged_stiffness(Ym, lag, w.dt), P, springs),
                   "damped": {**score(Kd, P, springs), "gamma": float(gd)},
                   "two_time": {**score(Kt, P, springs), "gamma": float(np.mean(np.diag(Gt)))}}
            curve.append({"runs": m, **res})
        rows.append({"layout": k, "q": q, "friction": name, "gammas": ga.tolist(), "swing_kept": swing,
                     "springs": springs, "curve": curve})
        last = curve[-1]
        print(f"layout {k} q {q:g} friction {name} (swing kept {swing:.2f}): " + " | ".join(
            f"{f} AUROC {last[f]['auroc']:.3f}{' exact' if last[f]['exact'] else ''} angle {last[f]['angle_deg']:.3f}"
            + (f" gamma {last[f]['gamma']:.3f}" if "gamma" in last[f] else "") for f in FITS), flush=True)
    return rows


def run(cfg: dict, seed: int):
    p = cfg["s9a"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows += finished((k, q), lambda k=k, q=q: (setting(cfg, seed, k, q), {}))[0]
    summary = {}
    for q in p["levels"]:
        for name in sorted({r["friction"] for r in rows}):
            sel = [r for r in rows if r["q"] == q and r["friction"] == name]
            last = [r["curve"][-1] for r in sel]
            summary[f"{q}/{name}"] = {f: {"exact": int(sum(c[f]["exact"] for c in last)),
                                          "auroc": float(np.median([c[f]["auroc"] for c in last])),
                                          "angle_deg": float(np.median([c[f]["angle_deg"] for c in last]))}
                                      for f in FITS}
    return {"rows": rows, "summary": summary}, {}


if __name__ == "__main__":
    main("s9a", run)
