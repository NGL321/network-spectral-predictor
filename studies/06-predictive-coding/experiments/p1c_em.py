"""P1c: the covariance terms put back. P1b's two failing learners dropped the posterior's covariance; the mean-field
frame (Noah, 9 December) says which terms. Here they are computed exactly, and non-locally (Noah: exact first).

Every body sensed through sensor edges of finite precision, the restriction maps told (P1b's setting). The graph is then
a linear state-space model in its tanks and states, s(t) = [z(t); x(t)]:

    x(t+1) = R z(t) + r0 + w,      w ~ N(0, s_dyn(t) I)       the readout predicts; the dynamics' variance
    z(t+1) = A z(t) + B1 x(t+1) + B2 x(t)                     the tanks, fixed
    y(t)   = x(t) + v,             v ~ N(0, s_obs I)          the sensor edges

The states' factor of the ladder is the posterior over the whole path, a Gaussian process: the Kalman filter and RTS
smoother on s give its mean path and, through s's lag-one cross-covariance, every two-time covariance the slow factors
need (the tank's memory is inside s). The slow factors' updates are EM's M-step:

    readout     r = (sum E[z z'])^-1 sum E[z x(t+1)]            (S0's ridge on the expected statistics)
    s_dyn       mean E[(x(t+1) - r z(t) - r0)^2]
    s_obs       mean E[(y(t) - x(t))^2]

each in three forms: 'full' (every covariance term), 'own' (each tick's own covariances, the cross-time term
Cov(x(t+1), z(t)) dropped: a static mean field) and 'point' (smoothed means alone: P1b's two failing learners, exactly).
s_dyn keeps the clamped graph's early-tick profile, scaled.

Arms ([[p1c.arms]] in the config): full EM accelerated by SQUAREM (Varadhan and Roland 2008: the same fixed points in
fewer EM evaluations), with the sense noise told or learned; the 'own' and 'point' forms, plain EM. Every arm starts
from the clamped graph's readout and innovations' variance. Scored as P1b: the Kalman filter on the learned model
predicts the test runs online; the one-tick error on the clean next tilt over the exact filter's.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.linalg as sla
import torch
from common import finished, main
from p0_readouts import closed, score_one, world
from p1b_sensors import profile, with_readout


class Model:
    """The augmented model for one readout: F s = [A z + B1 (R z) + B2 x; R z], applied without forming F."""

    def __init__(self, lg, r):
        self.lg, self.r = lg, r
        self.Q, self.N, self.C = lg.Q, lg.N, lg.C
        self.S = lg.A.shape[0]
        self.n = self.S + self.Q
        self.Wc = lg.A[:lg.N, :lg.N]
        self.w = r[:-1]
        self.r0 = float(r[-1])
        self.B1, self.B2 = lg.B1, lg.B2
        self.f = np.concatenate([lg.B1 @ np.full(self.Q, self.r0), np.full(self.Q, self.r0)])
        self.G = np.vstack([lg.B1, np.eye(self.Q)])

    def Rz(self, Z):
        """R applied to the tank rows of a (S, m) block: (Q, m)."""
        return np.einsum("qkm,k->qm", Z.reshape(self.Q, self.C * self.N, -1), self.w)

    def apply(self, P):
        """F @ P for P (n, m)."""
        Z, X = P[:self.S], P[self.S:]
        AZ = np.einsum("ij,bjm->bim", self.Wc, Z.reshape(self.Q * self.C, self.N, -1)).reshape(self.S, -1)
        RZ = self.Rz(Z)
        return np.vstack([AZ + self.B1 @ RZ + self.B2 @ X, RZ])

    def sandwich(self, P):
        """F P F'."""
        FP = self.apply(P)
        return self.apply(FP.T).T

    def dense(self):
        return self.apply(np.eye(self.n))


def covariances(M, sdyn, s_obs, prior, b, T, tol=1e-6, tol_back=1e-9):
    """The data-independent part of the E-step: filter gains, smoother gains, and over the M-step's ticks (b .. T-2) the
    sums of the smoothed covariances at t and at t+1 and of the lag-one cross-covariances Cov(s(t+1), s(t) | all).
    sdyn(t): the dynamics' variance entering at tick t."""
    S, Q, n = M.S, M.Q, M.n
    GG = M.G @ M.G.T
    Gx = np.vstack([M.B1, np.eye(Q)])
    Pp = prior * Gx @ Gx.T
    K, Pf_st, Pp_st = [], {}, {}
    ss = K_ss = None
    for t in range(T):
        if ss is not None:
            K.append(K_ss)
            continue
        Kt = np.linalg.solve(Pp[S:, S:] + s_obs * np.eye(Q), Pp[S:, :]).T
        Pf = Pp - Kt @ Pp[S:, :]
        K.append(Kt)
        Pn = M.sandwich(Pf) + sdyn(t + 1) * GG
        Pn = (Pn + Pn.T) / 2
        if t >= b - 1:
            Pf_st[t], Pp_st[t + 1] = Pf, Pn
        if t > b and np.abs(Pn - Pp).max() < tol * np.abs(Pn).max():
            ss, K_ss, Pf_ss, Pp_ss = t, Kt, Pf, Pn
        Pp = Pn
    if ss is None:                                     # no steady state within the run: time-varying to its end
        ss, Pf_ss, Pp_ss = T + 1, None, None
    Fd = M.dense()

    def gain(Pf, Pp_next):
        c = sla.cho_factor(Pp_next + 1e-12 * np.trace(Pp_next) / n * np.eye(n))
        return sla.cho_solve(c, Fd @ Pf).T

    def Pf_at(t):
        return Pf_st[t] if t <= ss else Pf_ss

    def Pp_at(t):
        return Pp_st[t] if t <= ss else Pp_ss

    J_ss = gain(Pf_ss, Pp_ss) if Pf_ss is not None else None
    J, sums = {}, {"Ps_t": np.zeros((n, n)), "Ps_t1": np.zeros((n, n)), "Cl": np.zeros((n, n))}
    Ps_next, t, settled = Pf_at(T - 1), T - 2, False
    while t >= b - 1:
        if t > ss and settled:                         # the smoother's steady state: the rest of the steady region
            count = t - max(ss, b - 1)                 # ticks ss+1 .. t, all alike
            lo = max(ss + 1, b)
            k = t - lo + 1 if t >= lo else 0
            sums["Ps_t"] += k * Ps_next
            sums["Ps_t1"] += k * Ps_next
            sums["Cl"] += k * Ps_next @ J_ss.T
            for u in range(t, t - count, -1):
                J[u] = J_ss
            t -= count
            continue
        Jt = J_ss if t > ss else gain(Pf_at(t), Pp_at(t + 1))
        J[t] = Jt
        Ps_t = Pf_at(t) + Jt @ (Ps_next - Pp_at(t + 1)) @ Jt.T
        if t >= b:
            sums["Ps_t"] += Ps_t
            sums["Ps_t1"] += Ps_next
            sums["Cl"] += Ps_next @ Jt.T
        if t > ss and np.abs(Ps_t - Ps_next).max() < tol_back * np.abs(Ps_t).max():
            settled = True
        Ps_next = Ps_t
        t -= 1
    return {"M": M, "K": K, "J": J, "sums": sums, "ss": ss}


def means(cov, Y, smooth=True, b=0):
    """One-tick predictions (runs, T, Q), index t predicting t + 1; and, if smooth, the smoothed means (runs, T, n)."""
    M, K = cov["M"], cov["K"]
    S, Q, n = M.S, M.Q, M.n
    runs, T, _ = Y.shape
    mp = np.zeros((runs, n))
    mf_all = np.empty((runs, T, n)) if smooth else None
    mp_all = np.empty((runs, T + 1, n)) if smooth else None
    pred = np.empty((runs, T, Q))
    for t in range(T):
        if smooth:
            mp_all[:, t] = mp
        mf = mp + (Y[:, t] - mp[:, S:]) @ K[t].T
        if smooth:
            mf_all[:, t] = mf
        mp = M.apply(mf.T).T + M.f
        pred[:, t] = mp[:, S:]
    if not smooth:
        return pred, None
    ms = np.zeros((runs, T, n))
    ms[:, T - 1] = mf_all[:, T - 1]
    for t in range(T - 2, b - 2, -1):
        ms[:, t] = mf_all[:, t] + (ms[:, t + 1] - mp_all[:, t + 1]) @ cov["J"][t].T
    return pred, ms


def mstep(cov, ms, Y, b, lam, how, learn_obs):
    """The slow factors' updates from the expected statistics: (readout, s_dyn, s_obs or None)."""
    M = cov["M"]
    S, Q, fdim = M.S, M.Q, M.C * M.N
    runs, T, _ = Y.shape
    nt = T - 1 - b
    Ps_t, Ps_t1, Cl = cov["sums"]["Ps_t"], cov["sums"]["Ps_t1"], cov["sums"]["Cl"]
    G = np.zeros((fdim + 1, fdim + 1))
    g = np.zeros(fdim + 1)
    for q in range(Q):
        zi = slice(q * fdim, (q + 1) * fdim)
        Zt = np.concatenate([ms[:, b:T - 1, zi], np.ones((runs, nt, 1))], -1)
        G += np.einsum("rti,rtj->ij", Zt, Zt)
        g += np.einsum("rti,rt->i", Zt, ms[:, b + 1:T, S + q])
        if how != "point":
            G[:fdim, :fdim] += runs * Ps_t[zi, zi]
        if how == "full":
            g[:fdim] += runs * Cl[S + q, zi]                        # Cov(x_q(t+1), z_q(t)), summed over t
    r = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), g)
    Rm = np.kron(np.eye(Q), r[None, :-1])
    e = ms[:, b + 1:T, S:] - (ms[:, b:T - 1, :S] @ Rm.T + r[-1])
    tot = (e ** 2).sum()
    if how != "point":
        tot += runs * (np.trace(Ps_t1[S:, S:]) + np.trace(Rm @ Ps_t[:S, :S] @ Rm.T))
    if how == "full":
        tot -= runs * 2 * np.trace(Rm @ Cl[S:, :S].T)
    s_obs = None
    if learn_obs:
        d = Y[:, b:T - 1] - ms[:, b:T - 1, S:]
        s_obs = ((d ** 2).sum() + (runs * np.trace(Ps_t[S:, S:]) if how != "point" else 0.0)) / (runs * nt * Q)
    return r, tot / (runs * nt * Q), s_obs


def em_arm(S_, lg, rc, lam, prof0, arm):
    """One arm: EM (SQUAREM-accelerated if arm['accel']) for arm['evals'] evaluations. Returns the per-evaluation
    record: one-tick ratio, s_dyn and s_obs over sigma^2, at each evaluated parameter set."""
    b, ntr, sig2, X = S_["b"], S_["ntr"], S_["sigma"] ** 2, S_["X"]
    prior, T = S_["p"]["amplitude"] ** 2, X.shape[1]
    shape = prof0 / prof0[-1]
    learn_obs = bool(arm["learn_obs"])
    nr = rc.size
    rec = {"ratios": [], "s_dyn": [], "s_obs": [], "seconds": 0.0}
    t0 = time.time()

    def unpack(th):
        return th[:nr], float(np.exp(th[nr])), (float(np.exp(th[nr + 1])) if learn_obs else arm["obs_start"] * sig2)

    def em(th):
        r, s_dyn, s_obs = unpack(th)
        cov = covariances(Model(lg, r), lambda t, s=s_dyn: s * (shape[t] if 1 <= t < len(shape) - 1 else 1.0),
                          s_obs, prior, b, T)
        pr, _ = means(cov, X[ntr:], smooth=False)
        rec["ratios"].append(score_one(S_, pr)[0])
        rec["s_dyn"].append(s_dyn / sig2)
        rec["s_obs"].append(s_obs / sig2)
        _, ms = means(cov, X[:ntr], b=b)
        r2, sd2, so2 = mstep(cov, ms, X[:ntr], b, lam, arm["how"], learn_obs)
        return np.concatenate([r2, [np.log(sd2)]] + ([[np.log(so2)]] if learn_obs else []))

    th = np.concatenate([rc, [np.log(float(prof0[-1]) * arm["dyn_start"])]]
                        + ([[np.log(arm["obs_start"] * sig2)]] if learn_obs else []))
    while len(rec["ratios"]) < arm["evals"] - 1:
        th1 = em(th)
        if not arm["accel"]:
            th = th1
            continue
        th2 = em(th1)
        rr, v = th1 - th, th2 - 2 * th1 + th
        alpha = min(-np.linalg.norm(rr) / max(np.linalg.norm(v), 1e-300), -1.0)
        thx = th - 2 * alpha * rr + alpha ** 2 * v
        try:
            th3 = em(thx)
            th = th3 if np.all(np.isfinite(th3)) else th2
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            th = th2
    em(th)                                             # the final parameters' score
    rec["seconds"] = time.time() - t0
    return rec


def setting(cfg, seed, k, q):
    t0 = time.time()
    p = cfg["p1c"]
    S_ = world({**cfg, "p0": p}, seed, k, q)
    rc, lam = closed(S_, choose=False)
    lg, ntr, b = S_["lg"], S_["ntr"], S_["b"]
    prof0 = profile(with_readout(lg, rc), S_["X"][:ntr], b)
    row = {"layout": k, "q": q, "clamped": score_one(S_, S_["yhat_graph"][ntr:])[0],
           "exact_over_sigma2": score_one(S_, S_["yhat_graph"][ntr:])[1], "arms": {}}
    for arm in p["arms"]:
        if float(q) not in [float(v) for v in arm["levels"]]:
            continue
        rec = em_arm(S_, lg, rc, lam, prof0, arm)
        row["arms"][arm["name"]] = rec
        print(f"  layout {k} q {q:g} {arm['name']}: " + " ".join(f"{v:.4f}" for v in rec["ratios"][::3])
              + f" ... {rec['ratios'][-1]:.4f}; s_dyn {rec['s_dyn'][-1]:.4f}, s_obs {rec['s_obs'][-1]:.4f} "
              f"({rec['seconds']:.0f} s)", flush=True)
    row["seconds"] = time.time() - t0
    print(f"layout {k} q {q:g}: clamped {row['clamped']:.4f}; " + "; ".join(
        f"{a} {d['ratios'][-1]:.4f}" for a, d in row["arms"].items()) + f" ({row['seconds']:.0f} s)", flush=True)
    return row


def run(cfg: dict, seed: int):
    torch.set_num_threads(1)
    p = cfg["p1c"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            row, _ = finished((k, f"{q:g}"), lambda k=k, q=q: (setting(cfg, seed, k, float(q)), {}))
            rows.append(row)
    return {"rows": rows}, {}


if __name__ == "__main__":
    main("p1c", run)
