"""P1c, a check after the run (not graded): where full EM ended behind the clamped graph, is EM short of its fixed point,
or is the fixed point short?

  (a) full EM continued to `evals` evaluations from the registered start (SQUAREM, as registered)
  (b) the dynamics' variance held fixed on a grid, the readout alone learned by EM (up to 40 steps) at each value: the
      one-tick error and the training runs' log-likelihood along the grid
  (c) the readout fit to the clean tilts (the tank driven by the truth, no sense noise anywhere), its one-tick residual
      (variance, and whiteness at lags 1, 2, 5, 10, 20), and the same readout run as a trajectory model with that
      residual's variance (and 10 and 100 times it): the one-tick error and the log-likelihood

    python experiments/p1c_likelihood_check.py 0 0 1e-8 90 0.03 0.085 0.3 1.0     # seed, layout, level, evaluations, grid

On seed 0, layout 0 (9 Dec): (a) 1.0442 at the quietest level and 1.0103 at the main after 90 evaluations (the clamped
graph: 1.0307 and 1.0051), the dynamics' variance still falling (0.048 and 0.031 sigma^2); (b) the smaller the variance,
the higher the likelihood and the better the prediction; (c) a residual of 0.00003 sigma^2 at the quietest level, white
(autocorrelations within 0.07), yet a trajectory model at 2.62 with a log-likelihood of -161 per reading (EM's: +5.1).
"""

import json
import sys
import time

import numpy as np
from common import CONFIGS
from p0_readouts import closed, score_one, tanks, with_one, world
from p1b_sensors import profile, with_readout
from p1c_em import Model, covariances, em_arm, means, mstep

from nsp import config


def loglik(M, sdyn, s_obs, prior, Y, tol=1e-9):
    """The log-likelihood of runs Y (runs, T, Q) under the graph's linear-Gaussian model (innovations form), per
    reading."""
    S, Q = M.S, M.Q
    GG = M.G @ M.G.T
    Gx = np.vstack([M.B1, np.eye(Q)])
    Pp = prior * Gx @ Gx.T
    runs, T, _ = Y.shape
    mp = np.zeros((runs, M.n))
    total, steady = 0.0, None
    for t in range(T):
        if steady is None:
            Sy = Pp[S:, S:] + s_obs * np.eye(Q)
            Kt = np.linalg.solve(Sy, Pp[S:, :]).T
            logdet = np.linalg.slogdet(Sy)[1]
            Si = np.linalg.inv(Sy)
            Pn = M.sandwich(Pp - Kt @ Pp[S:, :]) + sdyn(t + 1) * GG
            Pn = (Pn + Pn.T) / 2
            if t > 10 and np.abs(Pn - Pp).max() < tol * np.abs(Pn).max():
                steady = (Kt, logdet, Si)
            Pp = Pn
        else:
            Kt, logdet, Si = steady
        e = Y[:, t] - mp[:, S:]
        total += -0.5 * (runs * (logdet + Q * np.log(2 * np.pi)) + np.einsum("rq,qp,rp->", e, Si, e))
        mp = M.apply((mp + e @ Kt.T).T).T + M.f
    return total / (runs * T * Q)


def check(seed, k, q, evals, grid):
    cfg = config.load(CONFIGS / "p1c.toml")
    p = cfg["p1c"]
    S_ = world({**cfg, "p0": p}, seed, k, q)
    rc, lam = closed(S_, choose=False)
    lg, ntr, b, X = S_["lg"], S_["ntr"], S_["b"], S_["X"]
    sig2, prior, T = S_["sigma"] ** 2, p["amplitude"] ** 2, X.shape[1]
    prof0 = profile(with_readout(lg, rc), X[:ntr], b)
    shape = prof0 / prof0[-1]
    out = {"seed": seed, "layout": k, "q": q, "clamped": score_one(S_, S_["yhat_graph"][ntr:])[0]}
    if evals:                                                           # (a)
        arm = {"name": "full", "how": "full", "learn_obs": False, "obs_start": 1.0, "dyn_start": 1.0, "accel": True,
               "evals": evals}
        out["long"] = em_arm(S_, lg, rc, lam, prof0, arm)
    out["grid"] = []
    for f in grid:                                                      # (b)
        t0 = time.time()
        sd = (lambda t, s=f * sig2: s * (shape[t] if 1 <= t < len(shape) - 1 else 1.0))
        r = rc.copy()
        for it in range(40):
            cov = covariances(Model(lg, r), sd, sig2, prior, b, T)
            _, ms = means(cov, X[:ntr], b=b)
            r2 = mstep(cov, ms, X[:ntr], b, lam, "full", False)[0]
            done = np.abs(r2 - r).max() < 1e-6 * max(np.abs(r).max(), 1e-12)
            r = r2
            if done:
                break
        cov = covariances(Model(lg, r), sd, sig2, prior, b, T)
        pr, _ = means(cov, X[ntr:], smooth=False)
        out["grid"].append({"s_dyn": f, "ratio": score_one(S_, pr)[0], "steps": it + 1,
                            "loglik": loglik(Model(lg, r), sd, sig2, prior, X[:ntr]), "seconds": time.time() - t0})
    clean = S_["clean"]                                                 # (c)
    F = with_one(tanks(lg, clean))
    rcl = np.linalg.lstsq(F[:, b:-1].reshape(-1, F.shape[-1]), clean[:, b + 1:].reshape(-1), rcond=None)[0]
    res = clean[:, b + 1:] - F[:, b:-1] @ rcl
    e = res - res.mean(1, keepdims=True)
    sd0 = float((res ** 2).mean())
    out["clean_fit"] = {"residual": sd0 / sig2, "autocorrelation": {
        lag: float((e[:, lag:] * e[:, :e.shape[1] - lag]).mean() / (e * e).mean()) for lag in (1, 2, 5, 10, 20)},
        "trajectory": []}
    for m in (1, 10, 100):
        cov = covariances(Model(lg, rcl), lambda t, s=m * sd0: s, sig2, prior, b, T)
        pr, _ = means(cov, X[ntr:], smooth=False)
        out["clean_fit"]["trajectory"].append({"times_residual": m, "ratio": score_one(S_, pr)[0],
                                               "loglik": loglik(Model(lg, rcl), lambda t, s=m * sd0: s, sig2, prior,
                                                                X[:ntr])})
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    print(json.dumps(check(int(a[0]), int(a[1]), float(a[2]), int(a[3]), [float(v) for v in a[4:]]), default=float))
