"""Not a registered stage: the worked example behind Noah's frame of 9 December (hierarchical, dynamic mean field).

Learning a dynamics' noise variance from inferred states, static against dynamic. A slow AR(1) state seen through noisy
readings,

    x(t+1) = a x(t) + w,  w ~ N(0, q);        y(t) = x(t) + v,  v ~ N(0, R),

and q learned by EM from the smoothed path, its expected squared error E[(x(t+1) - a x(t))^2] taken four ways:

    point errors          the error between smoothed means only (what predictive coding's settled errors give)
    own variances         plus each tick's own posterior variance (a static mean field: one Gaussian per tick)
    own curvature         plus each tick's conditional variance 1/A_tt, the inverse of the energy's own curvature
                          (local: what a unit knows of itself)
    two-time covariance   plus the full posterior covariance of the pair, Var(x(t+1)) - 2a Cov(x(t+1), x(t))
                          + a^2 Var(x(t)) (the dynamic mean field: a Gaussian process over the path)

Run: python experiments/mf_precision_check.py
"""

from __future__ import annotations

import numpy as np

A_, Q_TRUE, R_, T_ = 0.99, 0.01, 1.0, 200_000


def simulate(seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros(T_)
    for t in range(1, T_):
        x[t] = A_ * x[t - 1] + rng.normal(0, np.sqrt(Q_TRUE))
    return x + rng.normal(0, np.sqrt(R_), T_)


def smooth(y, q, a=A_, R=R_):
    """Kalman filter and RTS smoother: smoothed means, variances, and lag-one covariances Cov(x(t+1), x(t) | y)."""
    T = len(y)
    mf, Pf, mp, Pp = np.empty(T), np.empty(T), np.empty(T), np.empty(T)
    m, P = 0.0, q / (1 - a * a)
    for t in range(T):
        mp[t], Pp[t] = m, P
        k = P / (P + R)
        m, P = m + k * (y[t] - m), (1 - k) * P
        mf[t], Pf[t] = m, P
        m, P = a * m, a * a * P + q
    ms, Ps, J = mf.copy(), Pf.copy(), np.zeros(T)
    for t in range(T - 2, -1, -1):
        J[t] = Pf[t] * a / Pp[t + 1]
        ms[t] = mf[t] + J[t] * (ms[t + 1] - mp[t + 1])
        Ps[t] = Pf[t] + J[t] ** 2 * (Ps[t + 1] - Pp[t + 1])
    return ms, Ps, J[:-1] * Ps[1:]


def update(y, q, rule, a=A_, R=R_):
    m, P, C1 = smooth(y, q, a, R)
    e2 = (m[1:] - a * m[:-1]) ** 2
    if rule == "point errors":
        return e2.mean()
    if rule == "own variances":
        return (e2 + P[1:] + a * a * P[:-1]).mean()
    if rule == "own curvature":
        att = 1 / R + (1 + a * a) / q                    # the energy's second derivative at an interior tick
        return (e2 + (1 + a * a) / att).mean()
    return (e2 + P[1:] - 2 * a * C1 + a * a * P[:-1]).mean()


if __name__ == "__main__":
    y = simulate()
    m, P, C1 = smooth(y, Q_TRUE)
    rho = (C1 / np.sqrt(P[1:] * P[:-1]))[1000:-1000].mean()
    print(f"true q = {Q_TRUE}; posterior variance {P[1000:-1000].mean():.4f}, lag-one posterior correlation {rho:.3f}")
    for rule in ("point errors", "own variances", "own curvature", "two-time covariance"):
        q, path = Q_TRUE, []
        with np.errstate(all="ignore"):
            for _ in range(12):
                q = update(y, q, rule)
                path.append(q)
        print(f"{rule:20s} from the truth, 12 EM steps: " + " ".join(f"{v:.3g}" for v in path))
