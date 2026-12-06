"""Subspace identification (Part 3, S6): the black box the graph is compared with."""

import numpy as np

from nsp import subspace as sub


def _system(rng, n=6, m=3, runs=20, T=600, q=1.0, r=0.1):
    """A random stable system: x(t+1) = A x(t) + w, y = C x + v. Returns Y, and the exact steady Kalman predictor's
    one-step predictions."""
    ev = rng.uniform(0.6, 0.95, n // 2) * np.exp(1j * rng.uniform(0.2, 1.5, n // 2))
    blocks = [np.array([[z.real, -z.imag], [z.imag, z.real]]) for z in ev]
    A0 = np.zeros((n, n))
    for i, blk in enumerate(blocks):
        A0[2 * i:2 * i + 2, 2 * i:2 * i + 2] = blk
    S = rng.normal(0.0, 1.0, (n, n))
    A = S @ A0 @ np.linalg.inv(S)
    C = rng.normal(0.0, 1.0, (m, n))
    X = np.zeros((runs, T, n))
    for t in range(1, T):
        X[:, t] = X[:, t - 1] @ A.T + rng.normal(0.0, np.sqrt(q), (runs, n))
    Y = X @ C.T + rng.normal(0.0, np.sqrt(r), (runs, T, m))
    from scipy.linalg import solve_discrete_are
    P = solve_discrete_are(A.T, C.T, q * np.eye(n), r * np.eye(m))
    K = A @ P @ C.T @ np.linalg.inv(C @ P @ C.T + r * np.eye(m))
    x = np.zeros((runs, n))
    pred = np.empty_like(Y)
    for t in range(T):
        x = x @ A.T + (Y[:, t] - x @ C.T) @ K.T
        pred[:, t] = x @ C.T
    return Y, pred


def test_the_canonical_correlations_count_the_states_and_the_model_predicts_as_the_exact_filter():
    rng = np.random.default_rng(0)
    Y, exact = _system(rng)
    corr = sub.correlations(Y[:16], 12, 12)
    assert sub.order_from(corr, 0.2) == 6                 # the fastest-decaying states correlate least
    model = sub.cva(Y[:16], 12, 12, 6)
    pred = sub.predict(model, Y[16:])
    burn = 100
    err = lambda p: float(((Y[16:, burn + 1:] - p[:, burn:-1]) ** 2).mean())
    assert err(pred) < 1.03 * err(exact[16:])
