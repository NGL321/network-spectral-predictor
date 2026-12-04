"""The nonlinear readouts: exact gradients, they fit what a linear map cannot, and dead units are counted right."""

import numpy as np
import pytest

from nsp import neural as nn


@pytest.mark.parametrize("kind", ["relu", "leaky"])
def test_mlp_gradients_match_finite_differences(kind):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(40, 5)), rng.normal(size=(40, 2))
    m = nn.MLP(units=7, kind=kind, slope=0.1)
    m.init(5, 2, rng)
    m.params["b1"] += 0.3                           # keep pre-activations away from the kink
    _, g = m.loss_and_grads(X, Y)
    h = 1e-6
    for k, P in m.params.items():
        for idx in [tuple(rng.integers(0, s) for s in P.shape) for _ in range(5)]:
            old = P[idx]
            P[idx] = old + h
            up = m.loss_and_grads(X, Y)[0]
            P[idx] = old - h
            down = m.loss_and_grads(X, Y)[0]
            P[idx] = old
            assert np.isclose(g[k][idx], (up - down) / (2 * h), rtol=1e-4, atol=1e-8), (k, idx)


def test_nonlinear_readouts_fit_what_a_linear_map_cannot():
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, size=(4000, 3))
    Y = (np.sin(X[:, 0]) + X[:, 1] ** 2 - 0.5 * X[:, 0] * X[:, 2])[:, None]
    Xt = rng.uniform(-2, 2, size=(1000, 3))
    Yt = (np.sin(Xt[:, 0]) + Xt[:, 1] ** 2 - 0.5 * Xt[:, 0] * Xt[:, 2])[:, None]
    lin = np.linalg.lstsq(np.hstack([X, np.ones((len(X), 1))]), Y, rcond=None)[0]
    e_lin = ((np.hstack([Xt, np.ones((len(Xt), 1))]) @ lin - Yt) ** 2).mean()
    rf = nn.RandomFeatures(units=200, kind="relu").fit(X, Y)
    e_rf = ((rf.predict(Xt) - Yt) ** 2).mean()
    mlp = nn.MLP(units=64, kind="relu", epochs=150, patience=20, lr=3e-3, batch=256).fit(X[:3200], Y[:3200], X[3200:], Y[3200:])
    e_mlp = ((mlp.predict(Xt) - Yt) ** 2).mean()
    assert e_rf < 0.05 * e_lin and e_mlp < 0.05 * e_lin


def test_dead_units_are_counted_and_leaky_units_still_learn():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 4))
    m = nn.MLP(units=10, kind="relu")
    m.init(4, 1, rng)
    m.scaler = nn.Standardizer.fit(X)
    m.params["b1"][:4] = -50.0                       # four units that no input can switch on
    assert m.never_active(X) == pytest.approx(0.4)
    _, g = m.loss_and_grads(m.scaler(X), rng.normal(size=(500, 1)))
    assert np.all(g["W1"][:, :4] == 0)               # dead: no gradient reaches them
    m.kind = "leaky"
    _, g = m.loss_and_grads(m.scaler(X), rng.normal(size=(500, 1)))
    assert np.all(np.abs(g["W1"][:, :4]).sum(0) > 0)  # leaky: they still learn
