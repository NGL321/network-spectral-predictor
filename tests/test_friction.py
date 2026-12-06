"""Friction in the world (Part 3's S9): gamma = 0 leaves the undamped world as it was; with friction the same for every
body each mode decays at gamma / 2, and the damped time-symmetric relation holds exactly."""

import numpy as np
from scipy.linalg import expm

from nsp import reservoir as rs
from nsp import sheaf
from nsp.world import World

W = World(omega0=2.0, kappa=1.0, dt=0.05, d=2)


def _layout(seed=0, n=6):
    rng = np.random.default_rng(seed)
    P = sheaf.layout(n, rng, 2.0, 0.45)
    return P, sheaf.add_chords(P, sheaf.angular_ring(P), 2, rng)


def test_undamped_world_unchanged():
    P, edges = _layout()
    A = sheaf.generator(W, P, edges)
    n = len(P)
    rates = rs.rate_index(n)
    assert np.all(A[np.ix_(rates, rates)] == 0.0)                     # no friction: rates do not feed rates
    assert np.array_equal(A, sheaf.generator(W, P, edges, gammas=np.zeros(n)))
    assert np.array_equal(A, sheaf.generator(W, P, edges, omegas=np.full(n, W.omega0)))


def test_uniform_friction_decays_every_mode_at_half_gamma():
    P, edges = _layout(1)
    g = 0.3
    Wg = W.with_(gamma=g)
    A = sheaf.generator(Wg, P, edges)
    assert np.allclose(np.linalg.eigvals(A).real, -g / 2)              # every mode underdamped here
    assert np.allclose(A, sheaf.generator(W, P, edges, gammas=np.full(len(P), g)))
    mu = np.linalg.eigvals(sheaf.exact_step(Wg, P, edges))
    assert np.allclose(np.abs(mu), np.exp(-g * W.dt / 2))


def test_per_body_friction_sits_on_each_body_alone():
    P, edges = _layout(2)
    n = len(P)
    ga = np.linspace(0.0, 0.2, n)
    A = sheaf.generator(W, P, edges, gammas=ga)
    A0 = sheaf.generator(W, P, edges)
    D = A - A0
    rates = rs.rate_index(n)
    assert np.allclose(D[np.ix_(rates, rates)], -np.diag(np.repeat(ga, 2)))
    D[np.ix_(rates, rates)] = 0.0
    assert np.all(D == 0.0)


def test_damped_time_symmetric_relation_is_exact():
    """x(t + L) + beta x(t - L) = 2 sqrt(beta) cos(sqrt(K - gamma^2 / 4) L dt) x(t), beta = e^{-gamma L dt}, for every
    trajectory of a world whose friction is the same for every body: the relation S9's damped fit uses."""
    P, edges = _layout(3)
    n, L, g = len(P), 8, 0.3
    Wg = W.with_(gamma=g)
    A = sheaf.generator(Wg, P, edges)
    pos, rates = rs.position_index(n), rs.rate_index(n)
    K = -A[np.ix_(rates, pos)]                                          # the stiffness: pendulums and springs
    Phi = sheaf.exact_step(Wg, P, edges)
    fwd, back = np.linalg.matrix_power(Phi, L), np.linalg.inv(np.linalg.matrix_power(Phi, L))
    beta = np.exp(-g * L * W.dt)
    ev, V = np.linalg.eigh(K - g**2 / 4 * np.eye(2 * n))
    M = V @ np.diag(2 * np.sqrt(beta) * np.cos(np.sqrt(ev) * L * W.dt)) @ V.T
    assert np.allclose(fwd[pos] + beta * back[pos], M @ np.eye(4 * n)[pos], atol=1e-10)
    # and the undamped one is the time-symmetric relation itself
    Phi0 = sheaf.exact_step(W, P, edges)
    K0 = -sheaf.generator(W, P, edges)[np.ix_(rates, pos)]
    ev0, V0 = np.linalg.eigh(K0)
    M0 = V0 @ np.diag(2 * np.cos(np.sqrt(ev0) * L * W.dt)) @ V0.T
    f0 = np.linalg.matrix_power(Phi0, L)
    assert np.allclose(f0[pos] + np.linalg.inv(f0)[pos], M0 @ np.eye(4 * n)[pos], atol=1e-10)
    assert np.allclose(expm(sheaf.generator(W, P, edges) * W.dt), Phi0)
