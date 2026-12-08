"""Tanks, frames, lenses and references for the R series."""

import numpy as np

from nsp import reservoir as rs
from nsp import sheaf
from nsp.world import World


def _layout(seed=0, n=5):
    rng = np.random.default_rng(seed)
    P = sheaf.layout(n, rng)
    return P, sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng), rng


def test_diffusive_tank_is_a_bank_of_normalised_exponential_filters():
    tank = rs.Tank.diffusive(4)
    y = np.random.default_rng(1).normal(size=(50, 1))
    F = tank.run(y)[:, 0, :]
    assert np.allclose(F[:, 0], y[:, 0])
    for k, mu in enumerate(tank.mus):
        mu = mu.real
        explicit = [sum((1 - mu) * mu**j * y[t - 1 - j, 0] for j in range(t)) for t in range(50)]
        assert np.allclose(F[:, 1 + k], explicit)


def test_wave_tank_rings_and_keeps_both_parts():
    tank = rs.Tank.wave([8.0, 8.0], [0.0, 0.3])
    assert tank.features == 1 + 2 + 1
    K = tank.kernels(40)
    mu = np.exp(-1 / 8 + 0.3j)
    j = np.arange(1, 40)
    assert np.allclose(K[2, 1:], ((1 - abs(mu)) * mu ** (j - 1)).real)
    assert np.allclose(K[3, 1:], ((1 - abs(mu)) * mu ** (j - 1)).imag)


def test_frames_are_rotations_along_each_bodys_main_spring_axis():
    P, edges, _ = _layout()
    R = rs.spring_frames(P, edges)
    for v in range(len(P)):
        assert np.allclose(R[v].T @ R[v], np.eye(2)) and np.isclose(np.linalg.det(R[v]), 1.0)
    S = np.zeros((2, 2))
    for (u, v), ax in zip(edges, sheaf.axes(P, edges)):
        if 0 in (u, v):
            S += np.outer(ax, ax)
    top = np.linalg.eigh(S)[1][:, -1]
    assert np.isclose(abs(top @ R[0][:, 0]), 1.0)


def test_shared_readout_is_the_same_with_or_without_frames():
    P, edges, rng = _layout(2)
    n = len(P)
    L = sheaf.sheaf_laplacian(P, edges)
    tank = rs.Tank.diffusive(3)
    Y = rng.normal(size=(3, 60, n, 2))
    R = rs.spring_frames(P, edges)
    F_world = tank.run(Y, axis=1)
    F_frame = tank.run(rs.to_frames(Y, R), axis=1)
    Lf = rs.laplacian_in_frames(L, R)
    w0 = rs.fit_shared(F_world[:, :-1], Y[:, 1:], L)
    w1 = rs.fit_shared(F_frame[:, :-1], rs.to_frames(Y, R)[:, 1:], Lf)
    p0 = rs.predict_shared(F_world[:, :-1], L, w0)
    p1 = rs.from_frames(rs.predict_shared(F_frame[:, :-1], Lf, w1), R)
    assert np.allclose(w0, w1) and np.allclose(p0, p1)


def test_a_delay_tank_with_one_hop_lenses_recovers_the_exact_predictor():
    """Small swings, positions only, no noise: q(t+1) = 2 cos(dt Omega) q(t) - q(t-1), one hop to first order."""
    P, edges, rng = _layout(3)
    n = len(P)
    w = World(d=2)
    X = sheaf.simulate_exact(w, P, edges, [(200, None)], rng.normal(0, 0.1, (4, 4 * n)))
    Y = X[..., rs.position_index(n)].reshape(4, 201, n, 2)
    tank = rs.Tank((0j,))  # mu = 0: the trace is y(t - 1), a delay line
    F = tank.run(Y, axis=1)
    L = sheaf.sheaf_laplacian(P, edges)
    wts = rs.fit_shared(F[:, 1:-1], Y[:, 2:], L)
    pred = rs.predict_shared(F[:, 1:-1], L, wts)
    rel = np.sqrt(((pred - Y[:, 2:]) ** 2).mean() / (Y**2).mean())
    assert rel < 1e-5
    a, b, c_ = wts[0], wts[1], wts[2]
    assert np.isclose(b, -1.0, atol=1e-4) and np.isclose(a, 2 - (w.dt * w.omega0) ** 2, atol=1e-4)
    assert np.isclose(c_, -w.kappa * w.dt**2, rtol=0.05)


def test_kalman_oracle_innovations_match_their_predicted_size():
    P, edges, rng = _layout(4, n=3)
    w = World(d=2)
    Phi = sheaf.exact_step(w, P, edges)
    q, s2 = 1e-6, 1e-6
    X = rs.simulate_noisy(Phi, rng.normal(0, 0.1, (40, 12)), 600, q, rng)
    Y = X[..., rs.position_index(3)] + rng.normal(0, np.sqrt(s2), (40, 601, 6))
    K, C, _, S = rs.kalman_oracle(Phi, q, s2)
    _, pred = rs.kalman_run(Phi, K, C, Y)
    res = Y[:, 201:] - pred[:, 200:-1]
    assert np.allclose(np.var(res), np.trace(S) / 6, rtol=0.05)


def test_exact_kalman_matches_its_expected_error_beats_the_steady_state_early_and_settles_into_it():
    P, edges, rng = _layout(4, n=3)
    w = World(d=2)
    Phi = sheaf.exact_step(w, P, edges)
    q, s2, amp = 1e-6, 1e-6, 0.1
    P0 = rs.initial_covariance(3, amp, w.omega0)
    X = rs.simulate_noisy(Phi, rng.normal(size=(300, 12)) * np.sqrt(np.diag(P0)), 500, q, rng)
    clean = X[..., rs.position_index(3)]
    Y = clean + rng.normal(0, np.sqrt(s2), clean.shape)
    _, pred, mse = rs.kalman_exact(Phi, q, s2, P0, Y)
    err = ((pred[:, :-1] - clean[:, 1:]) ** 2).mean(axis=(0, 2))          # per step, against the clean next tilt
    assert np.isclose(err.mean(), mse[:-1].mean(), rtol=0.05)
    K, C, Pss, _ = rs.kalman_oracle(Phi, q, s2)
    _, pss = rs.kalman_run(Phi, K, C, Y)
    err_ss = ((pss[:, :-1] - clean[:, 1:]) ** 2).mean(axis=(0, 2))
    assert err[:50].mean() < 0.5 * err_ss[:50].mean()                       # the steady-state filter starts badly
    assert np.isclose(mse[-1], np.trace(C @ Pss @ C.T) / 6, rtol=1e-3)     # and the exact one settles into it


def test_spectral_periods_find_a_sinusoids_period_and_ringing_tanks_count_their_features():
    t = np.arange(800)
    phases = np.random.default_rng(2).uniform(0, 2 * np.pi, (6, 1))
    Y = np.sin(2 * np.pi * t / 50 + phases)[..., None]                       # (runs, T, 1), a period of 50 ticks
    assert np.allclose(rs.spectral_periods(Y, axis=1), 50, rtol=0.03)
    tank = rs.Tank.with_ringing(7, [40, 50, 60], 32)
    assert tank.features == 1 + 7 + 2 * 3 and tank.ringing.sum() == 3
    assert np.allclose(np.abs(tank.mus[7:]), np.exp(-1 / 32))
    assert np.allclose(rs.Tank.diffusive(3, ratio=np.sqrt(2)).mus, np.exp(-1 / np.array([1, np.sqrt(2), 2])))


def test_gaussian_te_is_half_the_log_variance_ratio():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(20000, 1)) * 2.0
    b = rng.normal(size=(20000, 1))
    assert np.isclose(rs.gaussian_te(a, b), 0.5 * np.log(4.0), atol=0.02)


def test_the_partial_kalman_filter_with_every_tilt_sensed_is_the_exact_one_and_hiding_a_body_costs():
    from nsp import config, sheaf, sphere
    rng = np.random.default_rng(31)
    P = sheaf.layout(4, rng, 2.0, 0.45)
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)
    w = config.world_from({"world": {"omega0": 2.0, "kappa": 1.0, "dt": 0.05, "d": 2}})
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(4, 0.1, w.omega0)
    X = rs.simulate_noisy(Phi, sphere.initial_states(4, 6, 0.1, rng, w.omega0), 299, 1e-7, rng)
    Y = X[..., rs.position_index(4)] + rng.normal(0.0, 1e-3, X[..., rs.position_index(4)].shape)
    full = rs.kalman_exact(Phi, 1e-7, 1e-6, P0, Y)
    part = rs.kalman_partial(Phi, 1e-7, 1e-6, P0, Y, np.ones(8, bool))
    for a, b in zip(full, part):
        assert np.allclose(a, b, atol=1e-14)
    sensed = np.ones(8, bool)
    sensed[2:4] = False                                    # body 1's two tilts
    _, pred, mse = rs.kalman_partial(Phi, 1e-7, 1e-6, P0, Y, sensed)
    assert mse[-1] > full[2][-1]                           # hiding a body costs the sensed predictions
    clean = X[:, 1:, rs.position_index(4)]
    err_hidden = ((pred[:, 100:-1, ~sensed] - clean[:, 100:, ~sensed]) ** 2).mean()
    assert err_hidden < 0.5 * clean[:, 100:, ~sensed].var()   # and the hidden body is tracked through its springs
