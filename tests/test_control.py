"""Action as inference (Part 3, S7): planning by lowering the energy ahead is linear-quadratic control."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nsp import control as ct
from nsp import pgraph as pg
from nsp import reservoir as rs
from nsp import sheaf


def _system(rng, D=5, m=2, o=3):
    F = rng.normal(0.0, 0.45, (D, D))
    B = rng.normal(0.0, 1.0, (D, m))
    c = rng.normal(0.0, 0.3, D)
    G = rng.normal(0.0, 1.0, (o, D))
    W = np.diag(rng.uniform(0.5, 2.0, o))
    xstar = rng.normal(0.0, 1.0, o)
    Rc = 0.7 * np.eye(m)
    return F, B, c, G, W, xstar, Rc


def test_planning_h_ticks_ahead_is_the_exact_minimiser_of_their_energy():
    """The receding-horizon policy's first command is the least-squares minimiser of the H ticks' goal and command
    costs, written out whole (the predicted states linear in the commands)."""
    rng = np.random.default_rng(0)
    F, B, c, G, W, xstar, Rc = _system(rng)
    D, m = B.shape
    Qc, q = ct.goal_terms(G, W, xstar)
    s0 = rng.normal(0.0, 1.0, D)
    for H in (1, 3, 7):
        K, k = ct.plan(F, B, c, Qc, q, Rc, H)
        # s_j = F^j s0 + sum_{i<j} F^{j-1-i} (B u_i + c), j = 1..H
        rows, rhs = [], []
        Wh, Rh = np.linalg.cholesky(W).T, np.linalg.cholesky(Rc).T
        for j in range(1, H + 1):
            A = np.zeros((D, H * m))
            free = np.linalg.matrix_power(F, j) @ s0
            for i in range(j):
                Fp = np.linalg.matrix_power(F, j - 1 - i)
                A[:, i * m:(i + 1) * m] = Fp @ B
                free = free + Fp @ c
            rows.append(Wh @ G @ A)
            rhs.append(Wh @ (xstar - G @ free))
        for i in range(H):
            A = np.zeros((m, H * m))
            A[:, i * m:(i + 1) * m] = Rh
            rows.append(A)
            rhs.append(np.zeros(m))
        U = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        assert np.allclose(-K @ s0 + k, U[:m], atol=1e-9)


def test_the_unbounded_plan_holds_the_best_equilibrium_and_is_the_long_plans_limit():
    rng = np.random.default_rng(1)
    F, B, c, G, W, xstar, Rc = _system(rng)
    Qc, q = ct.goal_terms(G, W, xstar)
    K, k = ct.regulator(F, B, c, Qc, q, Rc)
    s_eq, u_eq = ct.equilibrium(F, B, c, G, W, xstar, Rc)
    assert np.allclose(s_eq, F @ s_eq + B @ u_eq + c, atol=1e-10)
    assert np.allclose(k, u_eq + K @ s_eq, atol=1e-8)            # u = u_eq - K (s - s_eq)
    K400, k400 = ct.plan(F, B, c, Qc, q, Rc, 400)
    assert np.allclose(K400, K, atol=1e-8) and np.allclose(k400, k, atol=1e-7)


def _pushed_world(rng, n=4, T=200, runs=6):
    from nsp import config, sphere
    P = sheaf.layout(n, rng, 2.0, 0.45)
    edges = [tuple(sorted(e)) for e in sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)]
    w = config.world_from({"world": {"omega0": 2.0, "kappa": 1.0, "dt": 0.05, "d": 2}})
    pushed = [0, 2]
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, pushed)
    Ucmd = rng.normal(0.0, 0.05, (runs, T - 1, 4))
    X = rs.simulate_driven(Phi, Gam, sphere.initial_states(n, runs, 0.1, rng, w.omega0), Ucmd, 1e-7, rng)
    Y = X[..., rs.position_index(n)].reshape(runs, T, n, 2) + rng.normal(0.0, 1e-3, (runs, T, n, 2))
    U = np.zeros((runs, n, 2, T))
    for j, v in enumerate(pushed):
        U[:, v, :, :-1] = Ucmd[:, :, 2 * j:2 * j + 2].transpose(0, 2, 1)
    return w, P, edges, pushed, Phi, Gam, Ucmd, Y, U


def test_the_graph_run_tick_by_tick_with_its_commands_is_its_teacher_forced_pass():
    """Every copy sensed, the stepwise filter's state holds the readings and its prediction is the teacher-forced
    pass's; the control form (F, B, c) carries a state and a command to the next tick's prediction. All on the tank
    states that can move: the command tanks of copies never pushed are dropped, exactly."""
    from nsp import pgraph_ss as ss
    rng = np.random.default_rng(2)
    _, P, edges, pushed, _, _, _, Yn, Un = _pushed_world(rng)
    runs, n, T = Yn.shape[0], len(P), Yn.shape[1]
    Y = torch.from_numpy(Yn.transpose(0, 2, 3, 1).copy())
    U = torch.from_numpy(Un)
    mus = rs.Tank.with_ringing(3, [40.0], 20.0).mus + (0j,)
    g = pg.Graph.make(pg.Spec.build(n, edges, "diff"), n, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now",
                      mu=math.inf, commands=True)
    g.params = pg.granger_init(g, Y, slice(0, runs), 20, rng, U)
    with torch.no_grad():
        out = g.forward(Y, slice(0, runs), 20, U=U)
    lg = ss.linear_graph(g, out["Rv"])
    Xq, Uq = Y.numpy().reshape(runs, 2 * n, T), Un.reshape(runs, 2 * n, T)
    teacher = ss.teacher_forced(lg, Xq, Uq)
    actuated = [2 * v + i for v in pushed for i in range(2)]
    keep = ss.commanded(lg, actuated)
    assert keep.sum() == lg.S - (2 * n - len(actuated)) * lg.N         # the copies never pushed lose their command tanks
    lg = ss.restrict(lg, keep)
    F, B, c, _ = ct.control_form(lg, actuated)
    f = ct.GraphFilter(lg, np.ones(2 * n, bool), 1e-6, 1e-2, T, runs, actuated)
    S = lg.S
    for t in range(T - 1):
        s = f.observe(Xq[:, :, t])
        assert np.allclose(s[:, S:], Xq[:, :, t], atol=1e-12)
        nxt = s @ F.T + Uq[:, actuated, t] @ B.T + c                  # s(t+1) before the readings of t + 1
        assert np.allclose(nxt[:, S:], teacher[:, :, t], atol=1e-10)
        f.command(Uq[:, actuated, t])


def test_the_true_filter_run_tick_by_tick_is_the_exact_partial_filter_with_known_pushes():
    rng = np.random.default_rng(3)
    w, P, _, _, Phi, Gam, Ucmd, Y, _ = _pushed_world(rng)
    runs, T, n = Y.shape[0], Y.shape[1], len(P)
    sensed = np.ones(2 * n, bool)
    sensed[2:4] = False
    C_all, Qn = rs._observe_and_jolt(4 * n, 1e-7)
    P0 = rs.initial_covariance(n, 0.1, w.omega0)
    Yf = Y.reshape(runs, T, -1)
    Ufull = np.concatenate([Ucmd, np.zeros((runs, 1, 4))], 1)
    Xf, _, _ = rs.kalman_partial(Phi, 1e-7, 1e-6, P0, Yf, sensed, Gam, Ufull)
    f = ct.TrueFilter(Phi, Gam, C_all[sensed], Qn, 1e-6, P0, T, runs)
    for t in range(T):
        assert np.allclose(f.observe(Yf[:, t, sensed]), Xf[:, t], atol=1e-12)
        f.command(Ufull[:, t])


def test_planning_through_the_tank_structure_is_the_dense_recursion():
    """F = Ablk + U W^T (tanks plus a low-rank remainder): every horizon's policy computed without forming F matches
    the dense recursion's, and one backward pass holds every horizon's plan."""
    rng = np.random.default_rng(4)
    N, G, r, Q, m = 3, 4, 5, 2, 2
    Wc = rng.normal(0.0, 0.4, (N, N))
    D = G * N + Q
    U, W = rng.normal(0.0, 0.3, (D, r)), rng.normal(0.0, 0.3, (D, r))
    st = ct.TankStructure(Wc, G, U, W)
    F = st.dense()
    assert np.allclose(F[:G * N, :G * N], np.kron(np.eye(G), Wc) + (U @ W.T)[:G * N, :G * N])
    B = rng.normal(0.0, 1.0, (D, m))
    c = rng.normal(0.0, 0.2, D)
    Gs = np.zeros((Q, D))
    Gs[:, G * N:] = np.eye(Q)
    Qc, q = ct.goal_terms(Gs, np.eye(Q), rng.normal(0.0, 1.0, Q))
    dense = ct.backward(F, B, c, Qc, q, 0.5 * np.eye(m), 12)
    fast = ct.backward(F, B, c, Qc, q, 0.5 * np.eye(m), 12, st)
    for (K1, k1), (K2, k2) in zip(dense, fast):
        assert np.allclose(K1, K2, atol=1e-10) and np.allclose(k1, k2, atol=1e-10)
    K5, k5 = ct.plan(F, B, c, Qc, q, 0.5 * np.eye(m), 5)
    assert np.allclose(dense[4][0], K5) and np.allclose(dense[4][1], k5)


def test_the_graphs_model_is_its_tank_structure():
    from nsp import pgraph_ss as ss
    rng = np.random.default_rng(5)
    _, P, edges, pushed, _, _, _, Yn, Un = _pushed_world(rng, T=120, runs=4)
    runs, n, T = Yn.shape[0], len(P), Yn.shape[1]
    Y = torch.from_numpy(Yn.transpose(0, 2, 3, 1).copy())
    mus = rs.Tank.with_ringing(3, [40.0], 20.0).mus + (0j,)
    g = pg.Graph.make(pg.Spec.build(n, edges, "diff"), n, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now",
                      mu=math.inf, commands=True)
    g.params = pg.granger_init(g, Y, slice(0, runs), 20, rng, torch.from_numpy(Un))
    with torch.no_grad():
        out = g.forward(Y, slice(0, runs), 20, U=torch.from_numpy(Un))
    lg = ss.linear_graph(g, out["Rv"])
    lg = ss.restrict(lg, ss.commanded(lg, [2 * v + i for v in pushed for i in range(2)]))
    assert np.allclose(ct.tank_structure(lg).dense(), ss.model(lg)[0], atol=1e-14)
