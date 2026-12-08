"""The predictive graph (Part 2): reservoirs as filters, ON/OFF pairs, edges, messages and learning."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nsp import pgraph as pg  # noqa: E402
from nsp import reservoir as rs  # noqa: E402
from nsp import sheaf  # noqa: E402


def test_fft_filter_is_the_recurrence_for_random_and_designed_reservoirs():
    rng = np.random.default_rng(0)
    T, c = 200, 3
    A = rng.normal(size=(T, c))
    mus = rs.Tank.with_ringing(4, [30.0, 12.0], 16.0).mus + (0j,)
    leaky = pg.LinearReservoir.join(pg.LinearReservoir.taps(c), pg.LinearReservoir.leaky(16, c, 0.1, rng))
    for res in (pg.LinearReservoir.random(20, c, 0.9, rng), pg.LinearReservoir.tank(c, mus), leaky):
        G = pg.spectra([res], T)
        fast = pg.filt(torch.from_numpy(A.T[None, None]), G)[0, 0].numpy().T
        assert np.allclose(fast, res.run(A), atol=1e-12)
    # a tank filters channel by channel: the cheap path gives the same states
    by_channel = pg.filt(torch.from_numpy(A.T[None, None]), pg.tank_spectra(mus, 1, T))[0, 0].numpy().T
    assert np.allclose(by_channel, pg.LinearReservoir.tank(c, mus).run(A), atol=1e-12)


def test_designed_reservoir_reproduces_the_part_1_tank():
    """The tank of Part 1 summarises y up to t - 1; the reservoir's version includes y(t): one step ahead of it."""
    rng = np.random.default_rng(1)
    y = rng.normal(size=120)
    tank = rs.Tank.with_ringing(5, [25.0], 20.0)
    old = tank.run(y)                    # (T, features): y(t), then Re z for every mode, then Im z for the ringing one
    res = pg.LinearReservoir.tank(1, tank.mus).run(y[:, None])   # states: the 5 decays, then the ringing (Re, Im)
    assert np.allclose(res[:-1, :5], old[1:, 1:6], atol=1e-12)
    assert np.allclose(res[:-1, 5], old[1:, 6], atol=1e-12)
    assert np.allclose(res[:-1, 6], old[1:, 7], atol=1e-12)


def test_on_off_pair_loses_nothing():
    z = torch.linspace(-2, 2, 9)[None, :]
    pair = pg.onoff(z, 0)
    assert torch.allclose(pair[0] - pair[1], z[0])
    assert torch.all(pair >= 0)


def test_tied_messages_of_exact_stretches_are_half_the_sheaf_laplacian():
    """Tied edges reading each spring's stretch along its axis, and predicting it perfectly, send the sheaf's pull."""
    rng = np.random.default_rng(2)
    P = sheaf.layout(5, rng, 2.0, 0.45)
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)
    spec = pg.Spec.build(5, edges, "tied")
    n_ax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    t = lambda x: torch.from_numpy(np.asarray(x, float))
    p = pg.Params(t(n_ax[:, None, :]), t(-n_ax[:, None, :]), t(np.zeros((spec.m, 0, 2))), t(np.zeros((spec.m, 0, 2))),
                  t(np.zeros((spec.m, 2, 1))), t(np.zeros((spec.m, 2, 1))))
    y = rng.normal(size=(1, 5, 2, 4))
    s = pg.edge_states(spec, p, t(y))
    M = pg.messages(spec, p, s).numpy()
    L = sheaf.sheaf_laplacian(P, [tuple(e) for e in spec.ends])
    want = (L @ y[0].reshape(10, 4)).reshape(5, 2, 4)  # bodies x directions, as the Laplacian orders them
    assert np.allclose(M[0], 0.5 * want, atol=1e-12)


def test_ridge_readout_matches_least_squares():
    rng = np.random.default_rng(3)
    F = rng.normal(size=(2, 1, 6, 50))
    Y = rng.normal(size=(2, 1, 2, 50))
    R = pg.ridge(torch.from_numpy(F), torch.from_numpy(Y), 1e-12)[0].numpy()
    A = F[:, 0].transpose(0, 2, 1).reshape(-1, 6)
    want = np.linalg.lstsq(A, Y[:, 0].transpose(0, 2, 1).reshape(-1, 2), rcond=None)[0]
    assert np.allclose(R, want, atol=1e-8)


def test_learning_the_edge_lowers_the_held_out_energy_of_two_coupled_bodies():
    """Two bodies, one spring: body 1's next reading depends on body 0's. The edge should learn to carry it."""
    rng = np.random.default_rng(4)
    T, runs = 300, 6
    Y = np.zeros((runs, 2, 2, T))
    for t in range(2, T):
        Y[..., t] = 1.6 * Y[..., t - 1] - 0.8 * Y[..., t - 2] + rng.normal(0, 0.1, (runs, 2, 2))
        Y[:, 1, :, t] += 0.5 * Y[:, 0, :, t - 1] * np.array([1.0, 0.0])
    Y = torch.from_numpy(Y)
    spec = pg.Spec.build(2, [(0, 1)], "free")
    g = pg.Graph.make(spec, 2, 2, T, rng, kind="leaky", vertex_units=24, edge_units=8, share=False)
    fit, val = slice(0, 4), slice(4, 6)
    with torch.no_grad():
        before = float(pg.energy(Y, g.forward(Y, fit, 30)["yhat"], val, 30))
    out = pg.train(g, Y, fit, val, 30, steps=60, lr=0.05)
    assert out["best"] < before
    imp = pg.edge_importance(g, Y, fit, val, 30)
    into_1 = int(np.flatnonzero(spec.ends[:, 1] == 1)[0])
    assert imp[into_1] > imp[1 - into_1]


def test_stepping_one_tick_at_a_time_reproduces_the_teacher_forced_pass():
    rng = np.random.default_rng(5)
    T, runs, n = 120, 3, 3
    Y = rng.normal(size=(runs, n, 2, T)).cumsum(-1) * 0.1
    mus = rs.Tank.with_ringing(3, [20.0], 10.0).mus + (0j,)
    cases = [(config, rb, kind, False) for config, rb in (("free", 1), ("pair", 0), ("tied", 0))
             for kind in ("tank", "leaky")]
    cases += [("free", 0, "tank", True), ("pair", 0, "leaky", True), (None, 0, "tank", False), (None, 0, "tank", True)]
    for config, rb, kind, split in cases:
        spec = None if config is None else pg.Spec.build(n, [(0, 1), (1, 2)], config, rb=rb)
        g = pg.Graph.make(spec, n, 2, T, rng, kind=kind, tank_mus=mus, vertex_units=10, edge_units=6, split=split)
        with torch.no_grad():
            out = g.forward(torch.from_numpy(Y), slice(0, runs), 10)
        st = pg.Stepper(g, out)
        st.reset(runs)
        preds = np.stack([st.step(Y[..., t]) for t in range(T)], -1)            # (runs, n, 2, T)
        assert np.allclose(preds, out["yhat"].numpy(), atol=1e-9), (config, kind, split)


def test_split_vertices_share_one_readout_across_directions_and_count_their_numbers():
    """A split graph predicts each direction from that direction's reading and message alone, with one readout for
    every direction of every vertex; its readout is a quarter the size of a whole vertex's (d = 2)."""
    rng = np.random.default_rng(6)
    T, runs, n = 80, 2, 3
    mus = rs.Tank.with_ringing(3, [20.0], 10.0).mus + (0j,)      # 3 decays, 1 ringing, the current input: 6 states
    spec = pg.Spec.build(n, [(0, 1), (1, 2)], "free")
    whole = pg.Graph.make(spec, n, 2, T, rng, tank_mus=mus)
    split = pg.Graph.make(spec, n, 2, T, rng, tank_mus=mus, split=True)
    split.params = whole.params
    assert pg.count_parameters(whole) == {"gradient": 4 * 6, "readouts": (2 * 8 * 6 + 1) * 2 + (2 * 2 * 6 + 1)}
    assert pg.count_parameters(split) == {"gradient": 4 * 6, "readouts": (2 * 4 * 6 + 1) + (2 * 2 * 6 + 1)}
    Y = torch.from_numpy(rng.normal(size=(runs, n, 2, T)).cumsum(-1) * 0.1)
    with torch.no_grad():
        out = split.forward(Y, slice(0, runs), 10)
    assert out["yhat"].shape == Y.shape
    assert out["Rv"].shape == (n * 2, 2 * 4 * 6 + 1, 1) and torch.equal(out["Rv"][0], out["Rv"][-1])
    # copy (v, i) = index v * d + i reads direction i of vertex v's reading and message, and predicts that direction
    M = torch.from_numpy(rng.normal(size=Y.shape))
    X, target = split.vertex_view(Y, M)
    assert X.shape == (runs, n * 2, 2, T) and target.shape == (runs, n * 2, 1, T)
    assert torch.equal(X[:, 3, 0], Y[:, 1, 1]) and torch.equal(X[:, 3, 1], M[:, 1, 1])
    assert torch.equal(target[:, 3, 0], Y[:, 1, 1])


def test_two_hops_of_tied_edges_along_the_springs_send_a_quarter_of_l_squared_a_tick_late():
    """With hops = 2 an edge also reads the messages its ends received a tick earlier, through the same projections.
    Tied edges along the springs' axes, sending their current state: the first hop is (1/2) L y(t), the second
    (1/4) L^2 y(t - 1), with L the sheaf Laplacian."""
    rng = np.random.default_rng(7)
    P = sheaf.layout(5, rng, 2.0, 0.45)
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)
    spec = pg.Spec.build(5, edges, "tied")
    n_ax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    t = lambda x: torch.from_numpy(np.asarray(x, float))
    p = pg.Params(t(n_ax[:, None, :] / np.sqrt(2)), t(-n_ax[:, None, :] / np.sqrt(2)), t(np.zeros((spec.m, 0, 2))),
                  t(np.zeros((spec.m, 0, 2))), t(np.zeros((spec.m, 2, 1))), t(np.zeros((spec.m, 2, 1))))
    mus = rs.Tank.with_ringing(3, [20.0], 10.0).mus + (0j,)
    g = pg.Graph.make(spec, 5, 2, 6, rng, tank_mus=mus, split=True, hops=2, send="now")
    Y = rng.normal(size=(1, 5, 2, 6))
    first, second = g.sent(p, g.edge_view(t(Y), p), None)
    L = sheaf.sheaf_laplacian(P, [tuple(e) for e in spec.ends])
    LY = (L @ Y[0].reshape(10, 6)).reshape(5, 2, 6)
    LLY = (L @ LY.reshape(10, 6)).reshape(5, 2, 6)
    assert np.allclose(first[0].numpy(), 0.5 * LY, atol=1e-12)
    assert np.allclose(second[0].numpy()[..., 1:], 0.25 * LLY[..., :-1], atol=1e-12)
    assert np.allclose(second[0].numpy()[..., 0], 0.0)
    # sizes: a split copy reads 3 channels (reading, two hops), an edge 2 (two hops); 6 tank states per channel
    assert pg.count_parameters(g) == {"gradient": spec.m * 4, "readouts": (2 * 2 * 3 * 6 + 1) + (2 * 2 * 2 * 6 + 1) * 2}


def test_stepping_reproduces_the_teacher_forced_pass_with_two_hops_and_current_states():
    rng = np.random.default_rng(8)
    T, runs, n = 90, 2, 4
    Y = rng.normal(size=(runs, n, 2, T)).cumsum(-1) * 0.1
    mus = rs.Tank.with_ringing(3, [20.0], 10.0).mus + (0j,)
    for config, kind, split, send in (("tied", "tank", True, "both"), ("free", "tank", False, "now"),
                                      ("pair", "leaky", True, "next")):
        spec = pg.Spec.build(n, [(0, 1), (1, 2), (2, 3), (0, 3)], config)
        g = pg.Graph.make(spec, n, 2, T, rng, kind=kind, tank_mus=mus, vertex_units=10, edge_units=6, split=split,
                          hops=2, send=send)
        with torch.no_grad():
            out = g.forward(torch.from_numpy(Y), slice(0, runs), 10)
        st = pg.Stepper(g, out)
        st.reset(runs)
        preds = np.stack([st.step(Y[..., t]) for t in range(T)], -1)
        assert np.allclose(preds, out["yhat"].numpy(), atol=1e-9), (config, kind, split, send)


def test_linear_first_spans_the_relu_pairs_and_leads_with_the_tanks_response_to_the_signed_input():
    rng = np.random.default_rng(11)
    T, runs, n = 60, 2, 3
    x = torch.from_numpy(rng.normal(size=(runs, n, 2, T)))
    mus = rs.Tank.with_ringing(3, [20.0], 10.0).mus + (0j,)
    G = pg.tank_spectra(mus, n, T)
    S = pg.filt(pg.onoff(x, 2), G)
    old, new = pg.features(S), pg.linear_first(S)
    assert old.shape == new.shape
    rows = lambda F: F.permute(0, 1, 3, 2).reshape(-1, F.shape[2]).numpy()
    for A, B in ((rows(old), rows(new)), (rows(new), rows(old))):        # each basis spans the other
        coef = np.linalg.lstsq(A, B, rcond=None)[0]
        assert np.allclose(A @ coef, B, atol=1e-9)
    assert torch.allclose(new[:, :, :S.shape[2] // 2], pg.filt(x, G), atol=1e-12)


def test_a_readout_linear_by_default_at_mu_inf_is_the_linear_ridge_on_the_tank_and_counts_only_that():
    rng = np.random.default_rng(12)
    T, runs, n, burn = 80, 3, 2, 5
    Y = torch.from_numpy(rng.normal(size=(runs, n, 2, T)).cumsum(-1) * 0.1)
    mus = rs.Tank.with_ringing(3, [20.0], 10.0).mus + (0j,)
    g = pg.Graph.make(None, n, 2, T, rng, tank_mus=mus, split=True, lam=1e-6, mu=math.inf)
    with torch.no_grad():
        out = g.forward(Y, slice(0, runs), burn)
    X = Y.reshape(runs, n * 2, 1, T)
    S = pg.filt(X, pg.tank_spectra(mus, n * 2, T))
    F = torch.cat([S, torch.ones_like(S[:, :, :1])], 2)
    R = pg.ridge(F[..., burn:-1], X[..., burn + 1:], 1e-6, shared=True)
    assert torch.allclose(out["yhat"], torch.einsum("vfd,bvft->bvdt", R, F).reshape(Y.shape), atol=1e-10)
    assert pg.count_parameters(g)["readouts"] == F.shape[2]
    pg.select_ridge(g, Y, slice(0, 2), slice(2, 3), burn, grid=(1e-8, 1e-4), mus=(1e-2, math.inf))
    assert g.lam in (1e-8, 1e-4) and g.mu in (1e-2, math.inf)
    with pytest.raises(ValueError):
        pg.Graph.make(None, n, 2, T, rng, kind="leaky", mu=math.inf)


def test_stepping_reproduces_the_teacher_forced_pass_with_readouts_linear_by_default():
    rng = np.random.default_rng(9)
    T, runs, n = 90, 2, 4
    Y = rng.normal(size=(runs, n, 2, T)).cumsum(-1) * 0.1
    mus = rs.Tank.with_ringing(3, [20.0], 10.0).mus + (0j,)
    for config, split, send, hops, mu in (("tied", True, "now", 2, 1e-4), ("pair", False, "both", 2, math.inf),
                                          ("free", True, "next", 1, 1e-2)):
        spec = pg.Spec.build(n, [(0, 1), (1, 2), (2, 3), (0, 3)], config)
        g = pg.Graph.make(spec, n, 2, T, rng, kind="tank", tank_mus=mus, split=split, hops=hops, send=send, mu=mu)
        with torch.no_grad():
            out = g.forward(torch.from_numpy(Y), slice(0, runs), 10)
        st = pg.Stepper(g, out)
        st.reset(runs)
        preds = np.stack([st.step(Y[..., t]) for t in range(T)], -1)
        assert np.allclose(preds, out["yhat"].numpy(), atol=1e-9), (config, split, send, mu)


def test_choosing_the_ridges_on_one_gram_matrix_picks_what_full_passes_pick():
    rng = np.random.default_rng(13)
    T, runs, n, burn = 90, 4, 4, 10
    Y = torch.from_numpy(rng.normal(size=(runs, n, 2, T)).cumsum(-1) * 0.1)
    mus = rs.Tank.with_ringing(3, [20.0], 10.0).mus + (0j,)
    spec = pg.Spec.build(n, [(0, 1), (1, 2), (2, 3), (0, 3)], "tied")
    grid, nonlinear = (1e-10, 1e-6, 1e-2), (1e-4, 1.0, math.inf)
    for mu, mus_tried in ((None, None), (1.0, nonlinear)):
        g = pg.Graph.make(spec, n, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now", mu=mu)
        fit, val = slice(0, 3), slice(3, 4)
        pairs = [(lam, mu) for lam in grid] if mus_tried is None else [(lam, m) for m in mus_tried for lam in grid]
        scores = []
        with torch.no_grad():
            for lam, m in pairs:                       # every ridge by a full pass, as for graphs that send predictions
                g.lam, g.mu = lam, m
                scores.append(float(pg.energy(Y, g.forward(Y, fit, burn)["yhat"], val, burn)))
        pg.select_ridge(g, Y, fit, val, burn, grid, mus_tried)
        assert (g.lam, g.mu) == pairs[int(np.argmin(scores))]


def test_difference_edges_share_one_map_and_along_the_springs_send_half_the_sheaf_laplacian():
    """A difference edge reads P^b = -P^a whatever P^b holds: along the axes it is the tied edge, with half the
    numbers to learn."""
    rng = np.random.default_rng(14)
    P = sheaf.layout(5, rng, 2.0, 0.45)
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)
    spec = pg.Spec.build(5, edges, "diff")
    n_ax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    t = lambda x: torch.from_numpy(np.asarray(x, float))
    p = pg.Params(t(n_ax[:, None, :]), t(rng.normal(size=(spec.m, 1, 2))), t(np.zeros((spec.m, 0, 2))),
                  t(np.zeros((spec.m, 0, 2))), t(rng.normal(size=(spec.m, 2, 1))), t(rng.normal(size=(spec.m, 2, 1))))
    y = rng.normal(size=(1, 5, 2, 4))
    M = pg.messages(spec, p, pg.edge_states(spec, p, t(y))).numpy()
    L = sheaf.sheaf_laplacian(P, [tuple(e) for e in spec.ends])
    assert np.allclose(M[0], 0.5 * (L @ y[0].reshape(10, 4)).reshape(5, 2, 4), atol=1e-12)
    g = pg.Graph.make(spec, 5, 2, 20, rng, tank_mus=rs.Tank.with_ringing(2, [10.0], 5.0).mus + (0j,))
    assert pg.count_parameters(g)["gradient"] == spec.m * 2


def _spring_runs(rng, P, edges, runs, T):
    """Small-swing runs of pendulums on springs with sense noise, as the G experiments draw them: (runs, n, 2, T)."""
    from nsp import config, sphere
    n = len(P)
    w = config.world_from({"world": {"omega0": 2.0, "kappa": 1.0, "dt": 0.05, "d": 2}})
    Phi = sheaf.exact_step(w, P, edges)
    X = rs.simulate_noisy(Phi, sphere.initial_states(n, runs, 0.1, rng, w.omega0), T - 1, 1e-7, rng)
    Y = X[..., rs.position_index(n)].reshape(runs, T, n, 2) + rng.normal(0.0, 1e-3, (runs, T, n, 2))
    return torch.from_numpy(Y.transpose(0, 2, 3, 1).copy())


def test_crossfitting_with_one_part_held_out_is_the_ordinary_held_out_energy():
    """The parts' normal equations are the whole set's minus their own: holding out one part gives `energy` back, and
    every part held out in turn averages the energies of the five fits."""
    rng = np.random.default_rng(15)
    P = sheaf.layout(4, rng, 2.0, 0.45)
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)
    T, burn = 120, 20
    Y = _spring_runs(rng, P, edges, 10, T)
    mus = rs.Tank.with_ringing(3, [40.0], 20.0).mus + (0j,)
    spec = pg.Spec.build(4, [tuple(sorted(e)) for e in edges], "diff")
    g = pg.Graph.make(spec, 4, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now", mu=1.0)
    folds = pg.parts(10, 5)
    assert [list(f) for f in folds] == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    with torch.no_grad():
        held = float(pg.energy(Y, g.forward(Y, slice(0, 8), burn)["yhat"], slice(8, 10), burn))
        one = float(pg.crossfit_energy(g, Y, folds[-1:], burn))
        assert one == pytest.approx(held, rel=1e-8)
        each = [float(pg.energy(Y, g.forward(Y, np.setdiff1d(np.arange(10), f), burn)["yhat"], f, burn)) for f in folds]
        assert float(pg.crossfit_energy(g, Y, folds, burn)) == pytest.approx(np.mean(each), rel=1e-8)


def test_refining_difference_edges_lowers_their_energy_and_finds_the_axes():
    """Difference edges turned 3 degrees off their springs: L-BFGS over one angle per edge lowers the cross-fitted
    energy and brings every edge back near its spring's axis."""
    rng = np.random.default_rng(16)
    P = sheaf.layout(4, rng, 2.0, 0.45)
    edges = [tuple(sorted(e)) for e in sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)]
    T, burn = 200, 30
    Y = _spring_runs(rng, P, edges, 10, T)
    mus = rs.Tank.with_ringing(3, [40.0], 20.0).mus + (0j,)
    spec = pg.Spec.build(4, edges, "diff")
    g = pg.Graph.make(spec, 4, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now", mu=math.inf)
    n_ax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    true = torch.from_numpy(np.arctan2(n_ax[:, 1], n_ax[:, 0]))
    g.params = pg.at_angles(g.params, true + math.radians(3.0) * torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0])[:spec.m])
    folds = pg.parts(10, 5)
    out = pg.refine(g, lambda p: pg.crossfit_energy(g, Y, folds, burn, p), iterations=25)
    assert out["best"] < out["start"]
    off = np.degrees(np.abs(pg.wrap(pg.angles(g.params).numpy() - true.numpy())))
    assert off.max() < 1.0
    assert np.allclose(pg.wrap(np.array([np.pi - 0.1, -np.pi / 2 - 0.2, 0.3])), [-0.1, np.pi / 2 - 0.2, 0.3])


def _linear_g4(rng, n=4, T=160, runs=5, hops=2):
    """A small graph in G4's design with linear readouts, on pendulums on springs, with its readout solved."""
    from nsp import pgraph_ss as ss  # noqa: F401
    P = sheaf.layout(n, rng, 2.0, 0.45)
    edges = [tuple(sorted(e)) for e in sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)]
    Y = _spring_runs(rng, P, edges, runs, T)
    mus = rs.Tank.with_ringing(3, [40.0], 20.0).mus + (0j,)
    spec = pg.Spec.build(n, edges, "diff")
    g = pg.Graph.make(spec, n, 2, T, rng, tank_mus=mus, split=True, hops=hops, send="now", mu=math.inf)
    n_ax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    g.params = pg.at_angles(g.params, torch.from_numpy(np.arctan2(n_ax[:, 1], n_ax[:, 0])) + 0.01)
    with torch.no_grad():
        out = g.forward(Y, slice(0, runs), 20)
    return g, Y, out


def test_the_linear_state_space_form_is_the_teacher_forced_pass():
    """Written out as matrices (tanks, edges' K and K^2 a tick late, the shared readout), the graph predicts what its
    FFT-filtered teacher-forced pass predicts, for one hop and for two."""
    from nsp import pgraph_ss as ss
    for hops in (1, 2):
        g, Y, out = _linear_g4(np.random.default_rng(17), hops=hops)
        lg = ss.linear_graph(g, out["Rv"])
        X = Y.numpy().reshape(Y.shape[0], -1, Y.shape[-1])
        pred = ss.teacher_forced(lg, X)
        assert np.allclose(pred, out["yhat"].numpy().reshape(pred.shape), atol=1e-11)


def test_the_graphs_own_kalman_filter_with_every_copy_sensed_is_the_teacher_forced_pass():
    from nsp import pgraph_ss as ss
    g, Y, out = _linear_g4(np.random.default_rng(18))
    lg = ss.linear_graph(g, out["Rv"])
    X = Y.numpy().reshape(Y.shape[0], -1, Y.shape[-1])
    pred, est = ss.kalman(lg, X, np.ones(lg.Q, bool), 1e-6, 1e-2)
    assert np.allclose(pred, ss.teacher_forced(lg, X), atol=1e-11)
    assert np.allclose(est, X, atol=1e-12)


def test_on_its_own_model_the_filter_tracks_a_hidden_body_and_predicts_as_well_as_it_claims():
    """Runs drawn from the graph's own generative model (each next state its prediction plus N(0, sigma^2)) with one
    body hidden: the sensed copies' prediction errors have the variance the filter claims, the hidden body's estimate
    is better than knowing nothing about it (here the hidden body is only partly visible through its springs), and
    hiding it costs the sensed predictions something but not much."""
    from nsp import pgraph_ss as ss
    rng = np.random.default_rng(19)
    g, _, out = _linear_g4(rng, T=400, runs=6)
    lg = ss.linear_graph(g, out["Rv"])
    Phi, kappa, Gamma = ss.model(lg)
    sigma2, runs, T = 1e-6, 40, 400
    xi = np.zeros((runs, Phi.shape[0]))
    X = np.empty((runs, lg.Q, T))
    for t in range(T):
        xi = xi @ Phi.T + kappa + rng.normal(0.0, np.sqrt(sigma2), (runs, lg.Q)) @ Gamma.T
        X[:, :, t] = xi[:, lg.S:]
    sensed = np.ones(lg.Q, bool)
    sensed[2:4] = False                                    # body 1's two directions
    pred, est = ss.kalman(lg, X, sensed, sigma2, 1e-2)
    b = 100
    err = (X[:, sensed, b + 1:] - pred[:, sensed, b:-1]) ** 2
    full, _ = ss.kalman(lg, X, np.ones(lg.Q, bool), sigma2, 1e-2)
    err_full = (X[:, sensed, b + 1:] - full[:, sensed, b:-1]) ** 2
    assert err_full.mean() == pytest.approx(sigma2, rel=0.05)
    assert sigma2 < err.mean() < 1.5 * sigma2
    hidden_err = ((est[:, ~sensed, b:] - X[:, ~sensed, b:]) ** 2).mean()
    assert hidden_err < 0.75 * X[:, ~sensed, b:].var()


def test_on_the_worlds_runs_the_filter_needs_the_innovations_measured_tick_by_tick():
    """While the tanks fill, the graph predicts far worse than once they are full. A filter that took those early
    errors at the later precision credits them to the hidden body and then trusts what it concluded: its estimate is
    far off for the rest of the run. Given the innovations' variance tick by tick (`innovations`), it tracks the
    hidden body, and the sensed copies are predicted nearly as well as with every body read."""
    from nsp import pgraph_ss as ss
    rng = np.random.default_rng(21)
    n, T, runs, b = 4, 240, 8, 40
    P = sheaf.layout(n, rng, 2.0, 0.45)
    edges = [tuple(sorted(e)) for e in sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)]
    Y = _spring_runs(rng, P, edges, runs, T)
    mus = rs.Tank.with_ringing(3, [40.0], 20.0).mus + (0j,)
    spec = pg.Spec.build(n, edges, "diff")
    g = pg.Graph.make(spec, n, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now", mu=math.inf)
    n_ax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    g.params = pg.at_angles(g.params, torch.from_numpy(np.arctan2(n_ax[:, 1], n_ax[:, 0])))
    with torch.no_grad():
        out = g.forward(Y, slice(0, runs - 2), b)
    lg = ss.linear_graph(g, out["Rv"])
    fit = slice(0, runs - 2)
    prof = ss.innovations(Y[fit], out["yhat"][fit], b)
    assert prof[1] > 50 * prof[-1]                         # the tanks' first ticks
    X = Y[runs - 2:].numpy().reshape(2, 2 * n, T)
    hidden = np.flatnonzero(np.bincount(np.ravel(edges)) == np.bincount(np.ravel(edges)).max())[0]
    sensed = np.ones(2 * n, bool)
    sensed[2 * hidden:2 * hidden + 2] = False
    tf = out["yhat"][runs - 2:].numpy().reshape(2, 2 * n, T)
    err = lambda pr: float(((X[:, sensed, b + 1:] - pr[:, sensed, b:-1]) ** 2).mean())
    hid = lambda est: float(((X[:, ~sensed, b:] - est[:, ~sensed, b:]) ** 2).mean())
    _, est_flat = ss.kalman(lg, X, sensed, prof[-1], 1e-2)
    pred, est = ss.kalman(lg, X, sensed, prof, 1e-2)
    assert hid(est) < 0.1 * hid(est_flat)
    assert err(pred) < 1.5 * err(tf)


def test_the_graphs_own_smoother_knows_the_hidden_body_better_than_its_filter():
    """On runs drawn from the graph's own model with one body hidden, the smoother's estimates of the hidden copies
    (every sensed reading, before and after) beat the filter's (only before), and with every copy sensed both are the
    readings."""
    from nsp import pgraph_ss as ss
    rng = np.random.default_rng(22)
    g, _, out = _linear_g4(rng, T=300, runs=6)
    lg = ss.linear_graph(g, out["Rv"])
    Phi, kappa, Gamma = ss.model(lg)
    sigma2, runs, T = 1e-6, 20, 300
    xi = np.zeros((runs, Phi.shape[0]))
    X = np.empty((runs, lg.Q, T))
    for t in range(T):
        xi = xi @ Phi.T + kappa + rng.normal(0.0, np.sqrt(sigma2), (runs, lg.Q)) @ Gamma.T
        X[:, :, t] = xi[:, lg.S:]
    sensed = np.ones(lg.Q, bool)
    sensed[2:4] = False
    _, est = ss.kalman(lg, X, sensed, sigma2, 1e-2)
    sm = ss.smooth(lg, X, sensed, sigma2, 1e-2)
    b = 50
    filt = ((est[:, ~sensed, b:-b] - X[:, ~sensed, b:-b]) ** 2).mean()
    back = ((sm[:, ~sensed, b:-b] - X[:, ~sensed, b:-b]) ** 2).mean()
    assert back < 0.8 * filt
    assert np.allclose(ss.smooth(lg, X, np.ones(lg.Q, bool), sigma2, 1e-2), X, atol=1e-12)


def test_the_sensed_error_through_the_filter_is_the_filters_and_has_a_gradient():
    """`sensed_error`, written on the tanks' block structure for speed, is the sensed copies' error of the graph's own
    filter (`kalman`, its gains from `gains`), and its gradient in the angles is the one through the whole matrices
    (`torch_model`)."""
    from nsp import pgraph_ss as ss
    rng = np.random.default_rng(23)
    g, Y, out = _linear_g4(rng, T=200, runs=4)
    lg = ss.linear_graph(g, out["Rv"])
    X = Y.numpy().reshape(4, -1, 200)
    sensed = np.ones(lg.Q, bool)
    sensed[2:4] = False
    prof = ss.innovations(Y, out["yhat"], 20)
    pred, _ = ss.kalman(lg, X, sensed, prof, 1e-2)
    obs = np.flatnonzero(sensed)
    ref = ((X[:, obs, 21:] - pred[:, obs, 20:-1]) ** 2).mean()
    G = ss.gains(lg, sensed, prof, 1e-2, 200)
    r, r0 = torch.as_tensor(lg.R[0, :lg.C * lg.N]), torch.tensor(lg.r0, dtype=torch.float64)
    theta = pg.angles(g.params).detach().clone().requires_grad_(True)
    loss = ss.sensed_error(g, theta, r, r0, torch.as_tensor(X), sensed, G, 20)
    assert float(loss.detach()) == pytest.approx(ref, rel=1e-12)
    loss.backward()
    Phi, kappa, _, S = ss.torch_model(g, pg.angles(g.params).detach(), r, r0)
    assert np.allclose(Phi.numpy(), ss.model(lg)[0], atol=1e-13)
    th = pg.angles(g.params).detach().clone().requires_grad_(True)
    Phi, kappa, B1, S = ss.torch_model(g, th, r, r0)
    m = torch.cat([torch.ones(4, lg.Q, dtype=torch.float64) @ B1.T * r0, torch.ones(4, lg.Q, dtype=torch.float64) * r0], 1)
    Xt, total, count = torch.as_tensor(X), 0.0, 0
    for t in range(200):
        if t > 0:
            m = m @ Phi.T + kappa
        e = Xt[:, obs, t] - m[:, S + obs]
        if t > 20:
            total, count = total + (e ** 2).sum(), count + e.numel()
        m = m + e @ torch.as_tensor(G[min(t, len(G) - 1)]).T
    (total / count).backward()
    assert np.allclose(theta.grad.numpy(), th.grad.numpy(), rtol=1e-9, atol=1e-20)


def test_a_readout_given_predicts_what_the_solved_one_did_and_lets_the_edges_learn():
    """`predict_with` the readout `forward` solved gives `forward`'s predictions; `train_with` that readout held fixed
    lowers the energy from a start turned off the springs."""
    rng = np.random.default_rng(24)
    g, Y, out = _linear_g4(rng, T=200, runs=4)
    with torch.no_grad():
        again = pg.predict_with(g, Y, 20, out["Rv"])
    assert torch.allclose(again, out["yhat"], atol=1e-12)
    th = pg.angles(g.params).detach()
    g.params = pg.at_angles(g.params, th + 0.05)
    with torch.no_grad():
        e0 = float(pg.energy(Y, pg.predict_with(g, Y, 20, out["Rv"]), slice(0, 4), 20))
    res = pg.train_with(g, Y, slice(0, 4), 20, out["Rv"], steps=30, lr=0.01)
    assert res["best"] < 0.9 * e0


def test_a_graph_that_reads_its_pushes_is_the_same_linear_model_with_a_known_input():
    """Pushes on two bodies (zero-order hold, exact) enter the pushed vertices as one more channel. Written out as
    matrices, the graph with that channel predicts what its teacher-forced pass predicts, and its own Kalman filter,
    every copy sensed, is that pass too."""
    from nsp import config, sphere
    from nsp import pgraph_ss as ss
    rng = np.random.default_rng(20)
    n, T, runs = 4, 160, 5
    P = sheaf.layout(n, rng, 2.0, 0.45)
    edges = [tuple(sorted(e)) for e in sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)]
    w = config.world_from({"world": {"omega0": 2.0, "kappa": 1.0, "dt": 0.05, "d": 2}})
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, [0, 2])
    assert np.allclose(Phi, sheaf.exact_step(w, P, edges), atol=1e-14)
    Ucmd = rng.normal(0.0, 0.05, (runs, T - 1, 4))
    X = rs.simulate_driven(Phi, Gam, sphere.initial_states(n, runs, 0.1, rng, w.omega0), Ucmd, 1e-7, rng)
    Y = torch.from_numpy((X[..., rs.position_index(n)].reshape(runs, T, n, 2)
                          + rng.normal(0.0, 1e-3, (runs, T, n, 2))).transpose(0, 2, 3, 1).copy())
    U = torch.zeros(runs, n, 2, T)
    U[:, 0, :, :-1] = torch.from_numpy(Ucmd[:, :, 0:2].transpose(0, 2, 1))   # u(t), acting over the tick after t
    U[:, 2, :, :-1] = torch.from_numpy(Ucmd[:, :, 2:4].transpose(0, 2, 1))
    mus = rs.Tank.with_ringing(3, [40.0], 20.0).mus + (0j,)
    g = pg.Graph.make(pg.Spec.build(n, edges, "diff"), n, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now",
                      mu=math.inf, commands=True)
    g.params = pg.granger_init(g, Y, slice(0, runs), 20, rng, U)
    with torch.no_grad():
        out = g.forward(Y, slice(0, runs), 20, U=U)
        plain = pg.Graph.make(g.spec, n, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now", mu=math.inf)
        plain.params = g.params
        out0 = plain.forward(Y, slice(0, runs), 20)
    lg = ss.linear_graph(g, out["Rv"])
    Xq, Uq = Y.numpy().reshape(runs, 2 * n, T), U.numpy().reshape(runs, 2 * n, T)
    assert np.allclose(ss.teacher_forced(lg, Xq, Uq), out["yhat"].numpy().reshape(runs, 2 * n, T), atol=1e-11)
    pred, _ = ss.kalman(lg, Xq, np.ones(2 * n, bool), 1e-6, 1e-2, U=Uq)
    assert np.allclose(pred, ss.teacher_forced(lg, Xq, Uq), atol=1e-11)
    err = lambda yhat: float(((Y[..., 21:] - yhat[..., 20:-1]) ** 2).mean())
    assert err(out["yhat"]) < 0.95 * err(out0["yhat"])         # knowing its pushes, the graph predicts better


def test_the_sensed_error_through_the_filter_reads_known_commands_as_the_filter_does():
    """With commands (pushes the graph knows it made), `sensed_error` is still the sensed copies' error of the graph's
    own filter, `kalman` given the same commands, one body hidden."""
    from nsp import config, sphere
    from nsp import pgraph_ss as ss
    rng = np.random.default_rng(24)
    n, T, runs = 4, 200, 4
    P = sheaf.layout(n, rng, 2.0, 0.45)
    edges = [tuple(sorted(e)) for e in sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)]
    w = config.world_from({"world": {"omega0": 2.0, "kappa": 1.0, "dt": 0.05, "d": 2}})
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, [0, 2])
    Ucmd = rng.normal(0.0, 0.05, (runs, T - 1, 4))
    X = rs.simulate_driven(Phi, Gam, sphere.initial_states(n, runs, 0.1, rng, w.omega0), Ucmd, 1e-7, rng)
    Y = torch.from_numpy((X[..., rs.position_index(n)].reshape(runs, T, n, 2)
                          + rng.normal(0.0, 1e-3, (runs, T, n, 2))).transpose(0, 2, 3, 1).copy())
    U = torch.zeros(runs, n, 2, T, dtype=torch.float64)
    U[:, 0, :, :-1] = torch.from_numpy(Ucmd[:, :, 0:2].transpose(0, 2, 1))
    U[:, 2, :, :-1] = torch.from_numpy(Ucmd[:, :, 2:4].transpose(0, 2, 1))
    mus = rs.Tank.with_ringing(3, [40.0], 20.0).mus + (0j,)
    g = pg.Graph.make(pg.Spec.build(n, edges, "diff"), n, 2, T, rng, tank_mus=mus, split=True, hops=2, send="now",
                      mu=math.inf, commands=True)
    g.params = pg.granger_init(g, Y, slice(0, runs), 20, rng, U)
    with torch.no_grad():
        out = g.forward(Y, slice(0, runs), 20, U=U)
    lg = ss.linear_graph(g, out["Rv"])
    Xq, Uq = Y.numpy().reshape(runs, 2 * n, T), U.numpy().reshape(runs, 2 * n, T)
    sensed = np.ones(2 * n, bool)
    sensed[2:4] = False
    prof = ss.innovations(Y, out["yhat"], 20)
    pred, _ = ss.kalman(lg, Xq, sensed, prof, 1e-2, U=Uq)
    obs = np.flatnonzero(sensed)
    ref = ((Xq[:, obs, 21:] - pred[:, obs, 20:-1]) ** 2).mean()
    G = ss.gains(lg, sensed, prof, 1e-2, T)
    r, r0 = torch.as_tensor(lg.R[0, :lg.C * lg.N]), torch.tensor(lg.r0, dtype=torch.float64)
    loss = ss.sensed_error(g, pg.angles(g.params).detach(), r, r0, torch.as_tensor(Xq), sensed, G, 20,
                           U=torch.as_tensor(Uq))
    assert float(loss) == pytest.approx(ref, rel=1e-12)
