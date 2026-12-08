"""S4b: gating among stored kinds. Can the graph reuse what it knows selectively, choosing for each body and spring
which stored kind it is? On S0's world and layouts, now with bodies and springs of two kinds each.

Until now every body was the same pendulum and every spring the same spring, so one readout served them all. Here a
layout mixes two kinds of body (lone frequencies 2.0 and 2.6 rad/s) and two stiffnesses of spring (kappa and 2
kappa), drawn per body and per spring. One readout per kind of body (a family, in PLAN.md's energy) is learned on a
home layout where every body's kind and every spring's stiffness are known: the families' readouts are solved
together, each on its own kind's vertices, and the edges' messages are scaled by their springs' stiffness (s_e).
A readout learned in a world of one kind alone does not carry: a smoke test found such stored readouts many times
worse than learning from scratch even when told every kind (PLAN.md); the readout is tuned to the whole world's
modes, so the families are learned where the kinds already mix.

On a new layout, its kinds unknown, each vertex chooses among the stored readouts with a gate (softmax weights pi_v)
and each edge scales its messages (s_e = exp u_e):

    x^_v(t+1) = sum_k pi_vk R_k^T f_v(t),        f_v reading the edges' messages scaled by s_e

From the new layout's first n training runs (n in `curve_runs`, the springs given, their kinds not):

  gated     the stored readouts, held fixed; the angles from the closed-form start, then the angles, the vertices'
            gates and the edges' scales together by L-BFGS on the vertices' energy over the n runs; then each vertex
            held to the kind its gate chose (a selection, not a blend) while the angles and scales settle, from the
            soft fit's scales and from scales of 1, keeping the better fit to the n runs. A scale stays between a
            quarter and four times the stored springs' (`scale_of`)
  oracle    the stored readouts with every body's true kind and every spring's true scale; only the angles learned:
            the best the stored kinds allow
  scratch   S0's learner on the n runs alone, one readout for every body (`s4_transfer.scratch`)

Scores on the new layout's test runs: the excess over the exact Kalman filter of its world, whether each body's
largest gate names its kind, and how far each spring's scale is from its true stiffness ratio.
"""

import math
import os

import numpy as np
import torch
from common import finished, main
from g4_readout import READOUTS
from s4_transfer import graph, layout, scratch

from nsp import config, sheaf, sphere
from nsp import pgraph as pg
from nsp import reservoir as rs


def world_runs(w, P, edges, p, q, runs, rng, gates=None, omegas=None):
    """Runs of a world whose bodies and springs may differ (`sheaf.exact_step`'s gates and omegas), drawn as R1
    draws them: clean states (runs, T, 4n) and measured tilts (runs, T, n, 2)."""
    n = len(P)
    Phi = sheaf.exact_step(w, P, edges, gates, omegas=omegas)
    X = rs.simulate_noisy(Phi, sphere.initial_states(n, runs, p["amplitude"], rng, w.omega0), p["steps"] - 1, q, rng)
    Y = X[..., rs.position_index(n)].reshape(runs, p["steps"], n, 2)
    return X, Y + rng.normal(0.0, p["noise"] * p["amplitude"], Y.shape), Phi


def draw_kinds(rng, n, m, K, stiff):
    """Each body's kind (as even a split as n allows) and each spring's stiffness ratio (half of them `stiff`)."""
    return rng.permutation(np.arange(n) % K), rng.permutation(np.where(np.arange(m) % 2 == 0, 1.0, stiff))


def family_readouts(g, Y, fit, b, fams, theta, mask):
    """One linear readout per family of copies (`fams`: index tensors), each solved on its own copies' rows of the runs
    `fit`, the edges at the angles theta with their messages scaled by `mask`. Returns [(1, f, 1)] per family."""
    fv, targets, rows, _ = g.vertices(Y, fit, b, pg.at_angles(g.params, theta), mask)
    lin = g.linear(fv)
    return [pg.ridge(fv[fit][:, f][..., rows], targets[fit][:, f][..., rows + 1], g.lam, True, math.inf, lin)[:1]
            for f in fams]


def predict_families(g, Y, b, Rs, fams, theta, mask):
    fv, _, _, _ = g.vertices(Y, slice(None), b, pg.at_angles(g.params, theta), mask)
    out = torch.zeros(fv.shape[0], fv.shape[1], 1, fv.shape[3], dtype=fv.dtype)
    for R, f in zip(Rs, fams):
        out[:, f] = torch.einsum("fd,bvft->bvdt", R[0], fv[:, f])
    return out.reshape(Y.shape)


def learn_families(g, Y, fit, val, b, fams, mask, iterations):
    """The angles, by L-BFGS on the held-out runs' energy, each family's readout re-solved on the runs `fit` inside every
    evaluation: S0's learning (held out, not cross-fitted: one family's rows are few) with the kinds known."""
    theta = pg.angles(g.params).detach().clone().requires_grad_(True)

    def energy():
        Rs = family_readouts(g, Y, fit, b, fams, theta, mask)
        return pg.energy(Y, predict_families(g, Y, b, Rs, fams, theta, mask), val, b)

    with torch.no_grad():
        e0 = float(energy())
    opt = torch.optim.LBFGS([theta], lr=1, max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        e = energy() / e0
        e.backward()
        return e

    opt.step(closure)
    return theta.detach()


def choose_family_ridge(g, Y, fit, val, b, fams, theta, mask):
    """The families' ridge, by the held-out runs' energy (G4's grid)."""
    scores = []
    with torch.no_grad():
        for lam in pg.FINE_RIDGES:
            g.lam = lam
            Rs = family_readouts(g, Y, fit, b, fams, theta, mask)
            scores.append(float(pg.energy(Y, predict_families(g, Y, b, Rs, fams, theta, mask), val, b)))
    return pg.FINE_RIDGES[int(np.argmin(scores))]


SPAN = math.log(4.0)            # an edge's scale stays within a quarter and four times the stored springs'


def scale_of(u):
    """An edge's message scale from its free number: exp(log 4 tanh u), so a scale cannot run off to 0 or infinity."""
    return torch.exp(SPAN * torch.tanh(u))


def free_of(scale):
    return torch.atanh(torch.log(torch.as_tensor(scale, dtype=torch.float64)) / SPAN)


def predict_gated(g, Y, b, Rs, theta, a, u):
    """The vertices' predictions through the stored readouts Rs, mixed per vertex by softmax(a) (n, K), the edges at
    the angles theta with their messages scaled by `scale_of(u)`."""
    fv, _, _, _ = g.vertices(Y, slice(None), b, pg.at_angles(g.params, theta), mask=scale_of(u))
    pi = torch.softmax(a, 1).repeat_interleave(g.spec.d, 0)                        # (copies, K)
    preds = torch.stack([torch.einsum("fd,bvft->bvdt", R[0], fv) for R in Rs], -1)  # (B, copies, 1, T, K)
    return (preds * pi[None, :, None, None, :]).sum(-1).reshape(Y.shape)


def fit_gated(g, Yn, b, Rs, theta0, a0, u0, iterations, free=("theta", "a", "u")):
    """L-BFGS on the vertices' energy over the runs Yn, the stored readouts held fixed; `free` names what moves."""
    leaves = {"theta": theta0.clone().double(), "a": a0.clone().double(), "u": u0.clone().double()}
    for k in free:
        leaves[k].requires_grad_(True)
    runs = slice(0, Yn.shape[0])
    with torch.no_grad():
        e0 = float(pg.energy(Yn, predict_gated(g, Yn, b, Rs, leaves["theta"], leaves["a"], leaves["u"]), runs, b))
    opt = torch.optim.LBFGS([leaves[k] for k in free], lr=1, max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        e = pg.energy(Yn, predict_gated(g, Yn, b, Rs, leaves["theta"], leaves["a"], leaves["u"]), runs, b) / e0
        e.backward()
        return e

    opt.step(closure)
    return {k: v.detach() for k, v in leaves.items()}


def setting(cfg, seed, k, q):
    p = cfg["s4b"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all = slice(0, ntr)
    start_mu, tried = READOUTS["default"]
    i = p["r1_levels"].index(q)
    kinds = p["omegas"]
    K = len(kinds)

    # the home: the seed's next layout, mixed, every kind known; one readout per kind of body, solved together
    kh = (k + 1) % p["layouts"]
    Ph, edges_h, springs_h = layout(p, seed, kh)
    kind_h, scale_h = draw_kinds(np.random.default_rng([seed, kh, 500]), n, len(edges_h), K, p["stiff"])
    _, Yh, _ = world_runs(w, Ph, edges_h, p, q, ntr, np.random.default_rng([seed, kh, i, 0, 600]), scale_h,
                          [kinds[v] for v in kind_h])
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Yh, axis=1) * p["ring_scale"], p["ring_decay"])
    tank_mus = tuple(tank.mus) + (0j,)
    Yh_t = torch.from_numpy(Yh.transpose(0, 2, 3, 1).copy())
    gh = graph(p, springs_h, T, tank_mus, math.inf)
    gh.lam = 1e-8
    gh.params = pg.granger_init(gh, Yh_t, fit, b, np.random.default_rng(0))
    fams = [torch.as_tensor(np.flatnonzero(np.repeat(kind_h == c, 2))) for c in range(K)]
    mask_h = torch.as_tensor(scale_h)
    theta_h = learn_families(gh, Yh_t, fit, val, b, fams, mask_h, p["iterations"])
    gh.lam = choose_family_ridge(gh, Yh_t, fit, val, b, fams, theta_h, mask_h)
    Rs = family_readouts(gh, Yh_t, train_all, b, fams, theta_h, mask_h)

    # the mixed layout: each body's kind and each spring's stiffness drawn from their own stream
    P, edges, springs = layout(p, seed, k)
    body_kind, scales = draw_kinds(np.random.default_rng([seed, k, 500]), n, len(edges), K, p["stiff"])
    omegas = [kinds[v] for v in body_kind]
    _, Ytr, Phi = world_runs(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0, 600]), scales, omegas)
    Xte, Yte, _ = world_runs(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1, 600]), scales,
                             omegas)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    exact = float(((xpred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean() / sigma**2)
    clean_t = torch.from_numpy(clean_next.transpose(0, 2, 3, 1).copy())
    over = lambda yhat_test: float(((yhat_test[..., b:-1] - clean_t) ** 2).mean() / sigma**2) / exact
    Ytr_t = torch.from_numpy(Ytr.transpose(0, 2, 3, 1).copy())
    Yte_t = torch.from_numpy(Yte.transpose(0, 2, 3, 1).copy())
    spec_order = [tuple(sorted(e)) for e in edges]                 # `springs` is in the edges' order
    true_scale = torch.as_tensor([scales[spec_order.index(s)] for s in springs])
    true_a = torch.full((n, K), -20.0, dtype=torch.float64)
    true_a[np.arange(n), body_kind] = 20.0

    curve = []
    for m in p["curve_runs"]:
        Yn, Yall = Ytr_t[:m], torch.cat([Ytr_t[:m], Yte_t])
        g = graph(p, springs, T, tank_mus, math.inf)
        g.lam = 1e-8
        g.params = pg.granger_init(g, Yn, slice(0, m), b, np.random.default_rng(0))
        theta0 = pg.angles(g.params).detach()
        row = {"runs": m}
        # gated: soft gates first, then each vertex held to its gate's choice while the angles and scales settle
        soft = fit_gated(g, Yn, b, Rs, theta0, torch.zeros(n, K), torch.zeros(len(springs)), p["iterations"])
        pi = torch.softmax(soft["a"], 1).numpy()
        chosen = torch.full((n, K), -20.0, dtype=torch.float64)
        chosen[np.arange(n), pi.argmax(1)] = 20.0
        tries = [fit_gated(g, Yn, b, Rs, soft["theta"], chosen, u0, p["iterations"], free=("theta", "u"))
                 for u0 in (soft["u"], torch.zeros(len(springs)))]          # from the soft fit's scales, and from 1
        with torch.no_grad():
            e = [float(pg.energy(Yn, predict_gated(g, Yn, b, Rs, t["theta"], t["a"], t["u"]), slice(0, m), b))
                 for t in tries]
        gated = tries[int(np.argmin(e))]                                    # the better fit to the n runs
        with torch.no_grad():
            yh = predict_gated(g, Yall, b, Rs, gated["theta"], gated["a"], gated["u"])
        sc = scale_of(gated["u"]).numpy()
        row["gated"] = {"over_exact": over(yh[m:]), "kinds_right": int((pi.argmax(1) == body_kind).sum()),
                        "pi": pi.tolist(), "scale": sc.tolist(),
                        "scale_error": float(np.median(np.abs(sc / true_scale.numpy() - 1)))}
        oracle = fit_gated(g, Yn, b, Rs, theta0, true_a, free_of(true_scale), p["iterations"], free=("theta",))
        with torch.no_grad():
            row["oracle"] = {"over_exact": over(predict_gated(g, Yall, b, Rs, oracle["theta"], oracle["a"],
                                                             oracle["u"])[m:])}
        gs = scratch(p, graph(p, springs, T, tank_mus, start_mu), Yn, b, tried)
        with torch.no_grad():
            row["scratch"] = {"over_exact": over(gs.forward(Yall, slice(0, m), b)["yhat"][m:])}
        curve.append(row)
        print(f"  layout {k} q {q:g}, {m} runs: gated {100 * (row['gated']['over_exact'] - 1):.2f}% "
              f"({row['gated']['kinds_right']} of {n} kinds), oracle {100 * (row['oracle']['over_exact'] - 1):.2f}%, "
              f"scratch {100 * (row['scratch']['over_exact'] - 1):.2f}%", flush=True)
    return {"layout": k, "q": q, "springs": springs, "body_kind": body_kind.tolist(), "omegas": omegas,
            "scales": true_scale.tolist(), "exact_clean": exact, "curve": curve}, {}


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s4b"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows.append(finished((k, q), lambda k=k, q=q: setting(cfg, seed, k, q))[0])
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {f"{arm}/{m}": float(np.median([c[arm]["over_exact"] for r in sel for c in r["curve"]
                                                          if c["runs"] == m]))
                           for arm in ("gated", "oracle", "scratch") for m in p["curve_runs"]}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s4b", run)
