"""S3: actuators. Can the graph learn what its pushes do, and do pushes help it learn? On S0's layouts and world.

Two of the six bodies are pushed: a random torque on each, in both tilt directions, drawn afresh every tick and held
over it (zero-order hold, so the world stays exact: `nsp.sheaf.exact_step_driven`). The graph knows its commands: one
more channel of the pushed vertices' tanks (`commands=True`), clamped like a sense, an efference copy. Everything else
is S0's: world, layouts, noise levels, graph, learner (`learner`), and runs: the pushed world's runs share their
initial states, jolts and sense noise with S0's, and the pushes come from a stream of their own.

(a) What its pushes do. Predictors of every body's next tilts in the pushed world, scored on the same test runs:
      exact_known     the exact Kalman filter given the pushes: the yardstick
      exact_unknown   the exact filter with the pushes as unknown jolts of the same power: what not knowing costs
      graph_known     the graph on the springs, reading its commands, learned by S0's learner
      graph_blind     the same graph without the command channel: the pushes left as noise
      true_known      the graph at the true axes, reading its commands: the architecture's floor here

(b) Do pushes help it learn? The closed-form fit over every pair (S1's `closed` ranking) and over the springs alone
    (S0's start), from the first 1, 2, 4, 8 and 16 training runs, in three conditions:
      quiet     no pushes: S0's runs
      jolted    the pushed world's runs, the pushes unknown to the graph: as much extra motion, nothing to read
      pushed    the same runs, the pushes read as commands
    Scores: the ranking's AUROC (springs against the rest), whether its top pairs are exactly the springs, and the
    springs' median angle error from both fits.
"""

import os

import numpy as np
import torch
from common import finished, main
from g1_memory import data
from g4_readout import READOUTS
from learner import finish, learn, start

from nsp import config, metrics, sheaf, sphere
from nsp import pgraph as pg
from nsp import reservoir as rs


def pushed_data(w, P, edges, p, q, runs, rng, prng, pushed):
    """The pushed world's runs: clean states (runs, T, 4n), measured tilts (runs, T, n, 2) and the pushes (runs, T-1,
    two per pushed body). Initial states, jolts and sense noise are drawn from `rng` in the order `data` draws them, so
    the two worlds share them; the pushes come from `prng`."""
    n = len(P)
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, pushed)
    x0 = sphere.initial_states(n, runs, p["amplitude"], rng, w.omega0)
    Ucmd = prng.normal(0.0, p["push"], (runs, p["steps"] - 1, 2 * len(pushed)))
    X = rs.simulate_driven(Phi, Gam, x0, Ucmd, q, rng)
    Y = X[..., rs.position_index(n)].reshape(runs, p["steps"], n, 2)
    return X, Y + rng.normal(0.0, p["noise"] * p["amplitude"], Y.shape), Ucmd


def vertex_commands(Ucmd, pushed, n, T):
    """The pushes as the vertices read them: (runs, n, 2, T), u(t) at tick t (acting over the tick after it), zero for
    bodies not pushed and at the last tick."""
    U = np.zeros((Ucmd.shape[0], n, 2, T))
    for j, v in enumerate(pushed):
        U[:, v, :, :-1] = Ucmd[:, :, 2 * j:2 * j + 2].transpose(0, 2, 1)
    return torch.from_numpy(U)


def setting(cfg, seed, k, q):
    p = cfg["s3"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    folds = pg.parts(ntr, p["folds"])
    lrng = np.random.default_rng([seed, k])                                 # R1's layout stream
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    pushed = sorted(int(v) for v in np.random.default_rng([seed, k, 300]).choice(n, p["pushed"], replace=False))
    i = p["r1_levels"].index(q)
    _, Yq = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))          # S0's training runs
    _, Ytr, Utr = pushed_data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]),
                                np.random.default_rng([seed, k, i, 300]), pushed)
    Xte, Yte, Ute = pushed_data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]),
                                np.random.default_rng([seed, k, i, 301]), pushed)
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, pushed)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Yq, axis=1) * p["ring_scale"], p["ring_decay"])
    tank_mus = tuple(tank.mus) + (0j,)                                      # S0's tank, from S0's training runs
    start_mu, tried = READOUTS["default"]

    # (a) what its pushes do
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)    # (runs, T', n, 2)
    Yflat = Yte.reshape(Yte.shape[:2] + (-1,))
    Ufull = np.concatenate([Ute, np.zeros((p["test_runs"], 1, Ute.shape[2]))], 1)
    sensed = np.ones(2 * n, bool)
    mse = lambda pred: float(((pred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean() / sigma**2)
    exact = mse(rs.kalman_partial(Phi, q, sigma**2, P0, Yflat, sensed, Gam, Ufull)[1])
    unknown = mse(rs.kalman_partial(Phi, q, sigma**2, P0, Yflat, sensed, Q_extra=p["push"] ** 2 * Gam @ Gam.T)[1])
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())          # (runs, n, 2, T)
    U = vertex_commands(np.concatenate([Utr, Ute]), pushed, n, T)
    Yt, Ut = Y[train_all], U[train_all]
    clean_t = torch.from_numpy(clean_next.transpose(0, 2, 3, 1).copy())
    over = lambda yhat: float(((yhat[test][..., b:-1] - clean_t) ** 2).mean() / sigma**2) / exact
    spec = pg.Spec.build(n, springs, "diff", 2, p["r"], 0)
    nax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    true_theta = torch.from_numpy(np.arctan2(nax[:, 1], nax[:, 0]))

    def graph(on, cmd):
        s = pg.Spec.build(n, on, "diff", 2, p["r"], 0)
        return pg.Graph.make(s, n, 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                             split=p["split"], hops=2, send="now", mu=start_mu, commands=cmd)

    arms = {"exact_known": {"over_exact": 1.0}, "exact_unknown": {"over_exact": unknown / exact}}
    for name, cmd in (("graph_known", True), ("graph_blind", False)):
        ut, ua = (Ut, U) if cmd else (None, None)
        g = start(graph(springs, cmd), Yt, fit, b, ut)
        learn(p, g, Yt, fit, val, folds, b, tried, ut)
        finish(g, Yt, fit, val, b, tried, ut)
        with torch.no_grad():
            yhat = g.forward(Y, train_all, b, U=ua)["yhat"]
        off = np.degrees(np.abs(pg.wrap(pg.angles(g.params).detach().numpy() - true_theta.numpy())))
        arms[name] = {"over_exact": over(yhat), "median_angle_deg": float(np.median(off)), "ridge": [g.lam, g.mu]}
    g = start(graph(springs, True), Yt, fit, b, Ut)
    g.params = pg.at_angles(g.params, true_theta)
    finish(g, Yt, fit, val, b, tried, Ut)
    with torch.no_grad():
        arms["true_known"] = {"over_exact": over(g.forward(Y, train_all, b, U=U)["yhat"]), "ridge": [g.lam, g.mu]}

    # (b) do pushes help it learn: closed-form fits from the first few training runs
    allpairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    labels = np.array([pr in set(springs) for pr in allpairs])
    ax_all = sheaf.axes(P, allpairs)
    true_all = np.arctan2(ax_all[:, 1], ax_all[:, 0])
    Yqt = torch.from_numpy(Yq.transpose(0, 2, 3, 1).copy())
    fits = {"quiet": (Yqt, None), "jolted": (Yt, None), "pushed": (Yt, Ut)}
    graphs = {cmd: (graph(allpairs, cmd), graph(springs, cmd)) for cmd in (False, True)}
    curve = []
    for runs in p["curve_runs"]:
        part = slice(0, runs)
        for cond, (Yc, Uc) in fits.items():
            ga, gs = graphs[Uc is not None]
            M = pg.granger_blocks(ga, Yc, part, b, Uc)
            strength = pg.block_strengths(ga.spec, M)
            th_all = pg.angles(pg.granger_init(ga, Yc, part, b, np.random.default_rng(0), Uc, blocks=M)).numpy()
            th_s = pg.angles(pg.granger_init(gs, Yc, part, b, np.random.default_rng(0), Uc)).numpy()
            top = sorted(allpairs[j] for j in np.argsort(-strength, kind="stable")[:len(springs)])
            curve.append({
                "runs": runs, "condition": cond,
                "auroc": metrics.auroc(list(strength), list(labels)), "top_exact": top == sorted(springs),
                "angle_all_deg": float(np.median(np.degrees(np.abs(pg.wrap(th_all - true_all)))[labels])),
                "angle_springs_deg": float(np.median(np.degrees(np.abs(pg.wrap(th_s - true_theta.numpy())))))})
    row = {"layout": k, "q": q, "springs": springs, "pushed": pushed, "exact_clean": exact, "arms": arms,
           "curve": curve}
    print(f"layout {k} q {q:g} pushed {pushed}: " + ", ".join(
        f"{a} {100 * (arms[a]['over_exact'] - 1):.2f}%" for a in arms) + " | 16 runs: " + ", ".join(
        f"{c['condition']} AUROC {c['auroc']:.3f} angle {c['angle_springs_deg']:.3f}"
        for c in curve if c["runs"] == max(p["curve_runs"])), flush=True)
    return row, {}


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s3"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows.append(finished((k, q), lambda k=k, q=q: setting(cfg, seed, k, q))[0])
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {a: float(np.median([r["arms"][a]["over_exact"] for r in sel])) for a in sel[0]["arms"]}
        summary[str(q)]["curve"] = {
            f"{c}/{m}": {"auroc": float(np.median([x["auroc"] for r in sel for x in r["curve"]
                                                   if x["condition"] == c and x["runs"] == m])),
                         "top_exact": int(sum(x["top_exact"] for r in sel for x in r["curve"]
                                              if x["condition"] == c and x["runs"] == m)),
                         "angle_springs_deg": float(np.median([x["angle_springs_deg"] for r in sel for x in r["curve"]
                                                               if x["condition"] == c and x["runs"] == m]))}
            for c in ("quiet", "jolted", "pushed") for m in p["curve_runs"]}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s3", run)
