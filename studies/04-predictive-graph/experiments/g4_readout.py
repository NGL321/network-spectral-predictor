"""G4: a readout that is linear unless the world bends, and edges that read only differences. On G3's layouts and runs,
and in N1's world of large swings.

G3d split what stands between G3's best learned graph (tied edges, the state alone, two hops) and Part 1 at the main
level: the readout's ReLU pairs, which perfect edges in G3's design pay for in a linear world, and learning the edges.
Two changes, priced alone and together:

  readout   "default": every readout sees the ON/OFF features in a basis that puts the linear part first
            (`nsp.pgraph.linear_first`), with its own ridge on the nonlinear rest, chosen on the held-out training runs
            together with the ordinary one; at mu = inf it is linear. "relu" is G3's readout, "linear" its linear block
            alone.
  edges     "diff": tied edges whose two ends share one map, P^b = -P^a, so each reads only the difference across its
            spring, as the sheaf's coboundary does, and a uniform shift of both ends sends nothing (action and
            reaction). Half a tied edge's numbers.

Fixed edges (perfect, along the true axes, and the tied edges G3 learns) are read with all three readouts; four graphs
are learned, tied or difference edges with G3's readout or the default one, all from G3's closed-form start on G3's
stream. In N1's world of large swings, where N1 found nonlinear readouts paying one step ahead, perfect edges are read
with all three: there the default readout should keep some of its nonlinear block.
"""

import math
import os
import time

import numpy as np
import torch
from common import main
from g1_memory import data, tank_reference
from g1s_sensitivity import oracle_features
from g3d_learning import arms, describe
from g3s_true_axes import true_params

from nsp import config, sheaf, sphere
from nsp import pgraph as pg
from nsp import reservoir as rs

READOUTS = {"relu": (None, None), "linear": (math.inf, None), "default": (1.0, pg.NONLINEAR)}  # mu to start, mus to try
FORMS = {"relu": "split", "linear": "split_linear", "default": "split_default"}   # perfect edges' features per readout


def parse(name):
    """'tied_now_2_default' -> ('tied', 'now', 2, 'default')."""
    edges, sent, hops, readout = name.split("_")
    return edges, sent, int(hops), readout


def pick(F, target, b, fit, val, train, grid, mus=None):
    """A shared readout on fixed features, its ridge (and, linear by default, its nonlinear block's ridge) chosen as the
    graphs' are: solved on the runs `fit`, scored on the held-out runs `val`, solved again on all the training runs
    `train`. Returns the predictions (as F's copies) and the ridges."""
    linear = None if mus is None else (F.shape[2] - 1) // 4 + 1
    pairs = [(lam, None) for lam in grid] if mus is None else [(lam, mu) for mu in mus for lam in grid]
    G, C = pg.gram(F[fit][..., b:-1], target[fit][..., b + 1:], True)
    scores = []
    for lam, mu in pairs:
        R = pg.solve(G, C, lam, mu, linear).expand(F.shape[1], -1, -1)
        yv = torch.einsum("vfd,bvft->bvdt", R, F[val][..., b:-1])
        scores.append(float(((yv - target[val][..., b + 1:]) ** 2).mean()))
    lam, mu = pairs[int(np.argmin(scores))]
    R = pg.solve(*pg.gram(F[train][..., b:-1], target[train][..., b + 1:], True), lam, mu, linear)
    return torch.einsum("vfd,bvft->bvdt", R.expand(F.shape[1], -1, -1), F), lam, mu


def perfect(P, edges, Y, b, mus, fit, val, train, grid):
    """Perfect edges in G3's design (split vertices, two hops, the second a tick late), read with every readout."""
    out = {}
    with torch.no_grad():
        for readout, (_, tried) in READOUTS.items():
            F, target = oracle_features(P, edges, Y, mus, 2, 1, FORMS[readout])
            yo, lam, mu = pick(F, target, b, fit, val, train, grid, tried)
            out[readout] = (yo.reshape(Y.shape), lam, mu)
            del F, target, yo
    return out


def read_all(g, Y, b, fit, val, train, grid):
    """A graph's edges, as they are, read with every readout, each with its ridges chosen afresh."""
    out = {}
    for readout, (start, tried) in READOUTS.items():
        g.mu = start
        pg.select_ridge(g, Y[train], fit, val, b, grid, tried)
        with torch.no_grad():
            out[readout] = (g.forward(Y, train, b)["yhat"], g.lam, g.mu)
    return out


def effective(spec, p):
    """The maps an edge reads with: a difference edge's P^b is -P^a."""
    return pg.Params(p.Pa, -p.Pa, p.Qa, p.Qb, p.Ea, p.Eb) if spec.config == "diff" else p


def setting(cfg, seed, k, q):
    """G3's world, one layout at one noise level: fixed edges with every readout, and the four learned graphs."""
    p = cfg["g4"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr, grid = p["train_runs"], pg.FINE_RIDGES
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    lrng = np.random.default_rng([seed, k])                                 # R1's layout stream
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)                                             # R1's stream for this level
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    preds = {"exact": xpred[:, b:-1].reshape(clean_next.shape)}
    ref, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    preds["part1"] = ref["tank_shared2"]
    tank_mus = tuple(mus) + (0j,)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())     # (runs, n, 2, T)
    on_test = lambda yhat: yhat.reshape(Y.shape)[test][..., b:-1].numpy().transpose(0, 3, 1, 2)
    ridges, info, arrays = {}, {}, {}

    for readout, (yo, lam, mu) in perfect(P, edges, Y, b, tank_mus, fit, val, train_all, grid).items():
        preds[f"perfect_{readout}"], ridges[f"perfect_{readout}"] = on_test(yo), (lam, mu)

    spec = pg.Spec.build(n, springs, "tied", 2, p["r"], 0)                  # G3s's graph, along the true axes
    g = pg.Graph.make(spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                      split=p["split"], hops=2, send="now")
    g.params = true_params(spec, P)
    for readout, (yhat, lam, mu) in read_all(g, Y, b, fit, val, train_all, grid).items():
        preds[f"true_{readout}"], ridges[f"true_{readout}"] = on_test(yhat), (lam, mu)

    for name in p["learned"]:
        kind, sent, hops, readout = parse(name)
        start, tried = READOUTS[readout]
        spec = pg.Spec.build(n, springs, kind, 2, p["r"], 0)
        grng = np.random.default_rng([seed, k, i, 100 + p["g1_variants"].index("tied")])    # G3's stream for tied edges
        g = pg.Graph.make(spec, n, 2, T, grng, p["reservoir"], tank_mus, share=p["share"], split=p["split"],
                          hops=hops, send=sent, mu=start)
        t0 = time.time()
        g.lam = 1e-8
        g.params = pg.granger_init(g, Y[train_all], fit, b, grng)
        out = pg.train(g, Y[train_all], fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"], mus=tried)
        seconds = time.time() - t0
        ridges[name] = (pg.select_ridge(g, Y[train_all], fit, val, b, grid, tried), g.mu)
        with torch.no_grad():
            preds[name] = on_test(g.forward(Y, train_all, b)["yhat"])
        info[name] = {"seconds": seconds, "parameters": pg.count_parameters(g), "best_energy": out["best"],
                      "arms": describe(arms(spec, effective(spec, g.params), P))}
        arrays[f"params/{name}/{k}/{q}/Pa"] = g.params.Pa.numpy()
        arrays[f"params/{name}/{k}/{q}/Pb"] = effective(spec, g.params).Pb.numpy()
        arrays[f"curve/{name}/{k}/{q}"] = np.array(out["curve"])
        if name == "tied_now_2_relu":                    # G3's learned edges, read with every readout
            for r2, (yhat, lam, mu) in read_all(g, Y, b, fit, val, train_all, grid).items():
                preds[f"g3edges_{r2}"], ridges[f"g3edges_{r2}"] = on_test(yhat), (lam, mu)

    row = {"layout": k, "q": q, "springs": springs, "ridges": ridges, "learned": info}
    row["clean"] = {m: float(((v - clean_next) ** 2).mean() / sigma**2) for m, v in preds.items()}
    row["over_exact"] = {m: row["clean"][m] / row["clean"]["exact"] for m in preds}
    show = ["part1", "perfect_relu", "perfect_linear", "perfect_default", "true_default", "g3edges_default"] + p["learned"]
    print(f"layout {k} q {q:g}: " + ", ".join(f"{m} {100 * (row['over_exact'][m] - 1):.2f}%" for m in show), flush=True)
    return row, arrays


def swing_data(w, P, edges, p, amp, runs, rng):
    """N1's large swings, simulated exactly: clean states (runs, T, 4n) and measured tilts (runs, T, n, 2)."""
    n = len(P)
    x0 = sphere.initial_states(n, runs, amp, rng, w.omega0)
    X = sphere.simulate(w, P, edges, [(p["steps"] - 1, None)], x0, substeps=p["substeps"])
    Y = X[..., rs.position_index(n)].reshape(runs, p["steps"], n, 2)
    return X, Y + rng.normal(0.0, p["noise"] * amp, Y.shape)


def swing_setting(cfg, seed, k, amp, wi):
    """N1's world of large swings, one layout at one swing: perfect edges with every readout, and Part 1's readout."""
    p = cfg["g4"]
    w = config.world_from(cfg)
    b, n, ntr, grid = p["burn"], p["n"], p["train_runs"], pg.FINE_RIDGES
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    lrng = np.random.default_rng([seed, 100 + k])                           # N1's layout stream for its swing worlds
    P = sheaf.layout(n, lrng, p["swing_box"], p["swing_min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    _, Ytr = swing_data(w, P, edges, p, amp, ntr, np.random.default_rng([seed, 100 + k, wi, 0]))
    Xte, Yte = swing_data(w, P, edges, p, amp, p["test_runs"], np.random.default_rng([seed, 100 + k, wi, 1]))
    sigma = p["noise"] * amp
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    ref, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    preds, ridges = {"part1": ref["tank_shared2"]}, {}
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
    for readout, (yo, lam, mu) in perfect(P, edges, Y, b, tuple(mus) + (0j,), fit, val, train_all, grid).items():
        preds[f"perfect_{readout}"] = yo[test][..., b:-1].numpy().transpose(0, 3, 1, 2)
        ridges[f"perfect_{readout}"] = (lam, mu)
    row = {"layout": k, "swing": amp, "ridges": ridges}
    row["clean"] = {m: float(((v - clean_next) ** 2).mean() / sigma**2) for m, v in preds.items()}
    row["over_linear"] = {m: row["clean"][m] / row["clean"]["perfect_linear"] for m in preds}
    print(f"swing {amp:g} layout {k}: " + ", ".join(f"{m} {row['over_linear'][m]:.3f}" for m in preds)
          + f" (default's nonlinear ridge {ridges['perfect_default'][1]:g})", flush=True)
    return row


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["g4"]
    rows, arrays = [], {}
    for k in range(p["layouts"]):                      # one setting at a time: learning needs ~3.4 GB
        for q in p["levels"]:
            row, arr = setting(cfg, seed, k, q)
            rows.append(row)
            arrays.update(arr)
    swings = [swing_setting(cfg, seed, k, amp, wi) for amp, wi in zip(p["swing_amplitudes"], p["swing_world_index"])
              for k in range(p["swing_layouts"])]
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {m: float(np.median([r["over_exact"][m] for r in sel])) for m in sel[0]["over_exact"]}
    for amp in p["swing_amplitudes"]:
        sel = [r for r in swings if r["swing"] == amp]
        summary[f"swing_{amp:g}"] = {m: float(np.median([r["over_linear"][m] for r in sel])) for m in sel[0]["over_linear"]}
    return {"rows": rows, "swings": swings, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, arrays


if __name__ == "__main__":
    main("g4", run)
