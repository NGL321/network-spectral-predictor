"""S2b: learning with bodies the graph never senses. On S2a's layouts, runs, hidden bodies and graph.

S2a learned the graph with every body sensed and only then hid some. Here the hidden bodies are never sensed, in
training or in test: the graph has a vertex for each (the springs are known, as in S0 and S2a) and must learn its
edges and readout from the sensed bodies alone. Learning alternates with inference, as predictive coding does:

  start     the sensed bodies' own graph (their springs among them), fitted in closed form, gives the sensed springs'
            angles and a readout; what it cannot explain points at the hidden bodies: a spring from a hidden body
            pulls its sensed end along the spring's axis, so the largest direction of that end's unexplained motion is
            the spring's starting angle (a spring between two hidden bodies starts at a random angle)
  infer     the whole graph's own smoother (`nsp.pgraph_ss.smooth`) estimates the hidden bodies on every training run
            from the sensed readings before and after
  learn     the closed-form fit on the runs completed with those estimates gives every edge's angle and the readout
  repeat    infer and learn, `em_iterations` times; then S0's learner (`learner`) on the last completed runs

Predictors of the sensed bodies' next tilts on the test runs, all with the hidden bodies withheld:
  exact_partial   the exact Kalman filter given the same partial readings: the yardstick
  privileged      S2a's graph (learned with every body sensed) through its own filter: what never sensing costs
  em              the graph learned without the hidden bodies, through its own filter
"""

import os
import time

import numpy as np
import torch
from common import finished, main
from g1_memory import data, tank_reference
from learner import finish, learn
from s2_hidden import graph, learn_linear

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs


def filter_eval(g, Yc, train_all, test, b, Xq, sensed, prior, score):
    """The graph's readout solved on the (completed) training runs, then its own filter on the test runs."""
    with torch.no_grad():
        out = g.forward(Yc, train_all, b)
    lg = ss.linear_graph(g, out["Rv"])
    prof = ss.innovations(Yc[train_all], out["yhat"][train_all], b)
    pred, est = ss.kalman(lg, Xq, sensed, prof, prior)
    return score(pred, est)


def angle_errors(g, springs, P, which):
    """The given springs' angle errors, in degrees, against their true axes."""
    nax = sheaf.axes(P, springs)
    off = np.degrees(np.abs(pg.wrap(pg.angles(g.params).detach().numpy() - np.arctan2(nax[:, 1], nax[:, 0]))))
    return off[which]


def em(p, n, T, springs, hidden, tank_mus, Y, train_all, fit, val, folds, b, P, rng):
    """Learn the whole graph without ever reading the hidden bodies (see the module's description). Y holds every run,
    the hidden bodies' entries never read. Returns the graph, the completed training runs and the history."""
    hid = set(hidden)
    sensed_bodies = [v for v in range(n) if v not in hid]
    copies = np.ones(2 * n, bool)
    for v in hidden:
        copies[2 * v:2 * v + 2] = False
    Yt = Y[train_all]
    runs = Yt.shape[0]
    prior = p["amplitude"] ** 2 + (p["noise"] * p["amplitude"]) ** 2
    touches = np.array([a in hid or c in hid for a, c in springs])
    history = []

    # start: the sensed bodies' own graph and what it cannot explain
    idx = {v: j for j, v in enumerate(sensed_bodies)}
    sub = [(idx[a], idx[c]) for a, c in springs if a in idx and c in idx]
    if not sub:
        raise ValueError("no springs among the sensed bodies: their graph has no readout for messages to lend")
    gs = graph(p, len(sensed_bodies), T, sub, tank_mus)
    gs.lam = 1e-8
    gs.params = pg.granger_init(gs, Yt[:, sensed_bodies], fit, b, np.random.default_rng(0))
    pg.select_ridge(gs, Yt[:, sensed_bodies], fit, val, b, pg.FINE_RIDGES)
    with torch.no_grad():
        outs = gs.forward(Yt[:, sensed_bodies], train_all, b)
    resid = (Yt[:, sensed_bodies][..., b + 1:] - outs["yhat"][..., b:-1]).numpy()        # (runs, ns, 2, T')
    cov = np.einsum("rsit,rsjt->sij", resid, resid) / (resid.shape[0] * resid.shape[-1])
    theta_sub = pg.angles(gs.params).detach().numpy()
    theta = np.empty(len(springs))
    for j, (a, c) in enumerate(springs):
        if a in idx and c in idx:
            theta[j] = theta_sub[sub.index((idx[a], idx[c]))]
        elif a in idx or c in idx:
            s = idx[a] if a in idx else idx[c]
            v = np.linalg.eigh(cov[s])[1][:, -1]                     # its unexplained motion's largest direction
            theta[j] = np.arctan2(v[1], v[0])
        else:
            theta[j] = rng.uniform(0.0, np.pi)
    g = graph(p, n, T, springs, tank_mus)
    g.params, g.lam = pg.at_angles(g.params, torch.from_numpy(theta)), gs.lam
    history.append({"step": "start", "hidden_springs_deg": angle_errors(g, springs, P, touches).tolist(),
                    "other_springs_deg": angle_errors(g, springs, P, ~touches).tolist()})
    # The readout to infer with first. The sensed graph's own readout cannot serve: missing the hidden pull, it
    # inflates its message weights to make up for it. One readout serves every body, so it is solved on the bodies
    # whose every spring leads to a sensed body, through one hop (a second would bring the hidden bodies back in).
    complete = [v for v in sensed_bodies if not any(v in sp and (sp[0] in hid or sp[1] in hid) for sp in springs)]
    if complete:
        g1 = pg.Graph.make(g.spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                           split=p["split"], hops=1, send="now", mu=float("inf"))
        g1.params, g1.lam = g.params, gs.lam
        with torch.no_grad():
            fv, targets, rows, _ = g1.vertices(Yt, slice(None), b)
            keep = torch.as_tensor(np.flatnonzero(np.repeat(np.isin(np.arange(n), complete), 2)))
            Rv = g1.readout(fv[fit][:, keep][..., rows], targets[fit][:, keep][..., rows + 1])
            yh = torch.einsum("vfd,bvft->bvdt", Rv[:1].expand(len(keep), -1, -1), fv[:, keep])
        lg = ss.linear_graph(g1, Rv[:1].expand(2 * n, -1, -1))
        prof = ss.innovations(targets[:, keep], yh, b)
    else:                                                            # none: the sensed graph's readout after all
        lg = ss.linear_graph(g, outs["Rv"])
        prof = ss.innovations(Yt[:, sensed_bodies], outs["yhat"], b)
    history[-1]["complete_bodies"] = complete

    Yc = Y.clone()
    for it in range(p["em_iterations"]):
        Xt = Yc[train_all].numpy().reshape(runs, 2 * n, T)
        sm = ss.smooth(lg, Xt, copies, prof, prior)                  # infer the hidden bodies on every training run
        Yc[train_all] = torch.from_numpy(sm.reshape(runs, n, 2, T))
        Yc[train_all][:, sensed_bodies] = Yt[:, sensed_bodies]     # (the sensed copies are their readings already)
        g.params = pg.granger_init(g, Yc[train_all], fit, b, np.random.default_rng(0))   # learn, in closed form
        pg.select_ridge(g, Yc[train_all], fit, val, b, pg.FINE_RIDGES)
        with torch.no_grad():
            out = g.forward(Yc, train_all, b)
        lg = ss.linear_graph(g, out["Rv"])
        prof = ss.innovations(Yc[train_all], out["yhat"][train_all], b)
        history.append({"step": f"em {it + 1}", "hidden_springs_deg": angle_errors(g, springs, P, touches).tolist(),
                        "other_springs_deg": angle_errors(g, springs, P, ~touches).tolist()})
    learn(p, g, Yc[train_all], fit, val, folds, b, None)              # S0's learner on the completed runs
    finish(g, Yc[train_all], fit, val, b, None)
    history.append({"step": "learner", "hidden_springs_deg": angle_errors(g, springs, P, touches).tolist(),
                    "other_springs_deg": angle_errors(g, springs, P, ~touches).tolist()})
    return g, Yc, history


def setting(cfg, seed, k, q):
    p = cfg["s2b"]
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
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    clean_q = clean_next.reshape(clean_next.shape[:2] + (2 * n,)).transpose(0, 2, 1)       # (runs, 2n, T')
    Yflat = Yte.reshape(Yte.shape[:2] + (-1,))
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    tank_mus = tuple(mus) + (0j,)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())     # (runs, n, 2, T)
    Xq = Y[test].numpy().reshape(p["test_runs"], 2 * n, T)
    prior = p["amplitude"] ** 2 + sigma**2

    def err(pred, copies):
        return float(((pred[:, copies, b:-1] - clean_q[:, copies]) ** 2).mean() / sigma**2)

    t0 = time.time()
    privileged = learn_linear(p, graph(p, n, T, springs, tank_mus), Y[train_all], fit, val, folds, b)
    privileged_seconds = time.time() - t0
    hrng = np.random.default_rng([seed, k, 200])                            # S2a's hidden bodies
    order = hrng.permutation(n)
    rows = []
    for hidden in [sorted(order[:h].tolist()) for h in p["hidden_counts"]]:
        sensed = np.ones(2 * n, bool)
        for v in hidden:
            sensed[2 * v:2 * v + 2] = False
        sc, hc = np.flatnonzero(sensed), np.flatnonzero(~sensed)
        score = lambda pred, est, sc=sc, hc=hc: {"sensed": err(pred, sc), "hidden_estimate": float(
            ((est[:, hc, b + 1:] - clean_q[:, hc]) ** 2).mean() / sigma**2)}
        res = {}
        _, xpart, _ = rs.kalman_partial(Phi, q, sigma**2, P0, Yflat, sensed)
        res["exact_partial"] = {"sensed": err(xpart.transpose(0, 2, 1), sc)}
        res["privileged"] = filter_eval(privileged, Y, train_all, test, b, Xq, sensed, prior, score)
        t1 = time.time()
        g, Yc, history = em(p, n, T, springs, hidden, tank_mus, Y, train_all, fit, val, folds, b, P,
                            np.random.default_rng([seed, k, 400, len(hidden)]))
        res["em"] = {**filter_eval(g, Yc, train_all, test, b, Xq, sensed, prior, score),
                     "history": history, "seconds": time.time() - t1}
        touches = np.array([a in hidden or c in hidden for a, c in springs])
        res["privileged"]["hidden_springs_deg"] = angle_errors(privileged, springs, P, touches).tolist()
        base = res["exact_partial"]["sensed"]
        for arm in res.values():
            arm["over_exact_partial"] = arm["sensed"] / base
        rows.append({"layout": k, "q": q, "springs": springs, "hidden": hidden, "arms": res,
                     "privileged_seconds": privileged_seconds})
        h_em = np.median(history[-1]["hidden_springs_deg"])
        print(f"layout {k} q {q:g} hidden {hidden}: privileged {100 * (res['privileged']['over_exact_partial'] - 1):.2f}%, "
              f"em {100 * (res['em']['over_exact_partial'] - 1):.2f}% | hidden springs' angle error: start "
              f"{np.median(history[0]['hidden_springs_deg']):.2f}°, em {h_em:.3f}°, privileged "
              f"{np.median(res['privileged']['hidden_springs_deg']):.3f}°", flush=True)
    return rows


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s2b"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows += finished((k, q), lambda k=k, q=q: (setting(cfg, seed, k, q), {}))[0]
    summary = {}
    for q in p["levels"]:
        for h in p["hidden_counts"]:
            sel = [r for r in rows if r["q"] == q and len(r["hidden"]) == h]
            summary[f"{q}/{h}"] = {a: float(np.median([r["arms"][a]["over_exact_partial"] for r in sel]))
                                   for a in ("privileged", "em")}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s2b", run)
