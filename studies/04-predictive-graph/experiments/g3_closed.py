"""G3: the fixes together. Split vertices, edges that pass on their current state beside their prediction, and a
second hop that arrives a tick late, on G1's layouts and runs.

G1 left the learned graph at 8.2% (main) and 39% (quietest) more error variance than the exact Kalman filter, against
Part 1's 0.6% and 3.6% with the sheaf given. G1s and G1b priced three choices behind the gap: the readout's size (split
vertices, G1b), what an edge passes on (its predicted next state loses against its current one in the quiet world),
and reach (while the senses are clamped a vertex hears its neighbours but never theirs). G3 changes all three:

  split vertices   each vertex two copies of one column, one per tilt direction, one readout for all (G1b)
  sent             an edge's message carries its current state and its predicted next state ("both"), or the state
                   only ("now"), each through the same embedding
  hops = 2         an edge also reads, through the same projections, the messages its ends received a tick earlier
                   from their own springs: a second hop, a tick late. For tied edges along the springs' axes that is
                   a quarter of L^2 y(t - 1) (tested)

Variants are named edges_sent_hops. Every graph starts from G1's closed-form conditional fit of the first hop and is
refined by the gradient of the vertices' error through both hops, as in G1. References on the same data: the exact
Kalman filter, Part 1's readout through one and two hops of the given sheaf, and perfect edges for split vertices
through one hop and through two hops with the second a tick late (the true pulls, G1s's oracle): the best this design
could do with its edges exact.
"""

import multiprocessing as mp
import os
import time

import numpy as np
import torch
from common import main
from g1_memory import data, tank_reference
from g1s_sensitivity import oracle_reach

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def parse(name):
    """'tied_both_2' -> ('tied', 'both', 2)."""
    edges, sent, hops = name.split("_")
    return edges, sent, int(hops)


def setting(args):
    """One layout at one noise level: every variant and reference. Runs in its own process, sharing the cores."""
    cfg, seed, k, q = args
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // cfg["g3"]["workers"]))
    p = cfg["g3"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    lrng = np.random.default_rng([seed, k])                     # R1's layout stream
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    axes = sheaf.axes(P, springs)
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)                                 # R1's stream for this level
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    preds = {"exact": xpred[:, b:-1].reshape(clean_next.shape)}
    ref, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    preds.update(ref)
    tank_mus = tuple(mus) + (0j,)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())     # (runs, n, 2, T)
    with torch.no_grad():
        for key, hops, late in (("perfect_1", 1, 0), ("perfect_2late", 2, 1)):
            yo, _ = oracle_reach(P, edges, Y, b, tank_mus, ntr, hops, late, "split")
            preds[key] = yo[test][..., b:-1].numpy().transpose(0, 3, 1, 2)
    row = {"layout": k, "q": q, "springs": springs, "variants": {}}
    arrays = {}
    for name in p["variants"]:
        kind, sent, hops = parse(name)
        spec = pg.Spec.build(n, springs, kind, 2, p["r"], 0)
        grng = np.random.default_rng([seed, k, i, 100 + p["g1_variants"].index(kind)])   # G1's stream for the edges
        g = pg.Graph.make(spec, n, 2, T, grng, p["reservoir"], tank_mus, share=p["share"], split=p["split"],
                          hops=hops, send=sent)
        t0 = time.time()
        g.lam = 1e-8
        g.params = pg.granger_init(g, Y[train_all], fit, b, grng)
        info = {"start_axis_error_deg": pg.axis_errors(pg.axis_alignment(spec, g.params, axes, springs))}
        with torch.no_grad():
            start = g.forward(Y, train_all, b)["yhat"][test][..., b:-1].numpy().transpose(0, 3, 1, 2)
        info["start_clean"] = float(((start - clean_next) ** 2).mean() / sigma**2)
        out = pg.train(g, Y[train_all], fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"])
        with torch.no_grad():
            f = g.forward(Y, train_all, b)
        preds[name] = f["yhat"][test][..., b:-1].numpy().transpose(0, 3, 1, 2)
        info.update({"seconds": time.time() - t0, "parameters": pg.count_parameters(g), "ridge": g.lam})
        align = pg.axis_alignment(spec, g.params, axes, springs)
        info["alignment"] = {a: float(np.mean(v)) for a, v in align.items()}
        info["axis_error_deg"] = pg.axis_errors(align)
        arrays[f"curve/{k}/{q}/{name}"] = np.array(out["curve"])
        row["variants"][name] = info
    row["clean"] = {m: float(((v - clean_next) ** 2).mean() / sigma**2) for m, v in preds.items()}
    row["over_exact"] = {m: row["clean"][m] / row["clean"]["exact"] for m in preds}
    for info in row["variants"].values():
        info["start_over_exact"] = info["start_clean"] / row["clean"]["exact"]
    line = f"layout {k} q {q:g}: " + ", ".join(f"{m} {100 * (r - 1):.1f}%" for m, r in row["over_exact"].items()
                                              if m != "exact")
    return row, arrays, line


def run(cfg: dict, seed: int):
    p = cfg["g3"]
    jobs = [(cfg, seed, k, q) for k in range(p["layouts"]) for q in p["levels"]]
    rows, arrays = [], {}
    with mp.get_context("spawn").Pool(p["workers"]) as pool:
        for row, arr, line in pool.imap_unordered(setting, jobs):
            print(line, flush=True)
            rows.append(row)
            arrays.update(arr)
    rows.sort(key=lambda r: (r["layout"], p["levels"].index(r["q"])))
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {m: float(np.median([r["over_exact"][m] for r in sel])) for m in sel[0]["over_exact"]}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, arrays


if __name__ == "__main__":
    main("g3", run)
