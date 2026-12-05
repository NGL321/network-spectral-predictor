"""G1b: G1's graphs with split vertices. Is the readout's size what keeps Part 2 behind Part 1 at equal reach?

G1's vertex readout is shared by every vertex but sees each vertex whole: both directions' readings and messages,
through ON/OFF pairs on the input and on the states, 450 numbers in all. Part 1's readout was one weight per tank
feature, the same for both directions: 28 numbers through one hop. With perfect edges, the readout's size alone
separated the two (diagnostics on seed 9, confirmed on G1's layout 0). Here each vertex becomes two copies of one
column, one per tilt direction: copy (v, i) reads direction i of its reading and of its message and predicts that
direction, and one readout serves every direction of every vertex (113 numbers, ReLU pairs kept). Everything else is
G1's: the world, layouts, runs, edges, the closed-form start and the gradient refinement, each graph rebuilt from G1's
own random stream so every score pairs with G1's.

References on the same data: the exact Kalman filter (the yardstick), Part 1's tank readout through one and two hops,
and perfect edges (the true spring pull) into split vertices.
"""

import time

import numpy as np
import torch
from common import main
from g1_memory import data, tank_reference, variant

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def oracle_split(P, edges, Y, b, mus, ntr, lam=1e-8):
    """Split vertex tanks fed their direction's reading and true spring pull (L y), one shared readout for every
    direction of every vertex: what perfect edges give split vertices. Y (runs, n, 2, T), training runs first."""
    runs, n, d, T = Y.shape
    L = torch.from_numpy(sheaf.sheaf_laplacian(P, edges))
    LY = torch.einsum("ij,bjt->bit", L, Y.reshape(runs, n * d, T)).reshape(Y.shape)
    X = torch.stack([Y, LY], 3).reshape(runs, n * d, 2, T)
    G = pg.spectra([pg.LinearReservoir.tank(4, mus)] * (n * d), T)
    fv = pg.features(pg.filt(pg.onoff(X, 2), G))
    target = Y.reshape(runs, n * d, 1, T)
    R = pg.ridge(fv[:ntr][..., b:-1], target[:ntr][..., b + 1:], lam, shared=True)
    return torch.einsum("vfd,bvft->bvdt", R, fv).reshape(Y.shape)


def run(cfg: dict, seed: int):
    p = cfg["g1b"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    rows, arrays = [], {}
    for k in range(p["layouts"]):
        lrng = np.random.default_rng([seed, k])                 # R1's layout stream
        P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
        edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
        springs = [tuple(sorted(e)) for e in edges]
        axes = sheaf.axes(P, springs)
        Phi = sheaf.exact_step(w, P, edges)
        P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
        for q in p["levels"]:
            i = p["r1_levels"].index(q)                         # R1's stream for this level
            Xtr, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
            Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
            clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
            _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
            preds = {"exact": xpred[:, b:-1].reshape(clean_next.shape)}
            ref, mus = tank_reference(P, edges, Ytr, Yte, b, p)
            preds.update(ref)
            tank_mus = tuple(mus) + (0j,)
            Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())   # (runs, n, 2, T)
            with torch.no_grad():
                preds["oracle_split"] = oracle_split(P, edges, Y, b, tank_mus, ntr)[test][..., b:-1].numpy().transpose(
                    0, 3, 1, 2)
            row = {"layout": k, "q": q, "springs": springs, "variants": {}}
            for name in p["variants"]:
                spec, _ = variant(name, n, springs, p)
                grng = np.random.default_rng([seed, k, i, 100 + p["g1_variants"].index(name)])   # G1's stream
                g = pg.Graph.make(spec, n, 2, T, grng, p["reservoir"], tank_mus, share=p["share"], split=p["split"])
                t0 = time.time()
                info = {}
                if spec is not None:
                    g.lam = 1e-8
                    g.params = pg.granger_init(g, Y[train_all], fit, b, grng)
                    with torch.no_grad():
                        start = g.forward(Y, train_all, b)["yhat"][test][..., b:-1].numpy().transpose(0, 3, 1, 2)
                    info["start_axis_error_deg"] = pg.axis_errors(pg.axis_alignment(spec, g.params, axes, springs))
                    info["start_clean"] = float(((start - clean_next) ** 2).mean() / sigma**2)
                out = pg.train(g, Y[train_all], fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"])
                with torch.no_grad():
                    f = g.forward(Y, train_all, b)
                key = f"{name}_split"
                preds[key] = f["yhat"][test][..., b:-1].numpy().transpose(0, 3, 1, 2)
                info.update({"seconds": time.time() - t0, "parameters": pg.count_parameters(g), "ridge": g.lam})
                arrays[f"curve/{k}/{q}/{key}"] = np.array(out["curve"])
                if spec is not None:
                    align = pg.axis_alignment(spec, g.params, axes, springs)
                    info["alignment"] = {a: float(np.mean(v)) for a, v in align.items()}
                    info["axis_error_deg"] = pg.axis_errors(align)
                row["variants"][key] = info
            row["clean"] = {m: float(((v - clean_next) ** 2).mean() / sigma**2) for m, v in preds.items()}
            row["over_exact"] = {m: row["clean"][m] / row["clean"]["exact"] for m in preds}
            for info in row["variants"].values():
                if "start_clean" in info:
                    info["start_over_exact"] = info["start_clean"] / row["clean"]["exact"]
            rows.append(row)
            print(f"layout {k} q {q:g}: " + ", ".join(f"{m} {100 * (r - 1):.1f}%" for m, r in row["over_exact"].items()
                                                         if m != "exact"), flush=True)
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {m: float(np.median([r["over_exact"][m] for r in sel])) for m in sel[0]["over_exact"]}
    return {"rows": rows, "summary": summary, "sigma": sigma}, arrays


if __name__ == "__main__":
    main("g1b", run)
