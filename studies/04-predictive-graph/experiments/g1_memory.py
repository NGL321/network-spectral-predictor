"""G1: the predictive graph, memory only, in R1's linear world.

Part 2's first experiment. Every pendulum is a vertex clamped to its reading; every edge is a node that reads both of
its ends through learned projections. Each node owns a fixed random linear reservoir between ON/OFF ReLU pairs and
predicts its own next state. Edges' predictions, embedded into their targets and summed, perturb the targets'
reservoirs. Readouts are solved in closed form on each node's own energy; projections and embeddings learn by gradient
of the vertices' energy (the error against the clamped senses) on held-out runs. Same world, layouts and runs as R1
(named random streams), so every score pairs with Part 1's on identical data.

Variants:
  vertex          each vertex alone: its own reservoir, no edges
  free            directed edges u -> v and v -> u along the springs, each its own node (lifted: a linear projection)
  pair            one edge node per spring, reading both ends and writing both, with one embedding per end
  tied            as pair, with the embeddings fixed to the projections transposed: the sheaf's return path
  free_bilinear   free, with a product channel added to every edge
  free_allpairs   free, on every pair of bodies: do the springs stand out?
  free_leaky      free, with dense random leaky reservoirs (plus two input taps) in place of the tanks
  free_local      free, with every node its own readouts (local synapses) instead of one per family
Every reservoir is a copy of R1w's designed tank (decays at 1, 2, ..., 64 ticks plus three ringing modes in the
training band, and the current input) unless a variant says otherwise, and one readout serves all vertices and one
all edges: copies of one column. The readouts' ridge is chosen on the held-out training runs.
References on the same data:
  exact           the exact Kalman filter (true model, true noise): the yardstick
  tank_shared1    Part 1 (R1w's tank): one shared readout on the own tank and one hop of the sheaf (closed form)
  tank_shared2    the same through two hops: Part 1's best
  oracle_edges    the vertex tank fed the true spring pull, the sheaf Laplacian of the readings: what perfect
                  instantaneous edges would give this vertex
Scoring as in Part 1: one-step error variance on the clean next tilt, over the exact filter's. Also: how well each
learned edge lines up with its spring's axis, how predictable each edge's own state is, and (all pairs) whether cutting
an edge raises the held-out energy more for springs than for non-springs.
"""

import time

import numpy as np
import torch
from common import main

from nsp import config, metrics, sheaf, sphere
from nsp import pgraph as pg
from nsp import reservoir as rs


def data(w, P, edges, p, q, runs, rng):
    """R1's world: clean states (runs, T, 4n) and measured tilts (runs, T, n, 2)."""
    n = len(P)
    Phi = sheaf.exact_step(w, P, edges)
    X = rs.simulate_noisy(Phi, sphere.initial_states(n, runs, p["amplitude"], rng, w.omega0), p["steps"] - 1, q, rng)
    Y = X[..., rs.position_index(n)].reshape(runs, p["steps"], n, 2)
    return X, Y + rng.normal(0.0, p["noise"] * p["amplitude"], Y.shape)


def tank_reference(P, edges, Ytr, Yte, b, p):
    """Part 1's readouts on R1w's tank (tuned to the training runs' band): one set of weights shared by every body,
    own tank plus one or two hops of the sheaf in body frames. Returns test predictions per reach and the modes."""
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ytr, axis=1) * p["ring_scale"], p["ring_decay"])
    R = rs.spring_frames(P, edges)
    Lf = rs.laplacian_in_frames(sheaf.sheaf_laplacian(P, edges), R)
    Ftr, Fte = tank.run(rs.to_frames(Ytr, R), axis=1), tank.run(rs.to_frames(Yte, R), axis=1)
    out = {}
    for reach in (1, 2):
        wr = rs.fit_shared(Ftr[:, b:-1], rs.to_frames(Ytr, R)[:, b + 1:], Lf, reach)
        out[f"tank_shared{reach}"] = rs.from_frames(rs.predict_shared(Fte[:, b:-1], Lf, wr, reach), R)
    return out, tank.mus


def oracle_edges(P, edges, Y, b, mus, ntr, lam=1e-8):
    """The vertex tank fed its reading and the true spring pull (the sheaf Laplacian of the readings), one shared
    readout: what perfect instantaneous edges would give. Y (runs, n, 2, T), training runs first."""
    n, T = Y.shape[1], Y.shape[-1]
    L = torch.from_numpy(sheaf.sheaf_laplacian(P, edges))
    LY = torch.einsum("ij,bjt->bit", L, Y.reshape(len(Y), 2 * n, T)).reshape(Y.shape)
    G = pg.spectra([pg.LinearReservoir.tank(8, mus)] * n, T)
    fv = pg.features(pg.filt(pg.onoff(torch.cat([Y, LY], 2), 2), G))
    R = pg.ridge(fv[:ntr][..., b:-1], Y[:ntr][..., b + 1:], lam, shared=True)
    return torch.einsum("vfd,bvft->bvdt", R, fv)


def variant(name, n, springs, p):
    """The edge spec a variant asks for (None: vertices only) and the pairs it wires."""
    if name == "vertex":
        return None, []
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)] if name == "free_allpairs" else springs
    kind = {"pair": "pair", "tied": "tied"}.get(name, "free")
    return pg.Spec.build(n, pairs, kind, 2, p["r"], p["rb"] if name == "free_bilinear" else 0), pairs


def run(cfg: dict, seed: int):
    p = cfg["g1"]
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
            tank_mus = tuple(mus) + (0j,)                       # R1w's tank, plus the current input
            Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())   # (runs, n, 2, T)
            with torch.no_grad():
                yo = oracle_edges(P, edges, Y, b, tank_mus, ntr)
            preds["oracle_edges"] = yo[test][..., b:-1].numpy().transpose(0, 3, 1, 2)
            row = {"layout": k, "q": q, "springs": springs, "variants": {}}
            for vi, name in enumerate(p["variants"]):
                spec, pairs = variant(name, n, springs, p)
                grng = np.random.default_rng([seed, k, i, 100 + vi])
                kind = "leaky" if name == "free_leaky" else p["reservoir"]
                g = pg.Graph.make(spec, n, 2, T, grng, kind, tank_mus, p["leaky_vertex_units"],
                                  p["leaky_edge_units"], p["leak"], p["share"] and name != "free_local")
                t0 = time.time()
                if spec is not None:   # the closed-form start: each edge along what its source explains (conditionally)
                    g.lam = 1e-8
                    g.params = pg.granger_init(g, Y[train_all], fit, b, grng)
                    with torch.no_grad():
                        f0 = g.forward(Y, train_all, b)
                    start = f0["yhat"][test][..., b:-1].numpy().transpose(0, 3, 1, 2)
                    start_align = pg.axis_alignment(spec, g.params, axes, springs)
                out = pg.train(g, Y[train_all], fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"])
                with torch.no_grad():
                    f = g.forward(Y, train_all, b)              # readouts on all 20 training runs, then the test runs
                preds[name] = f["yhat"][test][..., b:-1].numpy().transpose(0, 3, 1, 2)
                info = {"seconds": time.time() - t0, "parameters": pg.count_parameters(g), "ridge": g.lam}
                arrays[f"curve/{k}/{q}/{name}"] = np.array(out["curve"])
                if spec is not None:
                    s_next, s_hat = f["s"][test][..., b + 1:].numpy(), f["shat"][test][..., b:-1].numpy()
                    info["edge_r2"] = float(1 - ((s_next - s_hat) ** 2).sum()
                                            / ((s_next - s_next.mean(axis=-1, keepdims=True)) ** 2).sum())
                    align = pg.axis_alignment(spec, g.params, axes, springs)
                    info["alignment"] = {key: float(np.mean(v)) for key, v in align.items()}
                    info["axis_error_deg"] = pg.axis_errors(align)
                    info["start_axis_error_deg"] = pg.axis_errors(start_align)
                    info["start_clean"] = float(((start - clean_next) ** 2).mean() / sigma**2)
                if name == "free_allpairs":
                    imp = pg.edge_importance(g, Y[train_all], fit, val, b)
                    score = {}
                    for (a_, b_), v in zip(spec.ends, imp):
                        key = tuple(sorted((int(a_), int(b_))))
                        score[key] = score.get(key, 0.0) + float(v)
                    keys = sorted(score)
                    truth = [key in springs for key in keys]
                    info["auroc"] = metrics.auroc([score[key] for key in keys], truth)
                    info["importance"] = {f"{u}-{v}": score[(u, v)] for u, v in keys}
                    info["importance_springs"] = [score[key] for key in keys if key in springs]
                    info["importance_others"] = [score[key] for key in keys if key not in springs]
                if name == "free" and k == 0 and q == p["main_q"]:
                    Pa, Pb, _, _ = (t.numpy() for t in pg.projections(g.params))
                    arrays["free_maps/Pa"], arrays["free_maps/Pb"] = Pa, Pb
                    arrays["free_maps/Eb"], arrays["free_maps/ends"] = g.params.Eb.numpy(), spec.ends
                    arrays["free_maps/axes"], arrays["free_maps/P"] = axes, P
                row["variants"][name] = info
            row["clean"] = {m: float(((v - clean_next) ** 2).mean() / sigma**2) for m, v in preds.items()}
            row["over_exact"] = {m: row["clean"][m] / row["clean"]["exact"] for m in preds}
            for name, info in row["variants"].items():
                if "start_clean" in info:
                    info["start_over_exact"] = info["start_clean"] / row["clean"]["exact"]
            rows.append(row)
            print(f"layout {k} q {q:g}: " + ", ".join(f"{m} {100 * (r - 1):.1f}%" for m, r in row["over_exact"].items()
                                                         if m != "exact"), flush=True)
            if k == 0 and q == p["main_q"]:
                body = 0
                arrays["example/clean"] = clean_next[0, :, body, 0]
                arrays["example/reading"] = Yte[0, b + 1:, body, 0]
                for m in ("exact", "tank_shared2", "vertex", "free", "free_leaky"):
                    if m in preds:
                        arrays[f"example/{m}"] = preds[m][0, :, body, 0]
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {m: float(np.median([r["over_exact"][m] for r in sel])) for m in sel[0]["over_exact"]}
    return {"rows": rows, "summary": summary, "sigma": sigma}, arrays


if __name__ == "__main__":
    main("g1", run)
