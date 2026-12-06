"""G1s: how precisely must the edges point, and how far must they reach? A companion to G1, on its layouts and runs.

Free edges are set along the true spring axes (each reads the difference across its spring, P^a = n / sqrt 2,
P^b = -n / sqrt 2, and writes along n), then every edge's projections, or every edge's embedding, are turned by the same
angle in a random direction per edge, and the graph is scored as in G1 (readouts re-solved, ridge chosen on held-out
training runs once, at the true axes). Also scored: an edge that reads only its source along the true axis (P^b = 0),
which a readout shared by all vertices cannot make up for. And along the true axes, what an edge passes on: G1's edges
embed their predicted next state; here, once, their current state instead (no edge reservoir or readout in the way).

Reach, and the readout's size. While the senses are clamped, an edge reads its ends' readings, so a vertex hears its
neighbours and never their neighbours: one hop. Perfect edges of longer reach are scored as G1's perfect edges are: the
vertex tank fed its reading and the true spring pull through one, two or three hops (L y, L^2 y, L^3 y, with L the sheaf
Laplacian), and once with the second hop a tick late, as it would arrive if edges read their ends' memories from the
tick before. Each is read out four ways: as in G1 (each vertex whole, ON/OFF pairs on the input and the states, one
readout for all vertices), split (each vertex as one copy of a column per direction, one readout for every direction:
G1b's), and both of these without the ReLU pairs (linear states); split and linear is Part 1's form.
"""

import numpy as np
import torch
from common import main
from g1_memory import data, tank_reference

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


GRID = (("whole", 1, 0), ("whole", 2, 0), ("whole", 2, 1), ("whole", 3, 0), ("split", 1, 0), ("split", 2, 0),
        ("split", 2, 1), ("whole_linear", 1, 0), ("whole_linear", 2, 0), ("split_linear", 1, 0), ("split_linear", 2, 0))


def rotate(v, a):
    return np.stack([v[:, 0] * np.cos(a) - v[:, 1] * np.sin(a), v[:, 0] * np.sin(a) + v[:, 1] * np.cos(a)], 1)


def oracle_reach(P, edges, Y, b, mus, ntr, hops, late=0, form="whole", lam=1e-8):
    """The vertex tank fed its reading and the true spring pull through `hops` hops (L y, L^2 y, ...), every hop past
    the first arriving `late` ticks late: what perfect edges reaching that far would give. One shared readout, as in
    G1's `oracle_edges` (which is hops = 1, form "whole"). Forms: "whole" (each vertex's channels together, ON/OFF pairs
    on the input and the states), "split" (one copy per vertex and direction, one readout for every direction), and
    either with "_linear" (no ReLU pairs). Y (runs, n, 2, T), training runs first. Returns the predictions (as Y) and
    the readout's size."""
    fv, target = oracle_features(P, edges, Y, mus, hops, late, form)
    R = pg.ridge(fv[:ntr][..., b:-1], target[:ntr][..., b + 1:], lam, shared=True)
    return torch.einsum("vfd,bvft->bvdt", R, fv).reshape(Y.shape), R[0].numel()


def oracle_features(P, edges, Y, mus, hops, late=0, form="whole"):
    """What `oracle_reach`'s readout sees and predicts: features (runs, copies, f, T) and targets (runs, copies, *, T).
    Every copy is one vertex (whole) or one vertex and direction (split). A form ending in "_default" gives the ReLU
    pairs' features in `nsp.pgraph.linear_first`'s basis, for a readout that is linear by default."""
    runs, n, d, T = Y.shape
    L = torch.from_numpy(sheaf.sheaf_laplacian(P, edges))
    parts, cur = [Y], Y
    for h in range(1, hops + 1):
        cur = torch.einsum("ij,bjt->bit", L, cur.reshape(runs, n * d, T)).reshape(Y.shape)
        parts.append(cur if h == 1 or not late else torch.nn.functional.pad(cur, (late, 0))[..., :T])
    if form.startswith("split"):
        X, target = torch.stack(parts, 3).reshape(runs, n * d, hops + 1, T), Y.reshape(runs, n * d, 1, T)
    else:
        X, target = torch.cat(parts, 2), Y
    G = pg.tank_spectra(mus, X.shape[1], T)
    if form.endswith("linear"):
        states = pg.filt(X, G)
        return torch.cat([states, torch.ones_like(states[:, :, :1])], 2), target
    if form.endswith("default"):
        return pg.linear_first(pg.filt(pg.onoff(X, 2), G)), target
    return pg.features(pg.filt(pg.onoff(X, 2), G)), target


def run(cfg: dict, seed: int):
    p = cfg["g1s"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    t = lambda x: torch.from_numpy(np.asarray(x, float))
    rows = []
    for k in range(p["layouts"]):
        lrng = np.random.default_rng([seed, k])
        P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
        edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
        springs = [tuple(sorted(e)) for e in edges]
        Phi = sheaf.exact_step(w, P, edges)
        P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
        for q in p["levels"]:
            i = p["r1_levels"].index(q)
            Xtr, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
            Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
            clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
            _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
            exact = ((xpred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean()
            _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
            Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
            spec = pg.Spec.build(n, springs, "free")
            nax = sheaf.axes(P, [tuple(e) for e in spec.ends])      # from each edge's source to its target
            g = pg.Graph.make(spec, n, 2, T, np.random.default_rng([seed, k, i, 300]), "tank", tuple(mus) + (0j,))
            zeros = t(np.zeros((spec.m, 0, 2)))

            def params(Pv, Ev, pb=1.0):
                return pg.Params(t(Pv[:, None, :]), t(-pb * Pv[:, None, :] + 1e-12), zeros, zeros,
                                 t(-Ev[:, :, None]), t(Ev[:, :, None]))

            def score(prm):
                with torch.no_grad():
                    yhat = g.forward(Y, train_all, b, prm)["yhat"][test][..., b:-1].numpy().transpose(0, 3, 1, 2)
                return float(((yhat - clean_next) ** 2).mean() / exact - 1)

            g.params = params(nax, nax)
            pg.select_ridge(g, Y[train_all], fit, val, b)
            row = {"layout": k, "q": q, "ridge": g.lam, "angles": p["angles"], "turn_P": [], "turn_E": []}
            arng = np.random.default_rng([seed, k, i, 301])
            for deg in p["angles"]:
                sign = arng.choice([-1.0, 1.0], size=spec.m)
                a = np.deg2rad(deg) * sign
                row["turn_P"].append(score(params(rotate(nax, a), nax)))
                row["turn_E"].append(score(params(nax, rotate(nax, a))))
            row["source_only"] = score(params(nax, nax, pb=0.0))
            # what an edge passes on: its predicted next state (G1), or its current state, along the true axes
            with torch.no_grad():
                p0 = params(nax, nax)
                M = pg.messages(spec, p0, pg.edge_states(spec, p0, Y))
                fv = pg.features(pg.filt(pg.onoff(torch.cat([Y, M], 2), 2), g.Gv))
                R = pg.ridge(fv[train_all][..., b:-1], Y[train_all][..., b + 1:], g.lam, shared=True)
                yh = torch.einsum("vfd,bvft->bvdt", R, fv)[test][..., b:-1].numpy().transpose(0, 3, 1, 2)
            row["current_state"] = float(((yh - clean_next) ** 2).mean() / exact - 1)
            row["reach"], row["readout_numbers"] = {}, {}
            with torch.no_grad():
                for form, hops, late in GRID:
                    key = f"{form}/{hops}" + ("late" if late else "")
                    yo, size = oracle_reach(P, edges, Y, b, tuple(mus) + (0j,), ntr, hops, late, form)
                    pred = yo[test][..., b:-1].numpy().transpose(0, 3, 1, 2)
                    row["reach"][key] = float(((pred - clean_next) ** 2).mean() / exact - 1)
                    row["readout_numbers"][key] = int(size)
            rows.append(row)
            print(f"layout {k} q {q:g}: " + ", ".join(f"{d}° {100 * v:.1f}%" for d, v in zip(p["angles"], row["turn_P"]))
                  + f" | source only {100 * row['source_only']:.0f}% | passing the current state "
                  + f"{100 * row['current_state']:.1f}% | perfect edges by readout/reach: "
                  + ", ".join(f"{m} {100 * v:.1f}%" for m, v in row["reach"].items()), flush=True)
    return {"rows": rows, "sigma": sigma}, {}


if __name__ == "__main__":
    main("g1s", run)
