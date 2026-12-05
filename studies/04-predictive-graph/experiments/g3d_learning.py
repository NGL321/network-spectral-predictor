"""G3d: what learning costs, with every predictor on the same footing. A diagnosis of G3's best graph, on G3's
layouts and runs.

G3's best learned graph (tied edges, the state alone, two hops) leaves 2.3% (main) and 6.5% (quietest) more error
variance than the exact Kalman filter; along the true axes (G3s) the same graph leaves 1.5% and 5.0%. Two questions.

1. The references. G1s's and G3's perfect edges solved their readout with a fixed ridge (1e-8 of the features' mean
   power), while every learned graph chose its ridge on the held-out training runs. A quick check on G3's data showed
   the fixed ridge handicapping the perfect edges in the quiet world. Here every reference chooses its ridge the way
   the graphs do, from a finer grid, and is also solved with the fixed ridge, to reproduce the published numbers.

2. Learning. Once its overall size is divided out (`nsp.pgraph.projections`), a tied edge has three numbers: where
   its two arms point, as their common angle off the spring's axis and the angle between them, and the ratio of the
   arms' lengths. Along the true axes the arms point along the axis and are equally long, so the edge reads the pure
   difference across its spring. G3 did not keep its learned edges; G3d trains the best graph again on G3's streams
   (G3's run, reproduced), keeps them, and puts the true value back one part at a time, in all 8 combinations, each
   with its ridge chosen afresh. All three back is the true-axis graph.
"""

import itertools
import os
import time

import numpy as np
import torch
from common import main
from g1_memory import data, tank_reference
from g1s_sensitivity import oracle_features
from g3_closed import parse

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs

PARTS = ("common", "relative", "ratio")    # put back: the arms' common angle, the angle between them, their lengths


def reference(name):
    """'split/2late' -> ('split', 2, 1): form, hops, how late the second hop arrives."""
    form, reach = name.split("/")
    return form, int(reach[0]), int(reach.endswith("late"))


def pick(fv, target, b, fit, val, train, grid):
    """A shared readout with its ridge chosen as the graphs' is: solved on the runs `fit` for every ridge on the grid,
    scored on the held-out runs `val` (mean squared error against the next reading, the graphs' energy), then solved
    again on all the training runs `train`. fv (runs, copies, f, T). Returns the predictions (runs, copies, k, T)
    and the ridge."""
    scores = []
    for lam in grid:
        R = pg.ridge(fv[fit][..., b:-1], target[fit][..., b + 1:], lam, shared=True)
        yv = torch.einsum("vfd,bvft->bvdt", R, fv[val][..., b:-1])
        scores.append(float(((yv - target[val][..., b + 1:]) ** 2).mean()))
    lam = grid[int(np.argmin(scores))]
    R = pg.ridge(fv[train][..., b:-1], target[train][..., b + 1:], lam, shared=True)
    return torch.einsum("vfd,bvft->bvdt", R, fv), lam


def arms(spec, p, P):
    """Each tied edge's arms against its spring's axis: the signed angles of arm a and of arm b reversed off the axis
    (radians), their lengths, and the axis, signed to agree with arm a (an edge and its negative send the same
    messages)."""
    nax = sheaf.axes(P, [tuple(e) for e in spec.ends])                       # (m, 2), from end a to end b
    Pa, Pb = p.Pa[:, 0].numpy(), p.Pb[:, 0].numpy()
    n = nax * np.sign(np.einsum("md,md->m", Pa, nax))[:, None]
    angle = lambda v: np.arctan2(n[:, 0] * v[:, 1] - n[:, 1] * v[:, 0], np.einsum("md,md->m", n, v))
    return angle(Pa), angle(-Pb), np.linalg.norm(Pa, axis=1), np.linalg.norm(Pb, axis=1), n


def rebuild(n, da, db, la, lb):
    """Arms from their angles off the axis n and their lengths (the inverse of `arms`)."""
    turn = lambda a: np.stack([n[:, 0] * np.cos(a) - n[:, 1] * np.sin(a), n[:, 0] * np.sin(a) + n[:, 1] * np.cos(a)], 1)
    return la[:, None] * turn(da), -lb[:, None] * turn(db)


def put_back(p, geom, back):
    """The learned edges with the parts named in `back` set to their true values: the common angle to zero, the
    relative angle to zero, the arms' lengths to their geometric mean (the overall size is divided out anyway)."""
    da, db, la, lb, n = geom
    common, relative = (da + db) / 2, da - db
    common = 0 * common if "common" in back else common
    relative = 0 * relative if "relative" in back else relative
    if "ratio" in back:
        la = lb = np.sqrt(la * lb)
    Pa, Pb = rebuild(n, common + relative / 2, common - relative / 2, la, lb)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x[:, None, :]))
    return pg.Params(t(Pa), t(Pb), p.Qa, p.Qb, p.Ea, p.Eb)


def describe(geom):
    """The arms in readable units: angles in degrees, the length mismatch |la / lb - 1| in percent."""
    da, db, la, lb, _ = geom
    deg = np.degrees
    parts = {"arm_a_deg": np.abs(deg(da)), "arm_b_deg": np.abs(deg(db)), "common_deg": np.abs(deg((da + db) / 2)),
             "relative_deg": np.abs(deg(da - db)), "ratio_pct": 100 * np.abs(la / lb - 1)}
    return {k: {"median": float(np.median(v)), "max": float(np.max(v))} for k, v in parts.items()}


def setting(cfg, seed, k, q):
    """One layout at one noise level: the references (fixed and chosen ridge), the learned graph and its 8 variants."""
    p = cfg["g3d"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr, grid = p["train_runs"], tuple(p["fine_ridges"])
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
    preds["part1"] = ref["tank_shared2"]                                    # Part 1 as it was: least squares, no ridge
    tank_mus = tuple(mus) + (0j,)
    Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())     # (runs, n, 2, T)
    on_test = lambda yhat: yhat.reshape(Y.shape)[test][..., b:-1].numpy().transpose(0, 3, 1, 2)
    ridges = {}

    t0 = time.time()
    with torch.no_grad():
        for name in p["references"]:
            form, hops, late = reference(name)
            fv, target = oracle_features(P, edges, Y, tank_mus, hops, late, form)
            R = pg.ridge(fv[train_all][..., b:-1], target[train_all][..., b + 1:], p["fixed_ridge"], shared=True)
            preds[f"perfect[{name}]_fixed"] = on_test(torch.einsum("vfd,bvft->bvdt", R, fv))
            yo, ridges[f"perfect[{name}]"] = pick(fv, target, b, fit, val, train_all, grid)
            preds[f"perfect[{name}]"] = on_test(yo)
            del fv, target, R, yo
    seconds = {"references": time.time() - t0}

    # G3's best graph, trained as G3 trained it (its streams, its ridge grid): G3's run again
    kind, sent, hops = parse(p["variant"])
    spec = pg.Spec.build(n, springs, kind, 2, p["r"], 0)
    grng = np.random.default_rng([seed, k, i, 100 + p["g1_variants"].index(kind)])     # G1's stream for the edges
    g = pg.Graph.make(spec, n, 2, T, grng, p["reservoir"], tank_mus, share=p["share"], split=p["split"],
                      hops=hops, send=sent)
    t0 = time.time()
    g.lam = 1e-8
    g.params = pg.granger_init(g, Y[train_all], fit, b, grng)
    start = arms(spec, g.params, P)
    out = pg.train(g, Y[train_all], fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"])
    with torch.no_grad():
        preds["g3"] = on_test(g.forward(Y, train_all, b)["yhat"])
    ridges["g3"] = g.lam
    seconds["training"] = time.time() - t0
    learned = g.params
    geom = arms(spec, learned, P)
    Pa, Pb = rebuild(geom[4], *geom[:4])                                    # `arms` read the edges exactly
    assert np.allclose(Pa, learned.Pa[:, 0].numpy()) and np.allclose(Pb, learned.Pb[:, 0].numpy())

    t0 = time.time()
    for size in range(len(PARTS) + 1):
        for back in itertools.combinations(PARTS, size):
            name = "+".join(("learned",) + back)
            g.params = put_back(learned, geom, back)
            ridges[name] = pg.select_ridge(g, Y[train_all], fit, val, b, grid)
            with torch.no_grad():
                preds[name] = on_test(g.forward(Y, train_all, b)["yhat"])
    seconds["put_back"] = time.time() - t0

    row = {"layout": k, "q": q, "springs": springs, "ridges": ridges, "seconds": seconds,
           "arms_start": describe(start), "arms_learned": describe(geom), "best_energy": out["best"]}
    row["clean"] = {m: float(((v - clean_next) ** 2).mean() / sigma**2) for m, v in preds.items()}
    row["over_exact"] = {m: row["clean"][m] / row["clean"]["exact"] for m in preds}
    arrays = {f"params/{k}/{q}/Pa": learned.Pa.numpy(), f"params/{k}/{q}/Pb": learned.Pb.numpy(),
              f"curve/{k}/{q}": np.array(out["curve"])}
    show = ["part1", "perfect[split_linear/2]", "perfect[split/2late]", "g3", "learned", "learned+ratio",
            "learned+common+relative", "learned+common+relative+ratio"]
    print(f"layout {k} q {q:g}: " + ", ".join(f"{m} {100 * (row['over_exact'][m] - 1):.2f}%" for m in show)
          + f"  (arms: ratio {row['arms_learned']['ratio_pct']['median']:.2f}%, common "
          f"{row['arms_learned']['common_deg']['median']:.3f} deg, relative {row['arms_learned']['relative_deg']['median']:.3f} deg)",
          flush=True)
    return row, arrays


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["g3d"]
    rows, arrays = [], {}
    for k in range(p["layouts"]):                       # one setting at a time: G3's training needs ~3.4 GB
        for q in p["levels"]:
            row, arr = setting(cfg, seed, k, q)
            rows.append(row)
            arrays.update(arr)
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {m: float(np.median([r["over_exact"][m] for r in sel])) for m in sel[0]["over_exact"]}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, arrays


if __name__ == "__main__":
    main("g3d", run)
