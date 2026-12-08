"""S4b, an inspection after the run: where does the stored kinds' floor come from?

In S4b's mixed world the stored readouts, told every body's kind and every spring's stiffness, stay 5% to 12% over
the exact filter however many of the new layout's runs teach the angles. In S4a's one-kind world a carried readout
ends near 1%. Either the stored readouts lose in the carrying (they were learned on another layout, the home), or
this graph does no better in a mixed world even learning there. This check rebuilds S4b's settings (the same named
random streams) and learns the families' readouts on the new layout itself, from all twenty of its runs, every kind
known, exactly as S4b learns them on the home:

  own runs, home's tank    the tank S4b uses (tuned to the home's runs), the families learned on the new layout
  own runs, own tank       the tank tuned to the new layout's own runs, the families learned there

If these sit near S4b's told-the-kinds arm, the floor is this graph's in a mixed world, not the carrying's.

    python experiments/s4b_floor_check.py                      # every setting of configs/s4b.toml's seeds
    python experiments/s4b_floor_check.py 0 1 1e-7             # seed, layout, level (repeatable)
"""

import json
import math
import sys
import time

import numpy as np
import torch
from common import CONFIGS
from s4_transfer import graph, layout
from s4b_kinds import (
    choose_family_ridge,
    draw_kinds,
    family_readouts,
    learn_families,
    predict_families,
    world_runs,
)

from nsp import config
from nsp import pgraph as pg
from nsp import reservoir as rs


def check(cfg, seed, k, q, saved):
    p = cfg["s4b"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all = slice(0, ntr)
    i = p["r1_levels"].index(q)
    kinds = p["omegas"]
    K = len(kinds)
    kh = (k + 1) % p["layouts"]                                      # the home's runs give S4b's tank
    Ph, edges_h, _ = layout(p, seed, kh)
    kind_h, scale_h = draw_kinds(np.random.default_rng([seed, kh, 500]), n, len(edges_h), K, p["stiff"])
    _, Yh, _ = world_runs(w, Ph, edges_h, p, q, ntr, np.random.default_rng([seed, kh, i, 0, 600]), scale_h,
                          [kinds[v] for v in kind_h])
    home_tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Yh, axis=1) * p["ring_scale"], p["ring_decay"])

    P, edges, springs = layout(p, seed, k)                           # the mixed layout, as S4b draws it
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
    Yall = torch.cat([Ytr_t, torch.from_numpy(Yte.transpose(0, 2, 3, 1).copy())])
    spec_order = [tuple(sorted(e)) for e in edges]
    mask = torch.as_tensor([scales[spec_order.index(s)] for s in springs])
    fams = [torch.as_tensor(np.flatnonzero(np.repeat(body_kind == c, 2))) for c in range(K)]
    own_tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ytr, axis=1) * p["ring_scale"], p["ring_decay"])
    out = {}
    for name, tank in (("home_tank", home_tank), ("own_tank", own_tank)):
        t0 = time.time()
        g = graph(p, springs, T, tuple(tank.mus) + (0j,), math.inf)
        g.lam = 1e-8
        g.params = pg.granger_init(g, Ytr_t, fit, b, np.random.default_rng(0))
        theta = learn_families(g, Ytr_t, fit, val, b, fams, mask, p["iterations"])
        g.lam = choose_family_ridge(g, Ytr_t, fit, val, b, fams, theta, mask)
        Rs = family_readouts(g, Ytr_t, train_all, b, fams, theta, mask)
        with torch.no_grad():
            ex = over(predict_families(g, Yall, b, Rs, fams, theta, mask)[ntr:])
        out[name] = {"over_exact": ex, "seconds": time.time() - t0}
    told = {c["runs"]: c["oracle"]["over_exact"] for c in saved["curve"]} if saved else {}
    print(f"  seed {seed} layout {k} q {q:g}: own runs, home's tank {100 * (out['home_tank']['over_exact'] - 1):.2f}%; "
          f"own runs, own tank {100 * (out['own_tank']['over_exact'] - 1):.2f}%; S4b told the kinds with 16 runs "
          f"{100 * (told.get(16, float('nan')) - 1):.2f}%", flush=True)
    return {**out, "told_16": told.get(16)}


def main():
    cfg = config.load(str(CONFIGS / "s4b.toml"))
    torch.set_num_threads(1)
    args = sys.argv[1:]
    todo = ([(int(args[i]), int(args[i + 1]), float(args[i + 2])) for i in range(0, len(args), 3)] if args else
            [(s, k, cfg["s4b"]["main_q"]) for s in cfg["run"]["seeds"] for k in range(cfg["s4b"]["layouts"])])
    results = {}
    for seed, k, q in todo:
        f = CONFIGS.parent / "results" / "s4b" / f"seed-{seed}" / "metrics.json"
        saved = None
        if f.exists():
            with open(f) as fh:
                saved = next((r for r in json.load(fh)["rows"] if r["layout"] == k and float(r["q"]) == q), None)
        results[f"{seed} {k} {q:g}"] = check(cfg, seed, k, q, saved)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
