"""N1: ReLU and leaky ReLU readouts. Does a nonlinear world need a nonlinear readout, and does one hurt in a linear world?

Worlds, six bodies on oriented springs, only the tilts measured, sense noise 1% of the swing:
  linear       R1's world: small swings, exact linear dynamics with rate jolts. Here the exact Kalman filter is the best
               any predictor can do, of any kind (the conditional mean of a linear Gaussian world is linear): the control.
               Its first layouts and runs are R1's (same named random streams).
  swing_A      large swings simulated exactly (RATTLE, stage 1.5's A4 world) with tilts drawn at scale A rod lengths
               (0.5 is about 30 degrees), no jolts. The bigger the swing, the more nonlinear the world: the period
               lengthens, the bodies precess, the springs' axes turn.
Every body gets R1w's default tank (octave decays plus three ringing modes in the training data's band), in its own
spring frame. A readout sees a body's tank and its neighbours' through the lens at two hops, both directions together,
and predicts the body's two tilts h steps ahead. Every readout is shared by every body:
  lin_shared     R1w's readout: scalar weights, the same for both directions
  lin_full       one linear map from all those inputs to both directions
  relu_fixed     lin_full's inputs plus fixed random ReLU units; output weights by least squares (the learning stays linear)
  leaky_fixed    the same with leaky ReLU
  relu_trained   lin_full plus a trained network of ReLU units (Adam, early stopping) on what lin_full misses
  leaky_trained  the same with leaky ReLU
Scored on the clean tilts h steps ahead (mean square over sense noise squared), with the units that never switch on
counted. In the linear world the exact Kalman filter's h-step prediction is the yardstick.
"""

import numpy as np
from common import main

import r1_tanks as R
from nsp import config, neural, sphere
from nsp import reservoir as rs

MODELS = ("lin_shared", "lin_full", "relu_fixed", "leaky_fixed", "relu_trained", "leaky_trained")


def swing_data(w, P, edges, p, amp, runs, rng):
    """Large swings, simulated exactly: clean states (runs, T, 4n) and measured tilts (runs, T, n, 2)."""
    n = len(P)
    x0 = sphere.initial_states(n, runs, amp, rng, w.omega0)
    X = sphere.simulate(w, P, edges, [(p["steps"] - 1, None)], x0, substeps=p["substeps"])
    Y = X[..., rs.position_index(n)].reshape(runs, p["steps"], n, 2)
    return X, Y + rng.normal(0.0, p["noise"] * amp, Y.shape)


def rows_of(A):
    """(runs, T, n, 2, f) -> one row per (run, t, body), both directions together."""
    return A.reshape(A.shape[0] * A.shape[1] * A.shape[2], -1)


def world_run(p, w, seed, k, world, P_lay, Xtr, Ytr, Xte, Yte, lay, sigma, q=None):
    b, H, reach = p["burn"], list(p["horizons"]), p["reach"]
    stop = p["steps"] - max(H)
    n = lay.n
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ytr, axis=1), p["ring_decay"])
    Ftr = tank.run(rs.to_frames(Ytr, lay.R), axis=1)[:, b:stop]
    Fte = tank.run(rs.to_frames(Yte, lay.R), axis=1)[:, b:stop]
    Ztr, Zte = rows_of(rs.lens_stack(Ftr, lay.Lhat, reach)), rows_of(rs.lens_stack(Fte, lay.Lhat, reach))
    Yf_tr = rs.to_frames(Ytr, lay.R)
    clean_te = rs.to_frames(Xte[..., rs.position_index(n)].reshape(Yte.shape), lay.R)
    runs_tr, val = Ytr.shape[0], p["val_runs"]
    per_run = (stop - b) * n                                  # rows per run
    fit_rows, val_rows = slice(0, (runs_tr - val) * per_run), slice((runs_tr - val) * per_run, None)
    one = lambda Z: np.hstack([Z, np.ones((len(Z), 1))])
    out = []
    if q is not None:                                         # the linear world's yardstick
        P0 = rs.initial_covariance(n, p["linear_amplitude"], w.omega0)
        Xf = rs.kalman_exact(lay.Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))[0]
        C = np.zeros((2 * n, 4 * n))
        C[np.arange(2 * n), rs.position_index(n)] = 1.0
    for h in H:
        Ttr = rows_of(Yf_tr[:, b + h:stop + h][..., None])
        target = clean_te[:, b + h:stop + h]
        Tte = rows_of(target[..., None])
        mse = lambda pred: float(((pred - Tte) ** 2).mean() / sigma**2)
        res = {"seed": seed, "world": world, "layout": k, "h": h, "clean": {}, "never_active": {}, "epochs": {},
               "learned": {}, "signal": float(target.var() / sigma**2)}
        # linear readouts
        ws = rs.fit_shared(Ftr, Yf_tr[:, b + h:stop + h], lay.Lhat, reach)
        res["clean"]["lin_shared"] = mse(rows_of(rs.predict_shared(Fte, lay.Lhat, ws, reach)[..., None]))
        res["learned"]["lin_shared"] = int(ws.size)
        Wl = np.linalg.lstsq(one(Ztr), Ttr, rcond=None)[0]
        base_tr, base_te = one(Ztr) @ Wl, one(Zte) @ Wl
        res["clean"]["lin_full"] = mse(base_te)
        res["learned"]["lin_full"] = int(Wl.size)
        preds = {"lin_full": base_te}
        # fixed random hinges, least squares on top
        for kind in ("relu", "leaky"):
            rf = neural.RandomFeatures(units=p["random_units"], kind=kind, slope=p["leaky_slope"],
                                       seed=int(1000 * seed + 10 * k + h)).fit(Ztr, Ttr)
            preds[f"{kind}_fixed"] = rf.predict(Zte)
            res["clean"][f"{kind}_fixed"] = mse(preds[f"{kind}_fixed"])
            res["never_active"][f"{kind}_fixed"] = rf.never_active(Zte)
            res["learned"][f"{kind}_fixed"] = rf.learned
        # trained hinges on what the linear map misses
        resid = Ttr - base_tr
        for kind in ("relu", "leaky"):
            net = neural.MLP(units=p["hidden_units"], kind=kind, slope=p["leaky_slope"], lr=p["learning_rate"],
                             batch=p["batch"], epochs=p["epochs"], patience=p["patience"],
                             seed=int(1000 * seed + 10 * k + h)).fit(Ztr[fit_rows], resid[fit_rows],
                                                                     Ztr[val_rows], resid[val_rows])
            preds[f"{kind}_trained"] = base_te + net.predict(Zte)
            res["clean"][f"{kind}_trained"] = mse(preds[f"{kind}_trained"])
            res["never_active"][f"{kind}_trained"] = net.never_active(Zte)
            res["epochs"][f"{kind}_trained"] = len(net.history)
            res["learned"][f"{kind}_trained"] = net.learned + int(Wl.size)
        if q is not None:
            pr = (Xf[:, b:stop] @ (C @ np.linalg.matrix_power(lay.Phi, h)).T).reshape(target.shape)
            res["oracle"] = float(((rs.to_frames(pr, lay.R) - target) ** 2).mean() / sigma**2)
        out.append(res)
        if k == 0 and h == max(H):
            ex = {m: preds[m].reshape(target.shape)[0, :200, 0, 0] for m in ("lin_full", "relu_fixed", "relu_trained")}
            ex["true"] = target[0, :200, 0, 0]
            out[-1]["_example"] = ex
    return out


def run(cfg: dict, seed: int):
    p = cfg["n1"]
    w = config.world_from(cfg)
    rows, examples = [], {}
    worlds = [("linear", None)] + [(f"swing_{a:g}", a) for a in p["swing_amplitudes"]]
    for wi, (world, amp) in enumerate(worlds):
        for k in range(p["layouts"]):
            if amp is None:      # R1's world: the same layouts and runs as R1's main level
                pl = {**p, "box": p["linear_box"], "min_sep": p["linear_min_sep"], "amplitude": p["linear_amplitude"],
                      "tank": "diffusive", "light": True}
                lay = R.Layout(w, pl, np.random.default_rng([seed, k]))
                q = p["linear_q"]
                Xtr, Ytr = R.data(w, lay.P, lay.edges, pl, q, p["train_runs"], np.random.default_rng([seed, k, 1, 0]))
                Xte, Yte = R.data(w, lay.P, lay.edges, pl, q, p["test_runs"], np.random.default_rng([seed, k, 1, 1]))
                sigma = p["noise"] * p["linear_amplitude"]
            else:
                pl = {**p, "box": p["swing_box"], "min_sep": p["swing_min_sep"], "tank": "diffusive", "light": True}
                lay = R.Layout(w, pl, np.random.default_rng([seed, 100 + k]))
                q = None
                Xtr, Ytr = swing_data(w, lay.P, lay.edges, p, amp, p["train_runs"],
                                      np.random.default_rng([seed, 100 + k, wi, 0]))
                Xte, Yte = swing_data(w, lay.P, lay.edges, p, amp, p["test_runs"],
                                      np.random.default_rng([seed, 100 + k, wi, 1]))
                sigma = p["noise"] * amp
            lay.Lhat = lay.Lf / p["lens_scale"]
            for res in world_run(p, w, seed, k, world, lay.P, Xtr, Ytr, Xte, Yte, lay, sigma, q):
                ex = res.pop("_example", None)
                if ex is not None:
                    examples.update({f"example_{world}_{m}": v for m, v in ex.items()})
                rows.append(res)
    return {"rows": rows, "models": list(MODELS), "worlds": [wd for wd, _ in worlds],
            "horizons": list(p["horizons"])}, examples


if __name__ == "__main__":
    main("n1", run)
