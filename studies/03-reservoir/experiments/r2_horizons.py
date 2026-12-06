"""R2: several horizons from the same tanks, the reach the readout needs, and transfer to layouts never seen.

R1's world and data: the same named random streams, so a seed's layouts and runs are R1's at the same rate-jolt level.
Two tanks: R1's octave decays (8 numbers per direction) and R1w's default, the octave decays plus three ringing modes in
the band of the training runs' spectrum (14). For each horizon h, one shared readout predicts every body's tilts h steps
ahead from the tanks at time t, through the lens at reach 1 .. R (powers of the sheaf Laplacian in body frames,
divided by one fixed scale for every layout: it leaves the fit unchanged and helps its conditioning). It is fitted two ways:
  home       on the layout's own training runs
  transfer   on the seed's other layouts, pooled, and applied unchanged to this one (its own lens and frames); the
             ringing tank's band is then read off the other layouts' runs too, so nothing is tuned on the layout tested
  transfer_equal   the same with as many training runs in all as the home fit (split over the other layouts), so
             the comparison with home is not helped by more data
Scored on the clean tilts h steps ahead, against the exact Kalman filter's h-step prediction, C Phi^h x(t|t), over a
window shared by every horizon. Fitting uses the normal equations, pooled over layouts.
"""

import numpy as np
from common import main

import r1_tanks as R
from nsp import config
from nsp import reservoir as rs

TANKS = ("octave", "ringing")


def make_tank(p, name, Ytr_list):
    if name == "octave":
        return rs.Tank.diffusive(p["traces"])
    band = rs.spectral_periods(np.concatenate(Ytr_list, axis=0), axis=1)   # pooled training runs
    return rs.Tank.with_ringing(p["traces"], band, p["ring_decay"])


def design(tank, lay, Y, b, stop, reach):
    """Rows (run, t, body, direction) for t = b .. stop - 1: own tank and lens powers 1 .. reach, in body frames."""
    F = tank.run(rs.to_frames(Y, lay.R), axis=1)[:, b:stop]
    X = rs.lens_stack(F, lay.Lhat, reach)
    return X.reshape(-1, X.shape[-1])


def solve(G, B):
    """Least squares from the normal equations, columns scaled to unit diagonal first."""
    d = np.sqrt(np.clip(np.diag(G), 1e-300, None))
    w = np.linalg.lstsq(G / np.outer(d, d), B / d[:, None], rcond=1e-13)[0]
    return w / d[:, None]


def run(cfg: dict, seed: int):
    p = cfg["r2"]
    w = config.world_from(cfg)
    b, sigma = p["burn"], p["noise"] * p["amplitude"]
    H, reaches = list(p["horizons"]), list(p["reaches"])
    hmax, rmax = max(H), max(reaches)
    stop = p["steps"] - hmax                          # rows t = b .. stop - 1, so t + h stays inside every run
    rows = []
    for i, q in enumerate(p["q_levels"]):             # i: R1's stream index for this level (R1 lists 1e-8, 1e-7 first)
        lays, D = [], []
        for k in range(p["layouts"]):
            lay = R.Layout(w, {**p, "tank": "diffusive", "light": True}, np.random.default_rng([seed, k]))
            lay.Lhat = lay.Lf / p["lens_scale"]        # one scale for every layout, so weights mean the same
            Xtr, Ytr = R.data(w, lay.P, lay.edges, p, q, p["train_runs"], np.random.default_rng([seed, k, i, 0]))
            Xte, Yte = R.data(w, lay.P, lay.edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
            n = lay.n
            # targets: measured tilts h ahead for training, clean tilts h ahead for scoring, both in body frames
            Yf_tr = rs.to_frames(Ytr, lay.R)
            clean_te = rs.to_frames(Xte[..., rs.position_index(n)].reshape(Yte.shape), lay.R)
            # the oracle: the exact Kalman filter's state at t, carried h steps by the true map
            P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
            Xf, _, _ = rs.kalman_exact(lay.Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
            C = np.zeros((2 * n, 4 * n))
            C[np.arange(2 * n), rs.position_index(n)] = 1.0
            oracle = {}
            for h in H:
                pr = (Xf[:, b:stop] @ (C @ np.linalg.matrix_power(lay.Phi, h)).T).reshape(Yte.shape[0], -1, n, 2)
                oracle[h] = float(((rs.to_frames(pr, lay.R) - clean_te[:, b + h:stop + h]) ** 2).mean() / sigma**2)
            signal = float(clean_te[:, b:stop].var() / sigma**2)
            lays.append(lay)
            D.append({"Ytr": Ytr, "Yte": Yte, "Yf_tr": Yf_tr, "clean_te": clean_te, "oracle": oracle,
                      "signal": signal})

        def grams(tank, k, runs=None):
            X = design(tank, lays[k], D[k]["Ytr"][:runs], b, stop, rmax)
            G = X.T @ X
            Bh = np.stack([X.T @ D[k]["Yf_tr"][:runs, b + h:stop + h].reshape(-1) for h in H], 1)
            return G, Bh

        def score(tank, k, G, Bh):
            X = design(tank, lays[k], D[k]["Yte"], b, stop, rmax)
            f = tank.features
            out = {}
            for r in reaches:
                m = f * (r + 1)
                W = solve(G[:m, :m], Bh[:m])
                for j, h in enumerate(H):
                    pred = (X[:, :m] @ W[:, j]).reshape(D[k]["clean_te"][:, b:stop].shape)
                    err = float(((pred - D[k]["clean_te"][:, b + h:stop + h]) ** 2).mean() / sigma**2)
                    out[f"{h}/{r}"] = err
            return out

        for name in TANKS:
            home_tanks = [make_tank(p, name, [D[k]["Ytr"]]) for k in range(len(lays))]
            home = [grams(home_tanks[k], k) for k in range(len(lays))]
            for k in range(len(lays)):
                others = [j for j in range(len(lays)) if j != k]
                if name == "octave":
                    t_tank, pool = home_tanks[k], [home[j] for j in others]
                else:                                  # the band from the other layouts' runs only
                    t_tank = make_tank(p, name, [D[j]["Ytr"] for j in others])
                    pool = [grams(t_tank, j) for j in others]
                Gt, Bt = sum(g for g, _ in pool), sum(bb for _, bb in pool)
                # as much data as home: the training runs split over the other layouts (20 -> 7, 7, 6)
                share = [p["train_runs"] // len(others) + (j < p["train_runs"] % len(others)) for j in range(len(others))]
                e_tank = t_tank if name == "octave" else make_tank(
                    p, name, [D[j]["Ytr"][:c] for j, c in zip(others, share)])
                pool_e = [grams(e_tank, j, c) for j, c in zip(others, share)]
                Ge, Be = sum(g for g, _ in pool_e), sum(bb for _, bb in pool_e)
                row = {"seed": seed, "q": str(q), "layout": k, "tank": name, "features": home_tanks[k].features,
                       "oracle": {str(h): D[k]["oracle"][h] for h in H}, "signal": D[k]["signal"],
                       "home": score(home_tanks[k], k, *home[k]), "transfer": score(t_tank, k, Gt, Bt),
                       "transfer_equal": score(e_tank, k, Ge, Be)}
                if name == "ringing":
                    row["band_home"] = [float(2 * np.pi / np.angle(m)) for m in home_tanks[k].mus if m.imag > 0]
                    row["band_transfer"] = [float(2 * np.pi / np.angle(m)) for m in t_tank.mus if m.imag > 0]
                rows.append(row)
    return {"rows": rows, "horizons": H, "reaches": reaches, "tanks": list(TANKS),
            "q_levels": [str(q) for q in p["q_levels"]], "window": [b, stop]}, {}


if __name__ == "__main__":
    main("r2", run)
