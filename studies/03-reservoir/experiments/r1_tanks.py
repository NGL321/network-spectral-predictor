"""R1: identical tanks per body, the graph only in the readout. How close to the best possible predictor do they get?

Stage 1.5's spherical pendulums on oriented springs, small swings. Only the tilts are measured (sense noise), and
unmodelled forces jolt the rates (rate noise q per step), so the hidden rates must be inferred from memory and the
best possible predictor is the oracle Kalman filter (true model, true noise). Each body's tilts are rotated into its
spring-layout frame and fed to its own tank, a bank of decays at 1, 2, 4, ... ticks. Readouts, all least squares:
  shared1   one set of scalar weights for every body: own tank plus the sheaf Laplacian of the tanks (one hop)
  shared2   the same with two hops
  local     each body its own full weights on its own and its neighbours' tanks
  all       each body its own full weights on every tank (the tanks read as one pool)
References:
  dense     one random linear reservoir of the same total size, driven by every body (the unconstrained pool)
  physics   q(t+1) = a q(t) + b q(t-1) + c (L_F q)(t): one step of memory, no filtering
  exact     the oracle: the exact Kalman filter, started from the true prior on the initial state, optimal at every step
  kalman    the steady-state Kalman filter started from zero: the yardstick as first registered. It is optimal only once
            settled, and in the quietest world it has not settled when scoring starts.
Scoring: one-step error against the measured next tilt (RMS / sense noise, as registered) and against the clean next
tilt (mean square / sense noise^2): the measured tilt is the clean one plus sense noise that nothing in the past can
predict, so the clean part is the part a predictor controls. Also: how much of the true hidden state each recovers,
learning curves, transfer entropy between tanks as a diagnostic of the springs, and a check that the frames change
nothing for the shared readout (they shouldn't).

Random streams are named per layout and per (layout, noise level, split), so tanks of any size see the same layouts and
runs. `light = true` (R1w) scores the readouts and the state only: no dense reservoir, learning curves or transfer
entropy.
"""

import numpy as np
from common import main

from nsp import config, metrics, sheaf, sphere
from nsp import reservoir as rs

LEARNED = ("shared1", "shared2", "local", "all", "dense", "physics")
MODELS = ("kalman", "exact") + LEARNED
CURVE_MODELS = ("physics", "shared1", "local", "all", "dense")


def tank_of(p, Ytr=None):
    """The tank a config asks for. A ringing tank is tuned to the band of the training data's spectrum (times
    `ring_scale`); without data, for sizing only, it gets placeholder periods."""
    if p["tank"] == "diffusive":
        return rs.Tank.diffusive(p["traces"], ratio=p.get("ratio", 2.0))
    if p["tank"] == "wave":
        return rs.Tank.wave(p["wave_timescales"], p["wave_freqs"])
    if p["tank"] == "ringing":
        band = rs.spectral_periods(Ytr, axis=1) if Ytr is not None else np.full(3, 60.0)
        return rs.Tank.with_ringing(p["traces"], band * p["ring_scale"], p["ring_decay"])
    raise ValueError(f"unknown tank {p['tank']!r}")


def data(w, P, edges, p, q, runs, rng):
    """Clean states (runs, T, 4n) and measured tilts (runs, T, n, 2)."""
    n = len(P)
    Phi = sheaf.exact_step(w, P, edges)
    X = rs.simulate_noisy(Phi, sphere.initial_states(n, runs, p["amplitude"], rng, w.omega0), p["steps"] - 1, q, rng)
    Y = X[..., rs.position_index(n)].reshape(runs, p["steps"], n, 2)
    return X, Y + rng.normal(0.0, p["noise"] * p["amplitude"], Y.shape)


class Layout:
    """Everything fixed for one layout: geometry, frames, lenses, the tank and the dense reservoir."""

    def __init__(self, w, p, rng):
        self.P = sheaf.layout(p["n"], rng, p["box"], p["min_sep"])
        self.edges = sheaf.add_chords(self.P, sheaf.angular_ring(self.P), p["chords"], rng)
        self.n = p["n"]
        self.Phi = sheaf.exact_step(w, self.P, self.edges)
        self.L = sheaf.sheaf_laplacian(self.P, self.edges)
        self.R = rs.spring_frames(self.P, self.edges)
        self.Lf = rs.laplacian_in_frames(self.L, self.R)
        self.nb = rs.neighbourhoods(self.n, self.edges)
        self.tank = tank_of(p)
        size = self.n * 2 * (self.tank.features - 1)  # the tanks' memory, all bodies
        light = p.get("light", False)
        self.dense = [] if light else [rs.dense_reservoir(size, 2 * self.n, rng, radius) for radius in p["dense_radii"]]
        self.radii = p.get("dense_radii", [])
        lam = np.linalg.eigvals(self.Phi)
        self.mode_periods = sorted(float(2 * np.pi / a) for a in np.angle(lam) if a > 1e-9)  # ticks

    def features(self, Y):
        """Tank features in body frames (runs, T, n, 2, f), and dense features (runs, T, 2n + N), one per radius."""
        Yf = rs.to_frames(Y, self.R)
        flat = Y.reshape(Y.shape[:2] + (-1,))
        return self.tank.run(Yf, axis=1), [rs.run_dense(W, Win, flat) for W, Win in self.dense]


def window(A, b):
    """Rows used for fitting and scoring: t = burn .. T-2 (predicting t + 1)."""
    return A[:, b:-1]


def fit_all(lay, Ftr, Dtr, Ytr, b, only=None):
    """Fit every learned model on training features. Returns a dict of predictors f(F, D, Y) -> predictions of y(t+1)
    in world coordinates for rows t = b .. T-2."""
    Yf_next = rs.to_frames(Ytr, lay.R)[:, b + 1:]
    fits = {}
    want = only or LEARNED
    if "shared1" in want:
        w1 = rs.fit_shared(window(Ftr, b), Yf_next, lay.Lf, 1)
        fits["shared1"] = lambda F, D, Y: rs.from_frames(rs.predict_shared(window(F, b), lay.Lf, w1, 1), lay.R)
    if "shared2" in want:
        w2 = rs.fit_shared(window(Ftr, b), Yf_next, lay.Lf, 2)
        fits["shared2"] = lambda F, D, Y: rs.from_frames(rs.predict_shared(window(F, b), lay.Lf, w2, 2), lay.R)
    if "local" in want:
        Wl = rs.fit_per_body(window(Ftr, b), Yf_next, lay.nb)
        fits["local"] = lambda F, D, Y: rs.from_frames(rs.predict_per_body(window(F, b), Wl, lay.nb), lay.R)
    if "all" in want:
        everyone = [list(range(lay.n))] * lay.n
        Wa = rs.fit_per_body(window(Ftr, b), Yf_next, everyone)
        fits["all"] = lambda F, D, Y: rs.from_frames(rs.predict_per_body(window(F, b), Wa, everyone), lay.R)
    if "dense" in want:
        # the unconstrained pool gets its best shot: its spectral radius is chosen on held-out training runs
        def fit_dense(D, Y):
            return rs.lstsq(window(D, b).reshape(-1, D.shape[-1]), Y[:, b + 1:].reshape(-1, 2 * lay.n))
        hold = max(1, Ytr.shape[0] // 4) if Ytr.shape[0] > 1 else 0
        if hold:
            val = [np.sqrt(((window(D[-hold:], b) @ fit_dense(D[:-hold], Ytr[:-hold])
                             - Ytr[-hold:, b + 1:].reshape(hold, -1, 2 * lay.n)) ** 2).mean()) for D in Dtr]
            best = int(np.argmin(val))
        else:
            best = len(Dtr) - 1
        Wd = fit_dense(Dtr[best], Ytr)
        fits["dense"] = lambda F, D, Y: (window(D[best], b) @ Wd).reshape(D[best].shape[0], -1, lay.n, 2)
        fits["dense_radius"] = lay.radii[best]
        fits["dense_index"] = best
    if "physics" in want:
        Ph = rs.physics_features(Ytr, lay.L)[:, b - 1:-1]          # rows t = b .. T-2 (features start at t = 1)
        wp = rs.lstsq(Ph.reshape(-1, 3), Ytr[:, b + 1:].reshape(-1))
        fits["physics"] = lambda F, D, Y: rs.physics_features(Y, lay.L)[:, b - 1:-1] @ wp
    return fits


def run(cfg: dict, seed: int):
    p = cfg["r1"]
    w = config.world_from(cfg)
    light = p.get("light", False)
    learned = tuple(m for m in LEARNED if not (light and m == "dense"))
    models = ("kalman", "exact") + learned
    b, sigma = p["burn"], p["noise"] * p["amplitude"]
    per_layout, curves, curves_clean, te_pair, te_cond, adj, layouts, oracle_steps = [], [], [], [], [], [], [], []
    example = None
    for k in range(p["layouts"]):
        lay = Layout(w, p, np.random.default_rng([seed, k]))
        layouts.append(lay)
        P0 = rs.initial_covariance(lay.n, p["amplitude"], w.omega0)
        row = {"layout": k, "springs": len(lay.edges), "mode_periods": lay.mode_periods, "errors": {}, "clean": {},
               "kalman_theory": {}, "exact_clean_theory": {}}
        steps_k = []
        for i, q in enumerate(p["q_levels"]):
            Xtr, Ytr = data(w, lay.P, lay.edges, p, q, p["train_runs"], np.random.default_rng([seed, k, i, 0]))
            Xte, Yte = data(w, lay.P, lay.edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
            if p["tank"] == "ringing":       # tuned on this level's training runs only
                lay.tank = tank_of(p, Ytr)
                row.setdefault("ring_periods", {})[str(q)] = [float(2 * np.pi / np.angle(m))
                                                              for m in lay.tank.mus if m.imag > 0]
            (Ftr, Dtr), (Fte, Dte) = lay.features(Ytr), lay.features(Yte)
            fits = fit_all(lay, Ftr, Dtr, Ytr, b, learned)
            flat_te = Yte.reshape(Yte.shape[:2] + (-1,))
            K, Cm, _, S = rs.kalman_oracle(lay.Phi, q, sigma**2)
            _, kpred = rs.kalman_run(lay.Phi, K, Cm, flat_te)
            Xf, xpred, clean_mse = rs.kalman_exact(lay.Phi, q, sigma**2, P0, flat_te)
            target = Yte[:, b + 1:]
            clean_next = Xte[:, b + 1:][..., rs.position_index(lay.n)].reshape(target.shape)
            preds = {name: fits[name](Fte, Dte, Yte) for name in learned}
            preds["kalman"] = kpred[:, b:-1].reshape(target.shape)
            preds["exact"] = xpred[:, b:-1].reshape(target.shape)
            row["errors"][str(q)] = {m: float(np.sqrt(((preds[m] - target) ** 2).mean()) / sigma) for m in models}
            row["clean"][str(q)] = {m: float(((preds[m] - clean_next) ** 2).mean() / sigma**2) for m in models}
            if not light:
                row.setdefault("dense_radius", {})[str(q)] = fits["dense_radius"]
            row["kalman_theory"][str(q)] = float(np.sqrt(np.trace(S) / S.shape[0]) / sigma)
            # the settled filter's own memory: its modes, x(t|t) = (I - K C) Phi x(t-1|t-1) + K y(t)
            lam = np.linalg.eigvals((np.eye(len(lay.Phi)) - K @ Cm) @ lay.Phi)
            tau = -1.0 / np.log(np.abs(lam))
            row.setdefault("oracle_memory", {})[str(q)] = {
                "slowest_ticks": float(tau.max()), "median_ticks": float(np.median(tau)),
                "slowest_period_ticks": float(2 * np.pi / max(abs(np.angle(lam[np.argmax(tau)])), 1e-12))}
            row["exact_clean_theory"][str(q)] = float(clean_mse[b:-1].mean() / sigma**2)
            # both oracles step by step over the whole run (against the clean next tilt), and the exact one's expectation
            all_clean = Xte[:, 1:][..., rs.position_index(lay.n)]
            steps_k.append(np.stack([((kpred[:, :-1] - all_clean) ** 2).mean(axis=(0, 2)),
                                     ((xpred[:, :-1] - all_clean) ** 2).mean(axis=(0, 2)), clean_mse[:-1]]) / sigma**2)
            if q != p["q"]:
                continue
            # --- the main noise level: state recovery, frames check, learning curves, transfer entropy, an example
            clean = Xte[:, b:-1]
            pos, rate = rs.position_index(lay.n), rs.rate_index(lay.n)
            rec = {"exact": Xf[:, b:-1]}
            tr_clean = Xtr[:, b:-1]
            readers = [("tanks_all", window(Ftr, b).reshape(Ftr.shape[0], -1, lay.n * 2 * Ftr.shape[-1]),
                        window(Fte, b).reshape(Fte.shape[0], -1, lay.n * 2 * Fte.shape[-1]))]
            if not light:
                readers.append(("dense", window(Dtr[fits["dense_index"]], b), window(Dte[fits["dense_index"]], b)))
            for name, Ftr_, Fte_ in readers:
                M = rs.lstsq(Ftr_.reshape(-1, Ftr_.shape[-1]), tr_clean.reshape(-1, tr_clean.shape[-1]))
                rec[name] = (Fte_.reshape(-1, Fte_.shape[-1]) @ M).reshape(clean.shape)
            own = np.empty_like(clean)          # each body's own tank alone, its own state (frames back to world)
            for v in range(lay.n):
                cols = [4 * v, 4 * v + 1, 4 * v + 2, 4 * v + 3]
                A = window(Ftr, b)[:, :, v].reshape(-1, 2 * Ftr.shape[-1])
                M = rs.lstsq(A, tr_clean[..., cols].reshape(-1, 4))
                own[..., cols] = (window(Fte, b)[:, :, v].reshape(-1, 2 * Fte.shape[-1]) @ M).reshape(clean.shape[:2] + (4,))
            rec["tanks_own"] = own
            # every tank read with shared weights (two hops), as the shared one-step readout: what the tanks hold,
            # measured with few weights. The full readouts above pay for many weights fitted on smooth, correlated rows.
            shared = np.empty_like(clean)
            for phase in (0, 1):                               # tilts, then rates (state: body x phase x direction)
                idx = np.array([4 * v + 2 * phase + d for v in range(lay.n) for d in (0, 1)])
                tgt = rs.to_frames(tr_clean[..., idx].reshape(tr_clean.shape[:2] + (lay.n, 2)), lay.R)
                ws = rs.fit_shared(window(Ftr, b), tgt, lay.Lf, 2)
                est = rs.from_frames(rs.predict_shared(window(Fte, b), lay.Lf, ws, 2), lay.R)
                shared[..., idx] = est.reshape(clean.shape[:2] + (2 * lay.n,))
            rec["tanks_shared"] = shared
            row["r2"] ={name: {"positions": rs.r2(est[..., pos], clean[..., pos]),
                                "rates": rs.r2(est[..., rate], clean[..., rate])} for name, est in rec.items()}
            msq = lambda est, idx: float(((est[..., idx] - clean[..., idx]) ** 2).mean())
            row["state_vs_oracle"] = {name: {"positions": msq(est, pos) / msq(rec["exact"], pos),
                                             "rates": msq(est, rate) / msq(rec["exact"], rate)}
                                      for name, est in rec.items()}
            row["oracle_state_error"] = {"positions_over_sigma": np.sqrt(msq(rec["exact"], pos)) / sigma,
                                         "rates_over_sigma_omega0": np.sqrt(msq(rec["exact"], rate)) / (sigma * w.omega0)}
            # frames change nothing for the shared readout
            Fw_tr, Fw_te = lay.tank.run(Ytr, axis=1), lay.tank.run(Yte, axis=1)
            w_world = rs.fit_shared(window(Fw_tr, b), Ytr[:, b + 1:], lay.L, 1)
            row["frames_max_diff"] = float(np.abs(rs.predict_shared(window(Fw_te, b), lay.L, w_world, 1)
                                                  - preds["shared1"]).max() / sigma)
            if light:
                continue
            # learning curves: the first `size` training steps
            used = Ytr.shape[1] - b - 1
            curve = np.full((len(CURVE_MODELS), len(p["curve"])), np.nan)
            curve_c = np.full_like(curve, np.nan)
            for j, size in enumerate(p["curve"]):
                runs_needed = int(np.ceil(size / used))
                sub = slice(0, runs_needed)
                if size >= used:
                    f = fit_all(lay, Ftr[sub], [D[sub] for D in Dtr], Ytr[sub], b, CURVE_MODELS)
                else:  # a partial run: cut the run short (keep the burn-in)
                    cut = b + size + 1
                    f = fit_all(lay, Ftr[:1, :cut], [D[:1, :cut] for D in Dtr], Ytr[:1, :cut], b, CURVE_MODELS)
                for i_, name in enumerate(CURVE_MODELS):
                    pr = f[name](Fte, Dte, Yte)
                    curve[i_, j] = np.sqrt(((pr - target) ** 2).mean()) / sigma
                    curve_c[i_, j] = ((pr - clean_next) ** 2).mean() / sigma**2
            curves.append(curve), curves_clean.append(curve_c)
            # transfer entropy between tanks (world-frame targets; full weights, so frames don't matter)
            T_pair, T_cond = np.zeros((lay.n, lay.n)), np.zeros((lay.n, lay.n))
            for v in range(lay.n):
                yv_tr, yv_te = Ytr[:, b + 1:, v], Yte[:, b + 1:, v]

                def resid(sources):
                    A = window(Ftr, b)[:, :, sources].reshape(-1, len(sources) * 2 * Ftr.shape[-1])
                    Wv = rs.lstsq(A, yv_tr.reshape(-1, 2))
                    At = window(Fte, b)[:, :, sources].reshape(-1, len(sources) * 2 * Fte.shape[-1])
                    return yv_te.reshape(-1, 2) - At @ Wv

                own_res = resid([v])
                every_res = resid(list(range(lay.n)))
                for u in range(lay.n):
                    if u == v:
                        continue
                    T_pair[u, v] = rs.gaussian_te(own_res, resid([v, u]))
                    T_cond[u, v] = rs.gaussian_te(resid([x for x in range(lay.n) if x != u]), every_res)
            A_true = np.zeros((lay.n, lay.n))
            for u, v in lay.edges:
                A_true[u, v] = A_true[v, u] = 1
            off = ~np.eye(lay.n, dtype=bool)
            row["te_auroc"] = {"pairwise": metrics.auroc(T_pair[off], A_true[off]),
                               "conditional": metrics.auroc(T_cond[off], A_true[off])}
            te_pair.append(T_pair), te_cond.append(T_cond), adj.append(A_true)
            if example is None:
                example = {"y": Yte[0, b + 1:b + 201, 0], "true": Xte[0, b + 1:b + 201][..., [0, 1]],
                           "exact": preds["exact"][0, :200, 0], "shared1": preds["shared1"][0, :200, 0],
                           "physics": preds["physics"][0, :200, 0], "dense": preds["dense"][0, :200, 0]}
        oracle_steps.append(np.array(steps_k))
        per_layout.append(row)

    mean = lambda f: float(np.mean([f(r) for r in per_layout]))
    qs = list(map(str, p["q_levels"]))
    states = ("exact", "tanks_own", "tanks_shared", "tanks_all") + (() if light else ("dense",))
    summary = {
        "errors": {q: {m: mean(lambda r: r["errors"][q][m]) for m in models} for q in qs},
        "excess_over_kalman": {q: {m: mean(lambda r: r["errors"][q][m] / r["errors"][q]["kalman"]) for m in models}
                               for q in qs},
        "clean": {q: {m: mean(lambda r: r["clean"][q][m]) for m in models} for q in qs},
        "clean_excess": {q: {m: mean(lambda r: r["clean"][q][m] / r["clean"][q]["exact"] - 1) for m in models}
                         for q in qs},
        "clean_excess_max": {q: {m: max(r["clean"][q][m] / r["clean"][q]["exact"] - 1 for r in per_layout)
                                 for m in models} for q in qs},
        "kalman_theory": {q: mean(lambda r: r["kalman_theory"][q]) for q in qs},
        "exact_clean_theory": {q: mean(lambda r: r["exact_clean_theory"][q]) for q in qs},
        "r2": {name: {part: mean(lambda r: r["r2"][name][part]) for part in ("positions", "rates")} for name in states},
        "state_vs_oracle": {name: {part: mean(lambda r: r["state_vs_oracle"][name][part])
                                   for part in ("positions", "rates")} for name in states},
        "oracle_state_error": {k: mean(lambda r: r["oracle_state_error"][k])
                               for k in ("positions_over_sigma", "rates_over_sigma_omega0")},
        "frames_max_diff": max(r["frames_max_diff"] for r in per_layout),
    }
    if not light:
        summary["te_auroc"] = {kind: mean(lambda r: r["te_auroc"][kind]) for kind in ("pairwise", "conditional")}
    lay0 = layouts[0]
    f = lay0.tank.features
    nb_sizes = [len(s) for s in lay0.nb]
    learned_numbers = {"physics": 3, "shared1": 2 * f, "shared2": 3 * f,
                       "local": int(sum(s * 2 * f * 2 for s in nb_sizes)), "all": lay0.n * (lay0.n * 2 * f) * 2,
                       "dense": (2 * lay0.n + lay0.n * 2 * (f - 1)) * 2 * lay0.n, "kalman": 0, "exact": 0}
    metrics_ = {"per_layout": per_layout, "summary": summary, "learned_numbers_layout0": learned_numbers,
                "curve_models": list(CURVE_MODELS), "curve_sizes": p["curve"], "models": list(models),
                "tank_features": f}
    arrays = {"kernels": lay0.tank.kernels(160), "P": np.array([lay.P for lay in layouts]),
              "edges": np.array([lay.edges for lay in layouts]), "frames": np.array([lay.R for lay in layouts]),
              "oracle_steps": np.array(oracle_steps)}
    if not light:
        arrays.update({"curves": np.array(curves), "curves_clean": np.array(curves_clean), "te_pair": np.array(te_pair),
                       "te_cond": np.array(te_cond), "adjacency": np.array(adj)})
        arrays.update({f"example_{k}": v for k, v in example.items()})
    return metrics_, arrays


if __name__ == "__main__":
    main("r1", run)
