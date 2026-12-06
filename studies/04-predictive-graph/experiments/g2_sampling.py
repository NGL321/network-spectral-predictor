"""G2: the predictive graph as a sampler. Can its prediction, plus noise, stand in for the senses?

G1's models (the same streams, so the same models) are used two ways:
  one step     each model's prediction as the mean of a Gaussian whose covariance is the model's own one-step error
               covariance on the training runs (all 2n tilts jointly). Scored by the negative log-likelihood of the next
               reading and by how often the reading falls in the central 90% interval, against the exact Kalman
               filter's own predictive distribution (true model, true noise: the best possible).
  free running from the end of the burn-in, each model runs on its own for the rest of the run: its prediction plus
               noise becomes the next reading. Noise enters at the senses (a draw from that error covariance: the
               textbook sampler, as the prediction plus its innovation) or mostly in the vertices' reservoirs: the
               senses keep only their own white noise (sigma, known), and Gaussian noise on every vertex reservoir unit
               supplies the rest of the error covariance, the part the unmeasured world adds (scaled so that,
               teacher-forced, it adds that much variance to the predictions). The runs it generates are compared with
               the real test runs: variance, spectrum, and how strongly the two ends of each spring move together.
               (The senses' white noise sets the readings' spectrum above about 0.05 cycles per tick, so a sampler
               without it would be far off there whatever its dynamics.)
Samplers:
  free (sense noise), free (reservoir noise)   G1's free graph
  vertex (sense noise)                          each vertex alone
  tank_shared2 (sense noise)                    Part 1's best readout, stepped in closed loop
  true model                                    the world's own dynamics from the exact filter's state: the best
                                                possible sampler; its distance from the real runs is the sampling noise
"""

import numpy as np
import torch
from common import main
from g1_memory import data, variant
from scipy.signal import welch

from nsp import config, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def kalman_predictive(Phi, q, s2, P0, T):
    """The exact Kalman filter's predictive covariance of y(t+1) made at t, for t = 0 .. T-1. The filter's covariances
    do not depend on the readings, so one pass serves every run (the same recursion as `rs.kalman_exact`)."""
    D = Phi.shape[0]
    C, Q = rs._observe_and_jolt(D, q)
    m = C.shape[0]
    P, out = P0.copy(), np.empty((T, m, m))
    for t in range(T):
        S = C @ P @ C.T + s2 * np.eye(m)
        K = P @ C.T @ np.linalg.inv(S)
        P = Phi @ ((np.eye(D) - K @ C) @ P) @ Phi.T + Q
        out[t] = C @ P @ C.T + s2 * np.eye(m)
    return out


def gaussian_scores(err, cov, z=1.6448536269514722):
    """Mean negative log-likelihood per tilt (nats) and coverage of the central interval at +-z standard deviations.
    err (runs, T, D); cov (D, D) or (T, D, D)."""
    D = err.shape[-1]
    cov = np.broadcast_to(cov, (err.shape[1], D, D))
    inv = np.linalg.inv(cov)
    quad = np.einsum("rti,tij,rtj->rt", err, inv, err)
    logdet = np.linalg.slogdet(cov)[1]
    nll = 0.5 * (D * np.log(2 * np.pi) + logdet[None] + quad) / D
    sd = np.sqrt(np.einsum("tii->ti", cov))
    return float(nll.mean()), float((np.abs(err) <= z * sd[None]).mean())


class TankStepper:
    """Part 1's best readout one tick at a time: R1w's tank in body frames and one shared readout through two hops of
    the sheaf, as `rs.Tank.run` and `rs.predict_shared` compute it over whole runs."""

    def __init__(self, tank, R, Lf, w, reach=2):
        self.mu, self.gain = np.array(tank.mus), 1.0 - np.abs(np.array(tank.mus))
        self.ring, self.R, self.Lf, self.w, self.reach = tank.ringing, R, Lf, w, reach

    def reset(self, runs, n):
        self.z = np.zeros((runs, n, 2, len(self.mu)), complex)

    def step(self, y):
        yf = rs.to_frames(y, self.R)
        F = np.concatenate([yf[..., None], self.z.real, self.z[..., self.ring].imag], -1)
        pred = rs.predict_shared(F, self.Lf, self.w, self.reach)
        self.z = self.mu * self.z + self.gain * yf[..., None]
        return rs.from_frames(pred, self.R)

    def run(self, Y, start, steps, rng, sense_cov):
        runs, _, n, d = Y.shape
        self.reset(runs, n)
        for t in range(start):
            y = self.step(Y[:, t])
        out = np.empty((runs, steps, n, d))
        for t in range(steps):
            y = y + rng.multivariate_normal(np.zeros(n * d), sense_cov, size=runs).reshape(runs, n, d)
            out[:, t] = y
            y = self.step(y)
        return out


def statistics(Ygen, springs, axes, band, segment):
    """What a set of runs looks like: variance per tilt, the mean spectrum (Welch), and each spring's two ends' along-
    axis correlation. Ygen (runs, T, n, 2)."""
    f, psd = welch(Ygen, nperseg=segment, axis=1)                    # (runs, F, n, 2)
    keep = (f > 0) & (f <= band)
    along = lambda v: np.einsum("rtd,d->rt", Ygen[:, :, v[0]], v[1])
    corr = []
    for (u, v), nvec in zip(springs, axes):
        a, b = along((u, nvec)), along((v, nvec))
        corr.append(np.mean([np.corrcoef(a[r], b[r])[0, 1] for r in range(len(a))]))
    return {"var": Ygen.var(axis=1).mean(0), "psd": psd[:, keep].mean(axis=(0, 2, 3)), "freqs": f[keep],
            "corr": np.array(corr)}


def compare(gen, real):
    """How far a sampler's statistics sit from the real runs'."""
    return {"var_ratio": float(np.mean(gen["var"] / real["var"])),
            "spectrum_distance": float(np.sqrt(np.mean((np.log10(gen["psd"]) - np.log10(real["psd"])) ** 2))),
            "coupling_error": float(np.mean(np.abs(gen["corr"] - real["corr"])))}


def build_graph(name, p, cfg_g1, n, springs, T, Y, train_all, fit, val, b, grng, mus):
    """G1's model for a variant, rebuilt from the same stream: closed-form start, gradient refinement, final readouts
    on all training runs. Returns the graph and its full pass over every run."""
    spec, _ = variant(name, n, springs, cfg_g1)
    kind = "leaky" if name == "free_leaky" else p["reservoir"]
    g = pg.Graph.make(spec, n, 2, T, grng, kind, tuple(mus) + (0j,), p["leaky_vertex_units"], p["leaky_edge_units"],
                      p["leak"], p["share"] and name != "free_local")
    if spec is not None:
        g.lam = 1e-8
        g.params = pg.granger_init(g, Y[train_all], fit, b, grng)
    pg.train(g, Y[train_all], fit, val, b, p["adam_steps"], p["learning_rate"], p["stride"])
    with torch.no_grad():
        return g, g.forward(Y, train_all, b)


def run(cfg: dict, seed: int):
    p = cfg["g2"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr, H = p["train_runs"], p["steps"] - p["burn"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    rows, arrays = [], {}
    for k in range(p["layouts"]):
        lrng = np.random.default_rng([seed, k])
        P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
        edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
        springs = [tuple(sorted(e)) for e in edges]
        axes = sheaf.axes(P, springs)
        Phi = sheaf.exact_step(w, P, edges)
        P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
        for q in p["levels"]:
            i = p["r1_levels"].index(q)
            Xtr, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
            Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
            nrng = np.random.default_rng([seed, k, i, 200])      # the samplers' noise
            row = {"layout": k, "q": q, "one_step": {}, "free_run": {}}
            # --- the exact filter: its predictive distribution, and the best possible sampler
            Xf, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
            S = kalman_predictive(Phi, q, sigma**2, P0, T)
            err = Yte[:, b + 1:].reshape(len(Yte), -1, 2 * n) - xpred[:, b:-1]
            row["one_step"]["exact"] = dict(zip(("nll", "coverage"), gaussian_scores(err, S[b:-1])))
            x0 = Xf[:, b - 1] @ Phi.T                               # x(b | b-1): the filter's prediction of the state
            X = rs.simulate_noisy(Phi, x0, H - 1, q, nrng)
            gen = {"true_model": X[..., rs.position_index(n)].reshape(len(Yte), H, n, 2)
                   + nrng.normal(0.0, sigma, (len(Yte), H, n, 2))}
            # --- Part 1's best readout as a sampler
            tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ytr, axis=1) * p["ring_scale"], p["ring_decay"])
            R = rs.spring_frames(P, edges)
            Lf = rs.laplacian_in_frames(sheaf.sheaf_laplacian(P, edges), R)
            Ftr = tank.run(rs.to_frames(Ytr, R), axis=1)
            w2 = rs.fit_shared(Ftr[:, b:-1], rs.to_frames(Ytr, R)[:, b + 1:], Lf, 2)
            res_tr = (Ytr[:, b + 1:] - rs.from_frames(rs.predict_shared(Ftr[:, b:-1], Lf, w2, 2), R)).reshape(-1, 2 * n)
            Sig = np.cov(res_tr.T)
            Fte = tank.run(rs.to_frames(Yte, R), axis=1)
            err = (Yte[:, b + 1:] - rs.from_frames(rs.predict_shared(Fte[:, b:-1], Lf, w2, 2), R)).reshape(
                len(Yte), -1, 2 * n)
            row["one_step"]["tank_shared2"] = dict(zip(("nll", "coverage"), gaussian_scores(err, Sig)))
            gen["tank_shared2"] = TankStepper(tank, R, Lf, w2).run(Yte, b, H, nrng, Sig)
            # --- the predictive graph
            Y = torch.from_numpy(np.concatenate([Ytr, Yte]).transpose(0, 2, 3, 1).copy())
            for name in p["samplers"]:
                vi = p["g1_variants"].index(name)
                grng = np.random.default_rng([seed, k, i, 100 + vi])      # G1's stream for this variant
                g, out = build_graph(name, p, p, n, springs, T, Y, train_all, fit, val, b, grng, tank.mus)
                yhat = out["yhat"].numpy().transpose(0, 3, 1, 2)            # (runs, T, n, 2), index t predicts t + 1
                res_tr = (Ytr[:, b + 1:] - yhat[train_all][:, b:-1]).reshape(-1, 2 * n)
                Sig = np.cov(res_tr.T)
                err = (Yte[:, b + 1:] - yhat[test][:, b:-1]).reshape(len(Yte), -1, 2 * n)
                row["one_step"][name] = dict(zip(("nll", "coverage"), gaussian_scores(err, Sig)))
                st = pg.Stepper(g, out)
                gen[f"{name}_sense"] = st.run(Yte, b, H, nrng, sense_cov=Sig)
                if name == "free":
                    # reservoir noise: the senses keep their own white noise, the reservoirs supply the rest of Sig.
                    # Its effect is measured once (teacher-forced, training runs), then the noise is rescaled.
                    rest = max(np.trace(Sig) / (2 * n) - sigma**2, 0.05 * sigma**2)
                    s0 = p["calibration_scale"]
                    st.reset(ntr)
                    plain = np.stack([st.step(Ytr[:, t]) for t in range(T - 1)], 1)
                    st.reset(ntr)
                    noisy = np.stack([st.step(Ytr[:, t], nrng.normal(0.0, s0, st.cv.shape)) for t in range(T - 1)], 1)
                    added = (noisy[:, b:] - plain[:, b:]).var(axis=(0, 1)).mean()
                    scale = s0 * np.sqrt(rest / added)
                    row["reservoir_noise_scale"] = float(scale)
                    row["reservoir_share"] = float(rest / (np.trace(Sig) / (2 * n)))
                    gen["free_reservoir"] = st.run(Yte, b, H, nrng, sense_cov=sigma**2 * np.eye(2 * n),
                                                   reservoir_scale=scale)
            # --- compare every sampler with the real runs
            real = statistics(Yte[:, b:], springs, axes, p["band"], p["segment"])
            row["free_run"] = {m: compare(statistics(v, springs, axes, p["band"], p["segment"]), real)
                               for m, v in gen.items()}
            for m in ("exact", "tank_shared2") + tuple(p["samplers"]):
                row["one_step"][m]["excess_nll"] = row["one_step"][m]["nll"] - row["one_step"]["exact"]["nll"]
            rows.append(row)
            print(f"layout {k} q {q:g}: excess nll " + ", ".join(f"{m} {v['excess_nll']:+.3f}" for m, v in
                                                                 row["one_step"].items())
                  + " | spectrum distance " + ", ".join(f"{m} {v['spectrum_distance']:.3f}" for m, v in
                                                        row["free_run"].items()), flush=True)
            if k == 0 and q == p["main_q"]:
                arrays["example/real"] = Yte[0, b:, 0, 0]
                for m, v in gen.items():
                    arrays[f"example/{m}"] = v[0, :, 0, 0]
                arrays["psd/freqs"] = real["freqs"]
                arrays["psd/real"] = real["psd"]
                for m, v in gen.items():
                    arrays[f"psd/{m}"] = statistics(v, springs, axes, p["band"], p["segment"])["psd"]
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {
            "excess_nll": {m: float(np.median([r["one_step"][m]["excess_nll"] for r in sel])) for m in sel[0]["one_step"]},
            "coverage": {m: float(np.median([r["one_step"][m]["coverage"] for r in sel])) for m in sel[0]["one_step"]},
            "free_run": {m: {s: float(np.median([r["free_run"][m][s] for r in sel])) for s in sel[0]["free_run"][m]}
                         for m in sel[0]["free_run"]}}
    return {"rows": rows, "summary": summary, "sigma": sigma}, arrays


if __name__ == "__main__":
    main("g2", run)
