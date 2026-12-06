"""S6: from scratch through a narrow band. How many bodies does the graph not sense, and what are they joined to? On S2a's
layouts, runs and hidden bodies (the same named random streams; S2b learned the same settings told the structure).

The graph is given the sensed bodies' channels in an order drawn per layout and nothing else: not which channels are
one body, not how many bodies it does not sense, not which bodies are joined. Its pool of slots (`slots`) holds more
vertices than the sensed channels fill; idle slots can be recruited as hidden vertices.

The start reads S1's addendum's time-symmetric fit, x(t + L) + x(t - L) from x(t), over the sensed channels alone:

  count       What the sensed channels' fit cannot explain is what the hidden bodies pull, M_sh (x_h(t) - B x_s(t)): a
              signal of rank two per hidden body (its two directions), on top of the readings' noise. Its singular
              values above `rank_factor` times their median count the hidden directions; half of them, rounded up,
              the bodies to recruit.
  completion  That signal's leading directions, c(t), are the hidden bodies' motion seen through an unknown linear map.
              Completing the readings with x_h = A c + B x_s, the fit over the completed channels must give a symmetric
              stiffness (a spring pulls both its ends alike); A and B are chosen so that it does (least squares from
              several starts). This fixes the hidden bodies' channels up to a rotation of their frame.
  structure   On the completed stiffness, S5's reading: the two directions of the world from the motions that stretch
              no spring (a balanced +-1 pattern on the sensed channels), the hidden body's frame turned until those
              motions move it as they move the others, the sensed channels paired into bodies by rank-one blocks, and
              the pairs ranked by their blocks, the learner's energy on the completed runs choosing how many to keep.
  learning    The graph on those slots and pairs, the hidden vertex included, learned as S2b learns, from that
              structure and its angles: the readout solved where the data are complete (the sensed bodies whose every
              spring leads to a sensed body), then the angles by L-BFGS through the graph's own filter, on the sensed
              copies' one-step prediction error; at test, the hidden body withheld, it predicts through its filter.

Predictors of the sensed bodies' next tilts on the test runs:

  exact_partial   the exact Kalman filter, true model, the same partial readings: the yardstick
  cva             subspace identification (`nsp.subspace`): canonical variate analysis of the sensed channels, its
                  order the canonical correlations above `cva_threshold`, its own steady filter: the black box
  sensed_only     the graph of the sensed bodies alone, its structure read the same way (no hidden vertices)
  scratch         the graph from scratch, as above, when the count says one hidden body (completing two bodies'
                  channels, mixed by an unknown rotation of four dimensions, is not written: with two, the count and
                  the black box are reported)
S2b's `through_filter` on the same settings is the graph told the structure (its notebook joins them).
"""

import itertools
import os
import time

import numpy as np
import torch
from common import finished, main
from g1_memory import data
from g4_readout import READOUTS
from learner import choose_ridge, energy_of, finish, learn, start
from s1_springs import graph_on
from s2_hidden import graph as linear_graph_on
from s2b_learn_hidden import complete_readout, filter_eval, through_filter
from s5_scratch import directions, pairings, ranking_from
from scipy.optimize import least_squares

from nsp import config, metrics, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs
from nsp import subspace as sub


def lagged(Y: np.ndarray, lag: int, U: np.ndarray | None = None):
    """The time-symmetric fit over the channels of Y (runs, T, c): M (c, c) with x(t+L) + x(t-L) ~ M x(t), and the
    residual (runs, T - 2L, c) at ticks L .. T-L-1. With known pushes U (runs, T, m), u(t) acting over the tick after
    t, the pushes of the window, u(t-L) .. u(t+L-1), are regressors too (their pull on the two-sided sum is all that
    breaks the relation in a pushed world); the residual then has their part taken off, and their coefficients
    H (2L, c, m) are returned as well."""
    c = Y.shape[2]
    T = Y.shape[1]
    X, Z = Y[:, lag:-lag], Y[:, 2 * lag:] + Y[:, :-2 * lag]
    if U is None:
        M = np.linalg.lstsq(X.reshape(-1, c), Z.reshape(-1, c), rcond=None)[0].T
        return M, Z - X @ M.T
    m = U.shape[2]
    A = np.concatenate([X] + [U[:, lag + j:T - lag + j] for j in range(-lag, lag)], 2)
    coef = np.linalg.lstsq(A.reshape(-1, A.shape[2]), Z.reshape(-1, c), rcond=None)[0].T
    M, H = coef[:, :c], coef[:, c:].reshape(c, 2 * lag, m).transpose(1, 0, 2)
    return M, Z - A @ coef.T, H


def stiffness(M: np.ndarray, lag: int, dt: float) -> np.ndarray:
    """K = (arccos(M / 2) / (lag dt))^2 through M's eigenvectors (M symmetrised)."""
    ev, V = np.linalg.eigh(0.5 * (M + M.T))
    return V @ np.diag((np.arccos(np.clip(ev / 2.0, -1.0, 1.0)) / (lag * dt)) ** 2) @ V.T


def hidden_count(R: np.ndarray, factor: float):
    """The hidden directions in the residual R (runs, T', c): its singular values above `factor` times the noise's,
    the median of the smaller half (so that up to half the channels can carry hidden pulls). Returns (bodies,
    directions, singular values over the noise's, the leading right singular vectors)."""
    Rf = R.reshape(-1, R.shape[2])
    _, s, Vt = np.linalg.svd(Rf - Rf.mean(0), full_matrices=False)
    rel = s / np.median(s[len(s) // 2:])
    rank = int((rel > factor).sum())
    return (rank + 1) // 2, rank, rel, Vt


def complete(Ys: np.ndarray, R: np.ndarray, Vt: np.ndarray, h: int, lag: int, starts: int,
             U: np.ndarray | None = None):
    """The sensed channels Ys (runs, T, c) completed with 2h hidden ones, x_h = A c + B x_s, c the residual's leading
    directions, chosen so that the completed time-symmetric fit is symmetric (with known pushes U (runs, T, m) as its
    regressors too). Returns the completed readings (runs, T - 2L, c + 2h) and the completed fit's asymmetry
    (relative)."""
    c = Ys.shape[2]
    m = c + 2 * h
    cc = R @ Vt[:2 * h].T                                                   # (runs, T - 2L, 2h)
    Yc = np.concatenate([Ys[:, lag:-lag], cc], 2)
    Mc = lagged(Yc, lag)[0] if U is None else lagged(Yc, lag, U[:, lag:-lag])[0]

    def G_of(theta):
        G = np.eye(m)
        G[c:, c:] = theta[:4 * h * h].reshape(2 * h, 2 * h)
        G[c:, :c] = theta[4 * h * h:].reshape(2 * h, c)
        return G

    def asym(theta):
        G = G_of(theta)
        Mx = G @ Mc @ np.linalg.inv(G)
        return (Mx - Mx.T)[np.triu_indices(m, 1)]
    best = None
    for s in range(starts):
        th0 = np.concatenate([np.random.default_rng(s).normal(0.0, 1.0, 4 * h * h), np.zeros(2 * h * c)])
        r = least_squares(asym, th0)
        if best is None or r.cost < best.cost:
            best = r
    G = G_of(best.x)
    Mx = G @ Mc @ np.linalg.inv(G)
    return Yc @ G.T, float(np.linalg.norm(Mx - Mx.T) / np.linalg.norm(Mx))


def directions_completed(C: np.ndarray, c: int):
    """S5's directions on a completed coupling C (stiffness less its smallest eigenvalue): the balanced +-1 pattern
    on the c sensed channels nearest the span of C's four least-moved motions (the hidden channels free). Returns
    (half a, half b, the residual, the runner-up's)."""
    _, V = np.linalg.eigh(C)
    E = V[:, :4]
    scored = []
    for rest in itertools.combinations(range(1, c), c // 2 - 1):
        v = -np.ones(c)
        v[[0, *rest]] = 1.0
        a = np.linalg.lstsq(E[:c], v, rcond=None)[0]
        scored.append((float(np.linalg.norm(E[:c] @ a - v) / np.linalg.norm(v)), (0, *rest)))
    scored.sort()
    a = list(scored[0][1])
    return a, [j for j in range(c) if j not in a], scored[0][0], scored[1][0]


def turn_hidden(C: np.ndarray, c: int, half_a, half_b):
    """The angle (and reflection) of one hidden body's frame that lets a shift of every body along each direction
    stretch nothing: the hidden channels (the last two) turned so that C [1 on half a; e_1] and C [1 on half b; e_2]
    are smallest. Returns the 2 x 2 map to apply to the hidden channels, and the residual."""
    best = None
    for flip in (1.0, -1.0):
        for phi in np.linspace(0.0, 2 * np.pi, 720, endpoint=False):
            O = np.array([[np.cos(phi), -np.sin(phi)], [flip * np.sin(phi), flip * np.cos(phi)]])
            tot = 0.0
            for half, e in ((half_a, 0), (half_b, 1)):
                v = np.zeros(c + 2)
                v[half] = 1.0
                v[c:] = O[e]                                   # the hidden channels read O x_h: row e is direction e
                tot += float(np.linalg.norm(C @ v) ** 2)
            if best is None or tot < best[0]:
                best = (tot, O)
    return best[1], best[0]


def setting(cfg, seed, k, q):
    p = cfg["s6"]
    w = config.world_from(cfg)
    b, sigma, n, T, lag = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"], p["lag"]
    ntr = p["train_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + p["test_runs"])
    folds = pg.parts(ntr, p["folds"])
    lrng = np.random.default_rng([seed, k])                                 # R1's layout stream
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    Phi = sheaf.exact_step(w, P, edges)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    Xte, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    order = np.random.default_rng([seed, k, 200]).permutation(n)          # S2a's and S2b's hidden bodies
    Yall = np.concatenate([Ytr, Yte]).reshape(ntr + p["test_runs"], T, 2 * n)
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    clean_q = clean_next.reshape(clean_next.shape[:2] + (2 * n,))           # (runs, T', 2n)
    start_mu, tried = READOUTS["default"]
    prior = p["amplitude"] ** 2 + sigma**2
    rows = []
    for h_true in p["hidden_counts"]:
        hidden = sorted(order[:h_true].tolist())
        sensed_bodies = [v for v in range(n) if v not in hidden]
        tilts = [2 * v + j for v in sensed_bodies for j in range(2)]
        perm = np.random.default_rng([seed, k, 500, h_true]).permutation(len(tilts))   # channel j reads tilts[perm[j]]
        Ych = Yall[:, :, tilts][:, :, perm]
        c = Ych.shape[2]
        clean_ch = clean_q[:, :, tilts][:, :, perm]
        sensed_mask = np.ones(2 * n, bool)
        for v in hidden:
            sensed_mask[2 * v:2 * v + 2] = False
        _, xpart, _ = rs.kalman_partial(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)), sensed_mask)
        err_ch = lambda pred, clean_ch=clean_ch: float(((pred[:, b:-1] - clean_ch) ** 2).mean() / sigma**2)
        exact = err_ch(xpart[:, :, tilts][:, :, perm])
        res = {"exact_partial": {"sensed": exact}}
        t0 = time.time()

        # the black box
        corr = sub.correlations(Ych[train_all][:, b:], p["cva_past"], p["cva_past"])
        n_cva = sub.order_from(corr, p["cva_threshold"])
        model = sub.cva(Ych[train_all][:, b:], p["cva_past"], p["cva_past"], n_cva)
        res["cva"] = {"sensed": err_ch(sub.predict(model, Ych[test])), "order": n_cva,
                      "bodies": n_cva / 4, "correlations": corr[:40].tolist(), "seconds": time.time() - t0}

        # the count
        t0 = time.time()
        M, R = lagged(Ych[fit], lag)
        h, rank, rel, Vt = hidden_count(R, p["rank_factor"])
        res["count"] = {"bodies": h, "directions": rank, "singular_over_median": rel[:8].tolist(),
                        "right": h == h_true}
        tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ych[train_all], axis=1) * p["ring_scale"],
                                    p["ring_decay"])
        tank_mus = tuple(tank.mus) + (0j,)

        def keep_on(Ys, ns, K, bodies, tank_mus=tank_mus):
            """S1's selection on the slots `bodies` (pairs of channels of the readings Ys), from K's blocks."""
            pairs = [(u, v) for u in range(ns) for v in range(u + 1, ns)]
            strength, angle = ranking_from(K[np.ix_([ch for bd in bodies for ch in bd],
                                                    [ch for bd in bodies for ch in bd])], pairs)
            order_ = np.argsort(-strength, kind="stable")
            Yt = slot_runs(Ys, bodies)[train_all]
            scores = []
            for kk in range(len(pairs) + 1):
                g = graph_on({**p, "n": ns}, ns, Ys.shape[1], [pairs[j] for j in order_[:kk]], tank_mus, start_mu)
                if g.spec is not None:
                    g.params = pg.at_angles(g.params, torch.as_tensor(angle[order_[:kk]]))
                obj = energy_of(p, g, Yt, fit, val, folds, b)
                choose_ridge(p, g, Yt, fit, val, folds, b, pg.RIDGES, tried)
                with torch.no_grad():
                    scores.append(float(obj(g.params)))
            kbest = int(np.argmin(scores))
            return sorted(pairs[j] for j in order_[:kbest]), strength, pairs, scores, angle

        # the sensed bodies alone: S5's reading of the sensed channels' own fit
        Ks = stiffness(M, lag, w.dt)
        ha, hb, _, _ = directions(Ks)
        bodies_s = pairings(Ks, ha, hb)[0][1]
        kept_s, _, _, _, _ = keep_on(Ych, len(bodies_s), Ks, bodies_s)
        Yslots = slot_runs(Ych, bodies_s)
        gs = start(graph_on({**p, "n": len(bodies_s)}, len(bodies_s), T, kept_s, tank_mus, start_mu),
                   Yslots[train_all], fit, b)
        learn(p, gs, Yslots[train_all], fit, val, folds, b, tried)
        finish(gs, Yslots[train_all], fit, val, b, tried)
        with torch.no_grad():
            ys = gs.forward(Yslots, train_all, b)["yhat"][test].numpy()       # (runs, slots, 2, T)
        idx = [ch for bd in bodies_s for ch in bd]
        pred_s = np.empty((p["test_runs"], T, c))
        pred_s[:, :, idx] = ys.reshape(p["test_runs"], 2 * len(bodies_s), T).transpose(0, 2, 1)
        res["sensed_only"] = {"sensed": err_ch(pred_s), "kept": [list(x) for x in kept_s], "seconds": time.time() - t0}

        # from scratch: complete, read the structure, learn, predict through the graph's own filter
        t0 = time.time()
        if h != 1:
            res["scratch_skipped"] = f"the count says {h} hidden bodies: completing more than one is not written yet"
        else:
            R_all = (Ych[train_all][:, 2 * lag:] + Ych[train_all][:, :-2 * lag]) - Ych[train_all][:, lag:-lag] @ M.T
            Yc, asym = complete(Ych[train_all], R_all, Vt, h, lag, p["starts"])
            Mc, _ = lagged(Yc[fit], lag)
            K = stiffness(Mc, lag, w.dt)
            C = K - np.linalg.eigvalsh(K).min() * np.eye(c + 2)
            ha, hb, d_res, d_next = directions_completed(C, c)
            O, f_res = turn_hidden(C, c, ha, hb)
            Yc[..., c:] = Yc[..., c:] @ O.T
            G = np.eye(c + 2)
            G[c:, c:] = O
            K = G @ K @ G.T
            bodies = pairings(K[:c, :c], ha, hb)[0][1] + [(c, c + 1)]
            kept, strength, pairs, energies, angle = keep_on(Yc, len(bodies), K, bodies)
            # learning through the graph's own filter, as S2b learns, from this structure and these angles
            nb = len(bodies)
            Yslots = torch.zeros(len(Ych), nb, 2, T, dtype=torch.float64)          # the hidden slot is never read
            Yslots[:, :nb - 1] = slot_runs(Ych, bodies[:-1])
            copies = np.ones(2 * nb, bool)
            copies[-2:] = False
            theta = torch.as_tensor(np.array([angle[pairs.index(e)] for e in kept]))
            complete_ = [v for v in range(nb - 1) if not any(v in e and nb - 1 in e for e in kept)]
            owner = [tilts[perm[a]] // 2 for a, _ in bodies[:-1]] + [hidden[0] if len(hidden) == 1 else -1]
            P_slots = np.asarray(P)[[max(o, 0) for o in owner]]
            touches = np.array([nb - 1 in e for e in kept])
            if not complete_:
                res["scratch_skipped"] = "every sensed body is joined to the hidden one: no complete data for the readout"
                pred_c = None
            else:
                g1 = pg.Graph.make(pg.Spec.build(nb, kept, "diff", 2, p["r"], 0), nb, 2, T, np.random.default_rng(0),
                                   p["reservoir"], tank_mus, share=p["share"], split=p["split"], hops=1, send="now",
                                   mu=float("inf"))
                g1.lam = 1e-8
                lg, prof = complete_readout(g1, theta, Yslots[train_all], complete_, fit, b)
                gf, Ycf, hist = through_filter(p, linear_graph_on(p, nb, T, kept, tank_mus), Yslots, train_all,
                                               copies, prior, b, (theta.clone(), lg, prof, g1, complete_), kept,
                                               P_slots, touches, fit, val, folds)
                pred = filter_eval(gf, Ycf, train_all, test, b, Yslots[test].numpy().reshape(-1, 2 * nb, T), copies,
                                   prior, lambda pred, est: pred)
                idx = [ch for bd in bodies[:-1] for ch in bd]
                pred_c = np.empty((p["test_runs"], T, c))
                pred_c[:, :, idx] = pred[:, :2 * (nb - 1)].transpose(0, 2, 1)
            found = sorted(tuple(sorted((owner[u], owner[v]))) for u, v in kept)
            labels = [tuple(sorted((owner[u], owner[v]))) in set(springs) for u, v in pairs]
            true_bodies = sorted(tuple(sorted(j for j in range(c) if tilts[perm[j]] // 2 == v)) for v in sensed_bodies)
            res["scratch" if pred_c is not None else "scratch_structure"] = {
                **({"sensed": err_ch(pred_c), "history": hist} if pred_c is not None else {}),
                "asymmetry": asym, "directions_residual": [d_res, d_next],
                "frame_residual": f_res,
                "directions_right": len({tilts[perm[j]] % 2 for j in ha}) == 1,
                "bodies_right": sorted(tuple(sorted(bd)) for bd in bodies[:-1]) == true_bodies,
                "kept": [list(x) for x in found], "exact_graph": found == sorted(springs),
                "auroc": metrics.auroc(list(strength), labels), "energies": energies,
                "seconds": time.time() - t0}
        base = res["exact_partial"]["sensed"]
        for arm in [a for a in res if isinstance(res[a], dict) and "sensed" in res[a]]:
            res[arm]["over_exact_partial"] = res[arm]["sensed"] / base
        rows.append({"layout": k, "q": q, "springs": springs, "hidden": hidden, "perm": perm.tolist(), "arms": res})
        sc = res.get("scratch", {})
        print(f"layout {k} q {q:g} hidden {hidden}: count {h} ({rank} directions) | cva order {n_cva}, "
              f"{100 * (res['cva']['over_exact_partial'] - 1):.2f}% | sensed alone "
              f"{100 * (res['sensed_only']['over_exact_partial'] - 1):.2f}%"
              + (f" | scratch {100 * (sc['over_exact_partial'] - 1):.2f}%, directions "
                 f"{'right' if sc['directions_right'] else 'WRONG'}, bodies {'right' if sc['bodies_right'] else 'WRONG'}, "
                 f"springs {'exact' if sc['exact_graph'] else 'NOT exact'}" if sc else ""), flush=True)
    return rows


def slot_runs(Ys, bodies):
    """Readings in the slots' order: slot j holds the channels bodies[j]. (runs, T, channels) -> (runs, slots, 2, T)."""
    idx = [ch for bd in bodies for ch in bd]
    Y = np.asarray(Ys)[:, :, idx]
    return torch.from_numpy(Y.reshape(Y.shape[0], Y.shape[1], len(bodies), 2).transpose(0, 2, 3, 1).copy())


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s6"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows += finished((k, q), lambda k=k, q=q: (setting(cfg, seed, k, q), {}))[0]
    summary = {}
    for q in p["levels"]:
        for h in p["hidden_counts"]:
            sel = [r for r in rows if r["q"] == q and len(r["hidden"]) == h]
            summary[f"{q}/{h}"] = {
                "count_right": int(sum(r["arms"]["count"]["right"] for r in sel)),
                **{a: float(np.median([r["arms"][a]["over_exact_partial"] for r in sel]))
                   for a in ("cva", "sensed_only", "scratch") if all(a in r["arms"] for r in sel)}}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s6", run)
