"""S7d: pushes chosen for what they reveal. Can the graph's actions make one run teach it the springs? On S3's pushed
world (S0's world and layouts, two bodies pushed).

With every body sensed, the time-symmetric fit (S1's addendum) reads the springs from x(t + L) + x(t - L) on x(t),
exactly in an undamped world. From one quiet run it cannot: the four motions that stretch no spring all swing at the
lone pendulum's frequency, and one run's free swing spans only two directions of that four-dimensional family (a
sine and a cosine), so part of the stiffness is never seen. Pushes add what the free swing lacks. The question is
whether pushes chosen for it beat random ones of the same power.

One run per layout and level, the same initial state, jolts and sense noise in every condition:

  quiet     no pushes
  random    S3's pushes: N(0, push^2) in each direction of each pushed body, every tick
  resonant  as seek below, but the mode driven drawn at random, in proportion to what a push adds along it: it
            separates choosing by information from pushing at the world's own frequencies
  seek      the same push power, chosen as the run goes: random for the first `seek_after` ticks; then every `every`
            ticks the time-symmetric fit on the run so far (pushes as regressors) gives a stiffness and its modes, and
            the next ticks drive one mode at its own frequency, along the pushed bodies' part of it (a sinusoid; its
            phase continues across ticks). The mode is Wynn's choice for a sequential D-optimal design (Wynn 1970;
            Fedorov 1972): the one whose push adds most to the log-determinant of the readings' scatter S, on which
            the fit's precision rests. By the matrix determinant lemma that is the largest v' S^-1 v (how little of v
            has been seen) times what the push adds along v: its reach into the mode, |v_pushed|^2, over the mode's
            frequency squared (a push at resonance builds amplitude at rate F / (2 omega)). The bodies each push moves
            are known, as S3's graph knows them. Rule "least_seen", the first design (kept for the record), drives
            instead the mode that moves most along S's least eigenvector.

Scores, from the run (a few ticks lost to the window at each end): the springs' AUROC from the fit's blocks, whether
its top eight pairs are exactly the springs, the springs' median angle error; the least-seen direction's variance
(S's smallest eigenvalue per tick over the sense noise's variance: 1 is a direction seen only through the noise); the
pushes' mean squared size per tick; and the run's swing (mean squared tilt).
"""

import os

import numpy as np
import torch
from common import finished, main
from s1_springs import lagged_stiffness
from s6_narrow import lagged, stiffness

from nsp import config, metrics, sheaf, sphere
from nsp import reservoir as rs

CONDITIONS = ("quiet", "random", "resonant", "seek")


def score(Y, U, lag, dt, P, springs, pushes_known):
    """The time-symmetric fit's springs from one run Y (1, T, 2n) (pushes U (1, T, m) as regressors if known)."""
    n = Y.shape[2] // 2
    if pushes_known:
        M, _, _ = lagged(Y, lag, U)
        K = stiffness(M, lag, dt)
    else:
        K = lagged_stiffness(Y, lag, dt)
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    strength, angle = [], []
    for a, b in pairs:
        blk = K[2 * a:2 * a + 2, 2 * b:2 * b + 2]
        _, V = np.linalg.eigh(-0.5 * (blk + blk.T))
        strength.append(float(np.linalg.svd(blk, compute_uv=False)[0]))
        angle.append(float(np.arctan2(V[1, -1], V[0, -1])))
    lab = [pr in set(springs) for pr in pairs]
    top = sorted(pairs[j] for j in np.argsort(strength)[::-1][:len(springs)])
    ax = sheaf.axes(P, pairs)
    err = np.degrees(np.abs((np.array(angle) - np.arctan2(ax[:, 1], ax[:, 0]) + np.pi / 2) % np.pi - np.pi / 2))
    return {"auroc": metrics.auroc(strength, lab), "exact": top == sorted(springs),
            "angle_deg": float(np.median(err[np.array(lab)]))}


def seek_run(Phi, Gam, x0, jolts, noise, p, prng, dt, pushed_coords, rule, crng=None):
    """One run whose pushes drive one mode at a time, the mode chosen as it goes by `rule` (see the module's
    description; "resonant" draws it with `crng`). Returns the readings (1, T, 2n) and the pushes (1, T, m)."""
    n = x0.shape[1] // 4
    T, lag, m = p["steps"], p["lag"], Gam.shape[1]
    pos, vel = rs.position_index(n), rs.rate_index(n)
    power = p["push"] ** 2 * m                                             # random pushes' mean squared push per tick
    X = x0.copy()
    Y, U = np.zeros((1, T, 2 * n)), np.zeros((1, T, m))
    plan = None
    for t in range(T):
        Y[0, t] = X[0, pos] + noise[0, t]
        if t < p["seek_after"]:
            u = prng.normal(0.0, p["push"], m)
        else:
            if plan is None or (t - p["seek_after"]) % p["every"] == 0:
                M, _, _ = lagged(Y[:, :t], lag, U[:, :t])
                K = stiffness(M, lag, dt)
                w2, V = np.linalg.eigh(K)
                S = Y[0, :t].T @ Y[0, :t]                                   # the readings' scatter so far
                push = np.linalg.norm(V[pushed_coords], axis=0) ** 2        # how much the pushes move each mode
                gain = push / np.maximum(w2, 1e-9)                          # what a resonant push adds along it
                if rule == "least_seen":
                    e = np.linalg.eigh(S)[1][:, 0]                          # the direction seen least
                    kbest = int(np.argmax((V.T @ e) ** 2 * push))           # the mode moving most along it
                elif rule == "wynn":                                        # the variance function, times the gain
                    kbest = int(np.argmax(np.einsum("ik,ij,jk->k", V, np.linalg.inv(S), V) * gain))
                else:                                                       # a mode drawn in proportion to the gain
                    kbest = int(crng.choice(len(gain), p=gain / gain.sum()))
                d = V[pushed_coords, kbest]
                plan = (np.sqrt(max(w2[kbest], 0.0)), d / np.linalg.norm(d))
            omega, d = plan
            u = np.sqrt(2 * power) * d * np.cos(omega * t * dt)
        U[0, t] = u
        X = X @ Phi.T + u[None, :] @ Gam.T
        X[:, vel] += jolts[:, t]
    return Y, U


def setting(cfg, seed, k, q):
    p = cfg["s7d"]
    w = config.world_from(cfg)
    n, T = p["n"], p["steps"]
    sigma = p["noise"] * p["amplitude"]
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    pushed = sorted(int(v) for v in np.random.default_rng([seed, k, 300]).choice(n, p["pushed"], replace=False))
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, pushed)
    pushed_coords = [2 * v + i for v in pushed for i in range(2)]
    i = p["r1_levels"].index(q)
    rows = []
    for r in range(p["runs"]):
        rng = np.random.default_rng([seed, k, i, 800, r])
        x0 = sphere.initial_states(n, 1, p["amplitude"], rng, w.omega0)
        jolts, noise = rng.normal(0.0, np.sqrt(q), (1, T, 2 * n)), rng.normal(0.0, sigma, (1, T, 2 * n))
        res = {}
        for cond in CONDITIONS:
            if cond in ("resonant", "seek"):
                Y, U = seek_run(Phi, Gam, x0, jolts, noise, p, np.random.default_rng([seed, k, i, 801, r]), w.dt,
                                pushed_coords, p["rule"] if cond == "seek" else "resonant",
                                np.random.default_rng([seed, k, i, 802, r]))
            else:
                Ucmd = np.zeros((1, T, Gam.shape[1]))
                if cond == "random":                                    # the same draws seek starts with
                    Ucmd = np.random.default_rng([seed, k, i, 801, r]).normal(0.0, p["push"], (1, T, Gam.shape[1]))
                X = x0.copy()
                Y = np.zeros((1, T, 2 * n))
                for t in range(T):
                    Y[0, t] = X[0, rs.position_index(n)] + noise[0, t]
                    X = X @ Phi.T + Ucmd[:, t] @ Gam.T
                    X[:, rs.rate_index(n)] += jolts[:, t]
                U = Ucmd
            res[cond] = {**score(Y, U, p["lag"], w.dt, P, springs, cond != "quiet"),
                         "swing": float((Y ** 2).mean()), "push_power": float((U ** 2).sum(-1).mean()),
                         "seen_least": float(np.linalg.eigvalsh(Y[0].T @ Y[0] / T)[0] / sigma ** 2)}
        rows.append({"layout": k, "q": q, "run": r, "pushed": pushed, "springs": springs, "conditions": res})
        print(f"layout {k} q {q:g} run {r}: " + " | ".join(
            f"{c} AUROC {v['auroc']:.3f}{' exact' if v['exact'] else ''} angle {v['angle_deg']:.3f} seen "
            f"{v['seen_least']:.1f} power {v['push_power']:.4f}" for c, v in res.items()), flush=True)
    return rows


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s7d"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows += finished((k, q), lambda k=k, q=q: (setting(cfg, seed, k, q), {}))[0]
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {c: {"exact": int(sum(r["conditions"][c]["exact"] for r in sel)),
                               "auroc": float(np.median([r["conditions"][c]["auroc"] for r in sel])),
                               "angle_deg": float(np.median([r["conditions"][c]["angle_deg"] for r in sel])),
                               "swing": float(np.median([r["conditions"][c]["swing"] for r in sel])),
                               "seen_least": float(np.median([r["conditions"][c]["seen_least"] for r in sel]))}
                           for c in CONDITIONS}
    return {"rows": rows, "summary": summary}, {}


if __name__ == "__main__":
    main("s7d", run)
