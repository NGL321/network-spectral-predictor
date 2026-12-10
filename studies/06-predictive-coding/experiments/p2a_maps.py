"""P2a: today's restriction maps learned locally and online. With every body sensed and clamped (P0's graph), can each
spring's axis be learned one tick at a time, from the errors near it, while the shared readout learns too; and does it
land where S0's batch learner (Adam over twenty runs, the energy cross-fitted) did?

The graph is P0's (split vertices, two hops, R1w's ringing tank, a linear readout shared by every copy). Each copy q
(one body's tilt in one direction) runs a fixed tank on three inputs, its reading, the first hop (K x now) and the
second (K^2 x a tick late); K is a sum over the springs of v v^T, v = [n, -n] / sqrt 2 at the spring's two bodies, with
n = (cos th, sin th): one free number per spring, its axis (S0's parametrization; K is P0's at the true axes).

Per tick, after the senses arrive (the 20 training runs streamed in parallel; ticks after the burn):
  error     e_q(t) = x_q(t) - r . z_q(t-1) - r0
  readout   recursive least squares in information form, forgetting lam_r (the fast rung: about half a pass)
  traces    g_qe(t) = d z_q(t) / d th_e, run forward through the same fixed tank, driven by (dK/dth_e) x and
            (d K^2/dth_e) x late (real-time recurrent learning, Williams and Zipser 1989; exact while the angles hold
            still, and local: nonzero only at the spring's two bodies and their neighbours)
  angles    psi_qe = r . g_qe(t-1), how th_e moved the prediction of x_q(t). Each spring keeps its own curvature,
            H_e <- lam_th H_e + sum psi^2, and steps th_e += sum(e psi) / H_e (`gn`: a recursive Gauss-Newton step on
            its own diagonal, Ljung and Soderstrom's recursive prediction-error method made local; the curvature
            remembered over about one pass, slower than the readout: two timescales, Borkar 1997); or th_e += eta
            mean(e psi) (`grad`: the plain gradient, predictive coding's default; eta set on development seed 99)
The first pass is the readout's alone (the fast rung first), while each spring fills its curvature memory, so that its
first step is taken on a full pass of curvature rather than a few ticks'.

Starts: `s0`, S0's own start (the closed-form joint fit `granger_init`, recomputed exactly as S0 made it); `far`, every
axis 20 to 40 degrees off at random signs (a stream of its own).

Scored on the 10 test runs after the burn, every `every` passes: each spring's angle from its true axis; the one-tick
error on the clean next tilt over the exact filter's, with the readout re-solved in closed form on the 20 training runs
at the current angles (the angles' quality: S0's and P0's readout) and with the online readout as it stands. References
in the same pipeline: the true axes (told), S0's start, and S0's learned angles (`crossfit`, from S0's results).
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from common import STUDY, finished, main
from g1_memory import data, tank_reference
from g4_readout import READOUTS
from p0_readouts import ridge, score_one, tank_params, with_one, world

from nsp import config, sheaf
from nsp import pgraph as pg

D = 2
SENTINEL = STUDY.parent / "05-sentinel"


# --------------------------------------------------------------------------------------------------- the maps

def geometry(lg, n):
    """The springs (a, b), a < b, in the order of lg.K's blocks, and each one's true axis (radians)."""
    sp, th = [], []
    for a in range(n):
        for b in range(a + 1, n):
            B = lg.K[a * D:(a + 1) * D, b * D:(b + 1) * D]
            if np.abs(B).max() > 1e-12:
                _, V = np.linalg.eigh(-(B + B.T) / 2)
                sp.append((a, b))
                th.append(float(np.arctan2(V[1, -1], V[0, -1])))
    return sp, np.array(th)


def build_K(sp, th, n):
    """K at the angles `th`, and its derivative along each angle: (Q, Q), (E, Q, Q)."""
    Q = n * D
    K = np.zeros((Q, Q))
    dK = np.zeros((len(sp), Q, Q))
    for e, (a, b) in enumerate(sp):
        c, s = np.cos(th[e]), np.sin(th[e])
        v = np.array([c, s, -c, -s]) / np.sqrt(2)
        dv = np.array([-s, c, s, -c]) / np.sqrt(2)
        idx = np.r_[a * D:(a + 1) * D, b * D:(b + 1) * D]
        K[np.ix_(idx, idx)] += np.outer(v, v)
        dK[e][np.ix_(idx, idx)] += np.outer(dv, v) + np.outer(v, dv)
    return K, dK


def support(sp, n):
    """The copies each spring's trace may reach: its two bodies and their neighbours. (E, Q) booleans."""
    nb = {i: {i} for i in range(n)}
    for a, b in sp:
        nb[a].add(b)
        nb[b].add(a)
    out = np.zeros((len(sp), n * D), bool)
    for e, (a, b) in enumerate(sp):
        for v in nb[a] | nb[b]:
            out[e, v * D:(v + 1) * D] = True
    return out


def degrees_off(th, true):
    return np.degrees(pg.wrap(np.asarray(th) - np.asarray(true)))


# --------------------------------------------------------------------------------------------------- S0's angles

def s0_setting(seed, k, q):
    """S0's configuration section and the random-stream index of level q."""
    cfg = config.load(SENTINEL / "configs" / "s0.toml")
    return cfg, cfg["s0"], cfg["s0"]["r1_levels"].index(q)


def s0_start(seed, k, q, sp):
    """S0's start, the closed-form joint fit (`granger_init`), recomputed exactly as S0 made it; in the order of sp."""
    cfg, p, i = s0_setting(seed, k, q)
    w = config.world_from(cfg)
    b, n, T, ntr = p["burn"], p["n"], p["steps"], p["train_runs"]
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    _, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    Yt = torch.from_numpy(Ytr.transpose(0, 2, 3, 1).copy())
    spec = pg.Spec.build(n, springs, "diff", 2, p["r"], 0)
    grng = np.random.default_rng([seed, k, i, 100 + p["g1_variants"].index("tied")])
    g0 = pg.Graph.make(spec, n, 2, T, grng, p["reservoir"], tuple(mus) + (0j,), share=p["share"], split=p["split"],
                       hops=2, send="now", mu=READOUTS["default"][0])
    g0.lam = 1e-8
    th = pg.angles(pg.granger_init(g0, Yt, slice(0, ntr - p["val_runs"]), b, grng)).numpy()
    ends = [tuple(sorted(map(int, e))) for e in spec.ends]
    return np.array([th[ends.index(e)] for e in sp])


def s0_learned(seed, k, q, sp, true, arm="crossfit"):
    """S0's learned angles (its signed errors, from its results, added to the true axes) and its own score; None for a
    seed S0 did not run (development seeds)."""
    path = SENTINEL / "results" / "s0" / f"seed-{seed}" / "metrics.json"
    if not path.exists():
        return None, None
    m = json.loads(path.read_text())
    row = next(r for r in m["rows"] if int(r["layout"]) == k and float(r["q"]) == float(q))
    off = dict(zip((tuple(sorted(e)) for e in row["springs"]), row["arms"][arm]["angle_deg"]))
    return true + np.radians([off[e] for e in sp]), row["arms"][arm]


# --------------------------------------------------------------------------------------------------- one pass

def run_pass(X, sp, th, n, W, u, learn=None, state=None, after=0):
    """One pass through runs X (runs, T, Q), every run in parallel, one tick at a time. With `learn` (the rule's
    settings) the readout and the angles learn on ticks after `after`; `state` carries the readout's and the curvature's
    accumulators between passes. Returns (angles, tank states (runs, T, Q, 3N), the traces at the end)."""
    runs, T, Q = X.shape
    N = W.shape[0]
    z = np.zeros((runs, Q, 3, N))
    g = np.zeros((runs, len(sp), Q, 2, N))
    prev = np.zeros((runs, Q))
    Z = np.empty((runs, T, Q, 3 * N))
    th = np.array(th, float)
    K, dK = build_K(sp, th, n)
    for t in range(T):
        x = X[:, t]
        if learn is not None and t > after:
            F = np.concatenate([z.reshape(runs, Q, 3 * N), np.ones((runs, Q, 1))], -1)   # made x(t)'s prediction
            r = state["r"]
            eps = x - F @ r
            psi = np.einsum("reqcn,cn->req", g, r[:-1].reshape(3, N)[1:])              # d xhat_q(t) / d th_e
            if learn["rule"] == "gn":                     # the curvature fills while the readout learns alone too
                state["H"] = learn["lam_th"] * state["H"] + np.einsum("req,req->e", psi, psi)
            if not state["frozen"]:
                step = np.einsum("rq,req->e", eps, psi)
                if learn["rule"] == "gn":
                    th = th + step / state["H"]
                else:
                    th = th + learn["eta"] * step / (runs * Q)
                K, dK = build_K(sp, th, n)
            Fm = F.reshape(-1, F.shape[-1])
            state["A"] = learn["lam_r"] * state["A"] + Fm.T @ Fm
            state["c"] = learn["lam_r"] * state["c"] + Fm.T @ x.reshape(-1)
            A = state["A"]
            state["r"] = np.linalg.solve(A + state["ridge"] * np.trace(A) / len(A) * np.eye(len(A)), state["c"])
        z = z @ W.T + np.stack([x, x @ K.T, prev @ (K @ K).T], -1)[..., None] * u
        d1 = np.einsum("eij,rj->rei", dK, x)
        d2 = np.einsum("eij,rj->rei", np.einsum("eij,jk->eik", dK, K) + np.einsum("ij,ejk->eik", K, dK), prev)
        g = g @ W.T + np.stack([d1, d2], -1)[..., None] * u
        prev = x
        Z[:, t] = z.reshape(runs, Q, 3 * N)
    return th, Z, g


def evaluate(S, sp, th, n, W, u, r_online=None):
    """One tick over the exact filter's on the test runs at angles `th`: the readout re-solved in closed form on the 20
    training runs (P0's ridge), and the online readout as it stands (if given)."""
    X, b, ntr = S["X"], S["b"], S["ntr"]
    _, Ztr, _ = run_pass(X[:ntr], sp, th, n, W, u)
    _, Zte, _ = run_pass(X[ntr:], sp, th, n, W, u)
    F = with_one(Ztr)
    r = ridge(F[:, b:-1].reshape(-1, F.shape[-1]), X[:ntr, b + 1:].reshape(-1), S["lam"])
    closed = score_one(S, with_one(Zte) @ r)[0]
    return closed, (score_one(S, with_one(Zte) @ r_online)[0] if r_online is not None else None)


def learn_arm(S, sp, true, th0, n, W, u, arm, every):
    """One arm: `passes` passes through the training runs, scored every `every` passes."""
    X, ntr, b = S["X"], S["ntr"], S["b"]
    F = 3 * W.shape[0] + 1
    state = {"r": np.zeros(F), "A": np.zeros((F, F)), "c": np.zeros(F), "H": np.full(len(sp), 1e-9),
             "ridge": S["lam"], "frozen": True}
    th, t0 = np.array(th0, float), time.time()
    off0 = degrees_off(th, true)
    curve = [{"pass": 0, "median_deg": float(np.median(np.abs(off0))), "max_deg": float(np.abs(off0).max()),
              "closed": evaluate(S, sp, th, n, W, u)[0], "online": None, "angle_deg": off0.tolist()}]
    near, leak = support(sp, n), 0.0
    for k in range(1, arm["passes"] + 1):
        state["frozen"] = k <= arm["readout_first"]
        th, _, g = run_pass(X[:ntr], sp, th, n, W, u, arm, state, b)
        # the traces' reach: exactly zero beyond each spring's two bodies and their neighbours
        leak = max(leak, max(float(np.abs(g[:, e][:, ~near[e]]).max(initial=0.0)) for e in range(len(sp))))
        if k % every == 0 or k == arm["passes"]:
            closed, online = evaluate(S, sp, th, n, W, u, state["r"])
            off = degrees_off(th, true)
            curve.append({"pass": k, "median_deg": float(np.median(np.abs(off))), "max_deg": float(np.abs(off).max()),
                          "closed": closed, "online": online, "angle_deg": off.tolist()})
    return {"curve": curve, "angle_deg": degrees_off(th, true).tolist(), "trace_leak": leak,
            "seconds": time.time() - t0, "start_deg": degrees_off(th0, true).tolist()}


# --------------------------------------------------------------------------------------------------- one setting

def setting(cfg, seed, k, q):
    p = cfg["p2a"]
    t0 = time.time()
    S = world({**cfg, "p0": p}, seed, k, q)
    lg, n = S["lg"], S["Q"] // D
    sp, true = geometry(lg, n)
    K0, _ = build_K(sp, true, n)
    assert np.allclose(K0, lg.K, atol=1e-12), "K at the true axes differs from P0's"
    W, u = tank_params(lg)
    i = p["r1_levels"].index(q)
    starts = {"s0": s0_start(seed, k, q, sp)}
    frng = np.random.default_rng([seed, k, i, p["far_stream"]])
    lo, hi = p["far_deg"]
    starts["far"] = true + np.radians(frng.uniform(lo, hi, len(sp))) * frng.choice([-1.0, 1.0], len(sp))
    th_s0, s0_own = s0_learned(seed, k, q, sp, true)
    th_adam, adam_own = s0_learned(seed, k, q, sp, true, "adam")
    row = {"layout": k, "q": q, "springs": [list(e) for e in sp],
           "told": evaluate(S, sp, true, n, W, u)[0],
           "start_s0": {"closed": evaluate(S, sp, starts["s0"], n, W, u)[0],
                        "angle_deg": degrees_off(starts["s0"], true).tolist()},
           "s0_crossfit": None if th_s0 is None else {
               "closed": evaluate(S, sp, th_s0, n, W, u)[0], "angle_deg": degrees_off(th_s0, true).tolist(),
               "own_over_exact": s0_own["over_exact"]},
           "s0_adam": None if th_adam is None else {
               "closed": evaluate(S, sp, th_adam, n, W, u)[0], "angle_deg": degrees_off(th_adam, true).tolist(),
               "own_over_exact": adam_own["over_exact"]},
           "arms": {}}
    for arm in p["arms"]:
        if q not in arm["levels"]:
            continue
        rec = learn_arm(S, sp, true, starts[arm["start"]], n, W, u, arm, p["every"])
        row["arms"][arm["name"]] = rec
        last = rec["curve"][-1]
        print(f"  layout {k} q {q:g} {arm['name']}: " + " ".join(
            f"{c['median_deg']:.3f}/{c['max_deg']:.3f}" for c in rec["curve"]) + f"; closed {last['closed']:.4f}, "
            f"online {last['online']:.4f} ({rec['seconds']:.0f} s)", flush=True)
    row["seconds"] = time.time() - t0
    s0c = row["s0_crossfit"]
    print(f"layout {k} q {q:g}: told {row['told']:.4f}; S0 start {row['start_s0']['closed']:.4f}; S0 crossfit "
          + (f"{s0c['closed']:.4f}; " if s0c else "-; ") + "; ".join(
              f"{a} {d['curve'][-1]['closed']:.4f}" for a, d in row["arms"].items()) + f" ({row['seconds']:.0f} s)",
          flush=True)
    return row


def run(cfg: dict, seed: int):
    torch.set_num_threads(1)
    p = cfg["p2a"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            row, _ = finished((k, f"{q:g}"), lambda k=k, q=q: (setting(cfg, seed, k, float(q)), {}))
            rows.append(row)
    return {"rows": rows}, {}


if __name__ == "__main__":
    main("p2a", run)
