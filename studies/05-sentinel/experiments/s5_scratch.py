"""S5: from scratch. How many bodies, which channels belong to which, and which are joined? On S0's world, layouts and
runs (the same named random streams).

The graph is given the twelve tilt channels in an order drawn per layout and nothing else: not which channels are one
body, not which direction of the world each reads, not which bodies are joined. It has a pool of slots, each a vertex
of the usual kind (two directions, the family's readout), more than it needs (`slots`). Every body is sensed in both
directions here, so the number of bodies follows from the grouping; how many hidden bodies to recruit idle slots for
is S6's question.

The start is one time-symmetric fit of every channel at once (S1's addendum, `s1_springs.lagged_stiffness`): in this
world x(t + L) + x(t - L) = 2 cos(sqrt(K) L dt) x(t), so the fit gives the stiffnesses K between channels, and K's
shape says the rest.

  directions  Every spring stretches along its axis, so a shift of every body by the same amount stretches nothing:
              the channels that read one direction of the world, taken together, are a motion K leaves at the lone
              pendulum's frequency. The split of the channels into two halves whose difference K moves least
              (K's smallest eigenvalue taken off) gives the two directions.
  bodies      A spring's pull between two bodies is one 2 x 2 block of K of rank one (along its axis); between bodies
              that are not joined, zero. Paired the wrong way, a body's two channels mix two bodies' pulls and the
              blocks are not rank one. The pairing of the two halves whose blocks are closest to rank one (the sum of
              their second singular values squared) gives the bodies; pairings within a factor `pairing_margin` of the
              best are kept as candidates (at most `candidates`).
  slots       Each body's two channels fill one slot, one direction to each of its two coordinates; the other slots
              stay idle.
  springs     The same K's blocks between slots rank the pairs (S1's addendum), and S1's selection keeps the top k,
              k chosen by the learner's energy. Among candidate pairings the energy chooses too.
  learning    The graph on the slots and pairs kept is learned as S0 learns.

Scores: the pairing against the bodies (up to the slots' order), slots used, the pairs kept against the springs, and
the learned graph's excess over the exact Kalman filter against the graph told the bodies and springs (`known`).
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
from s1_springs import graph_on, lagged_stiffness

from nsp import config, metrics, sheaf
from nsp import pgraph as pg
from nsp import reservoir as rs


def directions(K: np.ndarray):
    """The split of the channels into two equal halves whose difference K moves least, K's smallest eigenvalue taken
    off. Returns (half a, half b, the best split's residual, the runner-up's)."""
    c = len(K)
    C = K - np.linalg.eigvalsh(K).min() * np.eye(c)
    scored = []
    for rest in itertools.combinations(range(1, c), c // 2 - 1):
        v = -np.ones(c)
        v[[0, *rest]] = 1.0
        scored.append((float(np.linalg.norm(C @ v) / np.linalg.norm(v)), (0, *rest)))
    scored.sort()
    a = list(scored[0][1])
    return a, [j for j in range(c) if j not in a], scored[0][0], scored[1][0]


def pairings(K: np.ndarray, a, b):
    """Every pairing of half a's channels with half b's, scored by how far the 2 x 2 blocks between bodies are from
    rank one (their second singular values squared, summed), best first: [(score, [(a_j, b_j), ...])]."""
    C = K - np.linalg.eigvalsh(K).min() * np.eye(len(K))
    out = []
    for perm in itertools.permutations(b):
        bodies = list(zip(a, perm))
        score = 0.0
        for u, v in itertools.combinations(bodies, 2):
            score += np.linalg.svd(C[np.ix_(u, v)], compute_uv=False)[-1] ** 2
        out.append((float(score), bodies))
    out.sort(key=lambda z: z[0])
    return out


def slot_stiffness(K: np.ndarray, bodies):
    """K in the slots' order: slot j holds bodies[j] = (channel of direction a, channel of direction b)."""
    idx = [ch for body in bodies for ch in body]
    return K[np.ix_(idx, idx)]


def ranking_from(Ks: np.ndarray, pairs):
    """S1's addendum's strengths and angles, from K in the slots' order."""
    strength, angle = [], []
    for a, b in pairs:
        blk = Ks[2 * a:2 * a + 2, 2 * b:2 * b + 2]
        _, V = np.linalg.eigh(-0.5 * (blk + blk.T))
        strength.append(float(np.linalg.svd(blk, compute_uv=False)[0]))
        angle.append(float(np.arctan2(V[1, -1], V[0, -1])))
    return np.array(strength), np.array(angle)


def setting(cfg, seed, k, q):
    p = cfg["s5"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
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
    perm = np.random.default_rng([seed, k, 500]).permutation(2 * n)        # channel j reads tilt perm[j] = 2 body + dir
    Ych = np.concatenate([Ytr, Yte]).reshape(ntr + p["test_runs"], T, 2 * n)[:, :, perm]
    clean_next = Xte[:, b + 1:][..., rs.position_index(n)].reshape(Yte[:, b + 1:].shape)
    _, xpred, _ = rs.kalman_exact(Phi, q, sigma**2, P0, Yte.reshape(Yte.shape[:2] + (-1,)))
    exact = float(((xpred[:, b:-1].reshape(clean_next.shape) - clean_next) ** 2).mean() / sigma**2)
    clean_ch = clean_next.reshape(clean_next.shape[:2] + (2 * n,))[:, :, perm]               # (runs, T', channels)
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ych[train_all], axis=1) * p["ring_scale"],
                                p["ring_decay"])
    tank_mus = tuple(tank.mus) + (0j,)
    start_mu, tried = READOUTS["default"]
    allpairs = [(u, v) for u in range(n) for v in range(u + 1, n)]

    def slot_runs(bodies):
        """The readings in the slots' order, (runs, slots, 2, T); and the clean next tilts likewise."""
        idx = [ch for body in bodies for ch in body]
        Ys = torch.from_numpy(Ych[:, :, idx].reshape(len(Ych), T, len(bodies), 2).transpose(0, 2, 3, 1).copy())
        cs = torch.from_numpy(clean_ch[:, :, idx].reshape(len(clean_ch), -1, len(bodies), 2).transpose(0, 2, 3, 1)
                              .copy())
        return Ys, cs

    def over(yhat, clean):
        return float(((yhat[test][..., b:-1] - clean) ** 2).mean() / sigma**2) / exact

    def learned(Ys, clean, pairs):
        t0 = time.time()
        g = start(graph_on(p, n, T, pairs, tank_mus, start_mu), Ys[train_all], fit, b)
        learn(p, g, Ys[train_all], fit, val, folds, b, tried)
        finish(g, Ys[train_all], fit, val, b, tried)
        with torch.no_grad():
            return over(g.forward(Ys, train_all, b)["yhat"], clean), time.time() - t0

    def keep(Ys, order, angles):
        """S1's selection: for k = 0 .. 15 the top k pairs at the ranking's angles, readouts re-solved, scored by the
        learner's energy. Returns the best k and every k's energy."""
        scores = []
        for kk in range(len(order) + 1):
            g = graph_on(p, n, T, [allpairs[j] for j in order[:kk]], tank_mus, start_mu)
            if g.spec is not None:
                g.params = pg.at_angles(g.params, torch.as_tensor(np.asarray(angles)[order[:kk]]))
            obj = energy_of(p, g, Ys[train_all], fit, val, folds, b)
            choose_ridge(p, g, Ys[train_all], fit, val, folds, b, pg.RIDGES, tried)
            with torch.no_grad():
                scores.append(float(obj(g.params)))
        return int(np.argmin(scores)), scores

    # the graph told everything: the bodies in their own order, the springs
    truth = [(int(np.flatnonzero(perm == 2 * v)[0]), int(np.flatnonzero(perm == 2 * v + 1)[0])) for v in range(n)]
    Yk, ck = slot_runs(truth)
    known, known_s = learned(Yk, ck, springs)

    # the start: one time-symmetric fit of every channel
    t0 = time.time()
    K = lagged_stiffness(Ych[fit], p["lag"], w.dt)
    half_a, half_b, res_best, res_next = directions(K)
    scored = pairings(K, half_a, half_b)
    cands = [c for c in scored[:p["candidates"]] if c[0] <= p["pairing_margin"] * max(scored[0][0], 1e-300)]
    start_seconds = time.time() - t0
    true_bodies = sorted(tuple(sorted(body)) for body in truth)
    tried_pairings = []
    for score, bodies in cands:
        Ys, _ = slot_runs(bodies)
        strength, angle = ranking_from(slot_stiffness(K, bodies), allpairs)
        order = np.argsort(-strength, kind="stable")
        kbest, energies = keep(Ys, order, angle)
        tried_pairings.append({"bodies": bodies, "score": score, "k": kbest, "energy": energies[kbest],
                               "energies": energies, "order": order, "strength": strength, "angle": angle,
                               "right": sorted(tuple(sorted(body)) for body in bodies) == true_bodies})
    chosen = min(tried_pairings, key=lambda c: c["energy"])
    bodies = chosen["bodies"]
    kept = sorted(allpairs[j] for j in chosen["order"][:chosen["k"]])
    Ys, cs = slot_runs(bodies)
    final, final_s = learned(Ys, cs, kept)

    # the slots against the bodies: slot j is the body whose channels it holds (if they are one body's)
    body_of = {}
    for j, body in enumerate(bodies):
        owners = {int(perm[ch]) // 2 for ch in body}
        body_of[j] = owners.pop() if len(owners) == 1 else None
    found = [tuple(sorted((body_of[a], body_of[c]))) for a, c in kept if body_of[a] is not None and body_of[c] is not None]
    right_dirs = {int(perm[ch]) % 2 for ch in half_a}
    row = {"layout": k, "q": q, "springs": springs, "perm": perm.tolist(), "exact_clean": exact,
           "directions": {"right": len(right_dirs) == 1, "residual": res_best, "runner_up": res_next},
           "pairing": {"right": chosen["right"], "candidates": len(cands), "scores": [c[0] for c in scored[:3]],
                       "energies": [c["energy"] for c in tried_pairings],
                       "right_among_candidates": any(c["right"] for c in tried_pairings)},
           "slots": {"pool": p["slots"], "used": len(bodies)},
           "springs_found": {"k": chosen["k"], "kept": [list(pr) for pr in kept],
                             "true_kept": sum(pr in set(springs) for pr in found),
                             "false_kept": len(kept) - sum(pr in set(springs) for pr in found),
                             "exact_graph": sorted(found) == sorted(springs) and len(found) == len(kept),
                             "energies": chosen["energies"]},
           "over_exact": final, "known_over_exact": known,
           "ratio_to_known": (final - 1) / (known - 1),
           "seconds": {"start": start_seconds, "known": known_s, "final": final_s}}
    if chosen["right"]:
        labels = [tuple(sorted((body_of[a], body_of[c]))) in set(springs) for a, c in allpairs]
        row["springs_found"]["auroc"] = metrics.auroc(list(chosen["strength"]), labels)
    print(f"layout {k} q {q:g}: directions {'right' if row['directions']['right'] else 'WRONG'}, pairing "
          f"{'right' if chosen['right'] else 'WRONG'} ({len(cands)} candidate(s)), kept {row['springs_found']['true_kept']}"
          f"+{row['springs_found']['false_kept']} of {len(springs)}; excess {100 * (final - 1):.3f}% against "
          f"{100 * (known - 1):.3f}% told everything", flush=True)
    return row, {}


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s5"]
    rows = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            rows.append(finished((k, q), lambda k=k, q=q: setting(cfg, seed, k, q))[0])
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q]
        summary[str(q)] = {"directions_right": int(sum(r["directions"]["right"] for r in sel)),
                           "pairing_right": int(sum(r["pairing"]["right"] for r in sel)),
                           "exact_graphs": int(sum(r["springs_found"]["exact_graph"] for r in sel)),
                           "ratio_to_known": float(np.median([r["ratio_to_known"] for r in sel])),
                           "known": float(np.median([r["known_over_exact"] for r in sel]))}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, {}


if __name__ == "__main__":
    main("s5", run)
