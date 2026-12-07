"""S8: the sentinel. All of it, in a new world, against the test registered before Part 3 ran (PLAN.md).

The new world has this world's physics (six pendulums on eight springs, two of them pushed) on layouts no stage has
used (seeds 6, 7 and 8). The band is narrow: one body is never sensed (drawn per layout among those not pushed); the
others' tilts arrive in an order drawn per layout; the graph knows its own pushes (four channels, an efference copy)
but not which body or direction each moves. Nothing else is told: not the bodies, not how many are hidden, not the
springs, not where the actuators act.

From scratch (S6's reading, with the pushes):
  count        the time-symmetric fit over the sensed channels with the window's pushes as regressors (exact again
               in a pushed world); what it cannot explain counts the hidden bodies
  completion   the hidden body's channels from that residual, chosen so the completed stiffness is symmetric
  structure    the directions, the hidden body's frame, the bodies and the springs from the completed stiffness (S5,
               S6); each actuator's body and direction from the completed fit's push coefficients on the sensed
               channels (a push moves its own body along its own direction first; the pushed bodies are sensed)
  learning     the graph on those slots, pairs and actuators, learned through its own filter as S2b learns, reading
               its commands; the hidden vertex inferred tick by tick
Against the registered test:
  1. prediction  the sensed channels' one-step error through the graph's own filter, over the exact Kalman filter
                 given the same band and the pushes; against the same procedure told the structure (the bodies, the
                 hidden body's place, the springs, the actuators): its excess within `criteria.prediction` times
  2. goals       S7's episodes (both goals, the gentle push cost), planned with the graph's own model and filter,
                 against LQG given the same band: keeping at least `criteria.goals_share` of LQG's gain over doing
                 nothing (the share of its gain; the cost ratio to LQG beside it)
  3. transfer    the seed's next layout (cyclically) learned from its first m runs, with this layout's readout and
                 tanks carried over (angles then learned through the filter), against from scratch on the same runs:
                 the fewest runs each needs to come within `reach` times the scratch graph's excess on all its runs;
                 the carried readout should need at most `criteria.transfer` of what scratch needs
"""

import itertools
import os
import time

import numpy as np
import torch
from common import finished, main
from learner import choose_ridge, energy_of, finish, learn
from s3_pushes import pushed_data
from s5_scratch import pairings, ranking_from
from s6_narrow import (
    complete,
    directions_completed,
    hidden_count,
    lagged,
    slot_runs,
    stiffness,
    turn_hidden,
)
from s7_goals import cost, simulate, true_controller

from nsp import config, sheaf, sphere
from nsp import control as ct
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs


def directions_stretch(C: np.ndarray, c: int):
    """S8r's directions (registered 7 Dec): the balanced +-1 pattern v on the c sensed channels whose shift stretches
    least, the hidden channels h free: min over h of |C [v; h]| / |v|. The true pattern stretches nothing in the true
    coupling, so its score is at most the estimate's error; a wrong one pays for each stiff direction it leans into.
    S5's reading (`directions_completed`) instead cuts at the four least-stiff motions and fails where a fifth is
    nearly as soft (S8). Returns (half a, half b, the score, the runner-up's)."""
    A = C[:, c:]
    scored = []
    for rest in itertools.combinations(range(1, c), c // 2 - 1):
        v = -np.ones(c)
        v[[0, *rest]] = 1.0
        b = C[:, :c] @ v
        r = b + A @ np.linalg.lstsq(A, -b, rcond=None)[0]
        scored.append((float(np.linalg.norm(r) / np.linalg.norm(v)), (0, *rest)))
    scored.sort()
    a = list(scored[0][1])
    return a, [j for j in range(c) if j not in a], scored[0][0], scored[1][0]


def residual(Y, U, M, H, lag):
    """The time-symmetric fit's residual with fixed maps (M, H) on runs Y (runs, T, c), pushes U (runs, T, m)."""
    T = Y.shape[1]
    R = (Y[:, 2 * lag:] + Y[:, :-2 * lag]) - Y[:, lag:-lag] @ M.T
    for j in range(-lag, lag):
        R = R - U[:, lag + j:T - lag + j] @ H[j + lag].T
    return R


def graph_cmd(p, ns, T, pairs, tank_mus, mu):
    """G4's graph on the given pairs, reading its commands."""
    spec = pg.Spec.build(ns, pairs, "diff", 2, p["r"], 0) if pairs else None
    return pg.Graph.make(spec, ns, 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                         split=p["split"], hops=2, send="now", mu=mu, commands=True)


def slot_commands(Uact, act_copy, ns, T):
    """The actuators' pushes as the slots' copies read them: (runs, ns, 2, T); act_copy[a] = the copy actuator a
    pushes (2 slot + coordinate)."""
    out = np.zeros((Uact.shape[0], 2 * ns, T))
    for a, cp in enumerate(act_copy):
        out[:, cp] = Uact[..., a]
    return torch.from_numpy(out.reshape(Uact.shape[0], ns, 2, T))


def read_structure(p, Ych, Uact, fit, lag, dt, told=None):
    """S6's reading with the pushes, on the runs Ych (runs, T, c) with pushes Uact (runs, T, m): the count, the
    completed runs (runs, T - 2L, c + 2h), the slots (pairs of channels; the hidden one last), each actuator's copy,
    and K in the completed channels. `told`: (bodies, actuators' copies, the two directions' channels) to use instead
    of reading them; the completion, and the hidden body's frame from the directions given, are read either way."""
    M, R, H = lagged(Ych[fit], lag, Uact[fit])
    h, rank, rel, Vt = hidden_count(R, p["rank_factor"])
    out = {"count": h, "directions": rank, "singular_over_noise": rel[:6].tolist()}
    if h != 1:
        return out
    c = Ych.shape[2]
    R_all = residual(Ych, Uact, M, H, lag)
    Yc, asym = complete(Ych, R_all, Vt, 1, lag, p["starts"], Uact)
    Uc = Uact[:, lag:-lag]
    Mc, _, Hc = lagged(Yc[fit], lag, Uc[fit])
    K = stiffness(Mc, lag, dt)
    C = K - np.linalg.eigvalsh(K).min() * np.eye(c + 2)
    read_directions = directions_stretch if p.get("directions", "span") == "stretch" else directions_completed
    ha, hb, d_res, d_next = read_directions(C, c)
    if told is not None:
        ha, hb = told[2]
    O, f_res = turn_hidden(C, c, ha, hb)
    Yc[..., c:] = Yc[..., c:] @ O.T
    G = np.eye(c + 2)
    G[c:, c:] = O
    K = G @ K @ G.T
    Hc = Hc.copy()
    Hc[:, c:] = np.einsum("ij,ljm->lim", O, Hc[:, c:])                   # the hidden channels turned alike
    if told is None:
        bodies = pairings(K[:c, :c], ha, hb)[0][1] + [(c, c + 1)]
        # each actuator's own tilt: the sensed channel its pushes move most (the completed hidden channels' push
        # coefficients are noise: the completion's error there is tens of times the sense noise)
        load = np.abs(Hc[:, :c]).sum(0)                                     # (sensed channels, actuators)
        chan_copy = {ch: 2 * j + i for j, bd in enumerate(bodies) for i, ch in enumerate(bd)}
        act_copy = [chan_copy[int(np.argmax(load[:, a]))] for a in range(Uact.shape[2])]
    else:
        bodies, act_copy = told[0], told[1]
    out.update({"Yc": Yc, "Uc": Uc, "K": K, "bodies": bodies, "act_copy": act_copy, "halves": (ha, hb),
                "asymmetry": asym, "directions_residual": [d_res, d_next], "frame_residual": f_res})
    return out


def complete_readout_cmd(g1, theta, Yt, Ut, complete_, fit, b):
    """S2b's readout on the bodies whose every edge leads to a sensed body (one hop), reading the commands."""
    g1.params = pg.at_angles(g1.params, torch.as_tensor(theta).detach())
    n = Yt.shape[1]
    with torch.no_grad():
        fv, targets, rows, _ = g1.vertices(Yt, slice(None), b, U=Ut)
        keep = torch.as_tensor(np.flatnonzero(np.repeat(np.isin(np.arange(n), complete_), 2)))
        Rv = g1.readout(fv[fit][:, keep][..., rows], targets[fit][:, keep][..., rows + 1])
        yh = torch.einsum("vfd,bvft->bvdt", Rv[:1].expand(len(keep), -1, -1), fv[:, keep])
    return ss.linear_graph(g1, Rv[:1].expand(2 * n, -1, -1)), ss.innovations(targets[:, keep], yh, b)


def through_filter_cmd(p, g, g1, Yt, Ut, copies, prior, b, theta, complete_, fit, val, folds, fixed=None):
    """S2b's learning through the graph's own filter, reading the commands: the readout solved on the complete bodies
    (or `fixed`, (r, r0), held: a readout carried from another layout), the angles moved by L-BFGS on the sensed
    copies' error through the filter, the gains recomputed between rounds; then (unless the readout is fixed) the
    hidden vertex inferred by the smoother on every training run and the graph learned on the completed runs as S0
    learns. Returns the graph (or the angles and readout) and the completed runs."""
    runs, n, _, T = Yt.shape
    X = torch.as_tensor(Yt.numpy().reshape(runs, 2 * n, T))
    Uq = torch.as_tensor(Ut.numpy().reshape(runs, 2 * n, T))
    theta = theta.clone().double()
    for _ in range(p["filter_rounds"]):
        before = theta.clone()
        if fixed is None:
            lg, prof = complete_readout_cmd(g1, theta, Yt, Ut, complete_, fit, b)
            r, r0 = torch.as_tensor(lg.R[0, :lg.C * lg.N]), torch.tensor(lg.r0, dtype=torch.float64)
        else:
            r, r0, prof = fixed
            g1.params = pg.at_angles(g1.params, theta)
            lg = ss.linear_graph(g1, torch.cat([r, r0.reshape(1)])[None, :, None].expand(2 * n, -1, -1))
        G = ss.gains(lg, copies, prof, prior, T)
        theta.requires_grad_(True)
        with torch.no_grad():
            e0 = float(ss.sensed_error(g1, theta, r, r0, X, copies, G, b, U=Uq))
        opt = torch.optim.LBFGS([theta], lr=1, max_iter=p["filter_iterations"], line_search_fn="strong_wolfe")

        def closure(G=G, e0=e0, opt=opt, r=r, r0=r0):
            opt.zero_grad()
            loss = ss.sensed_error(g1, theta, r, r0, X, copies, G, b, U=Uq) / e0      # noqa: B023 (this round)
            loss.backward()
            return loss

        opt.step(closure)
        theta = theta.detach()
        if np.degrees(np.abs(pg.wrap((theta - before).numpy()))).max() < p["settled_deg"]:
            break
    if fixed is not None:
        g1.params = pg.at_angles(g1.params, theta)
        return theta, None
    lg, prof = complete_readout_cmd(g1, theta, Yt, Ut, complete_, fit, b)
    sm = ss.smooth(lg, X.numpy(), copies, prof, prior, U=Uq.numpy())
    Yc = torch.from_numpy(sm.reshape(runs, n, 2, T))
    g.lam = 1e-8
    g.params = pg.granger_init(g, Yc, fit, b, np.random.default_rng(0), Ut)
    learn(p, g, Yc, fit, val, folds, b, None, Ut)
    finish(g, Yc, fit, val, b, None, Ut)
    return g, Yc


def learn_graph(p, st, Ych, Uact, train, fit, val, folds, b, T, tank_mus, prior, told_pairs=None):
    """The graph on a read structure: the pairs kept (S1's selection on the completed runs, or `told_pairs`), then
    learned through its own filter. Returns (graph, its training runs completed, the pairs, slot readings and
    commands for every run given)."""
    bodies, act_copy, K = st["bodies"], st["act_copy"], st["K"]
    nb = len(bodies)
    pairs = [(u, v) for u in range(nb) for v in range(u + 1, nb)]
    idx = [ch for bd in bodies for ch in bd]
    strength, angle = ranking_from(K[np.ix_(idx, idx)], pairs)
    Uslots_c = slot_commands(st["Uc"], act_copy, nb, st["Yc"].shape[1])
    if told_pairs is None:
        order_ = np.argsort(-strength, kind="stable")
        Yk = slot_runs(st["Yc"], bodies)
        scores = []
        for kk in range(len(pairs) + 1):
            g = graph_cmd(p, nb, Yk.shape[-1], [pairs[j] for j in order_[:kk]], tank_mus, float("inf"))
            if g.spec is not None:
                g.params = pg.at_angles(g.params, torch.as_tensor(angle[order_[:kk]]))
            obj = energy_of(p, g, Yk, fit, val, folds, b, Uslots_c)
            choose_ridge(p, g, Yk, fit, val, folds, b, pg.RIDGES, None, Uslots_c)
            with torch.no_grad():
                scores.append(float(obj(g.params)))
        kept = sorted(pairs[j] for j in order_[:int(np.argmin(scores))])
    else:
        kept, scores = sorted(told_pairs), []
    theta = torch.as_tensor(np.array([angle[pairs.index(e)] for e in kept]))
    Yslots = torch.zeros(len(Ych), nb, 2, T, dtype=torch.float64)           # the hidden slot is never read
    Yslots[:, :nb - 1] = slot_runs(Ych, bodies[:-1])
    Uslots = slot_commands(Uact, act_copy, nb, T)
    copies = np.ones(2 * nb, bool)
    copies[-2:] = False
    complete_ = [v for v in range(nb - 1) if not any(v in e and nb - 1 in e for e in kept)]
    # no graph to learn: no spring kept (a reading of very few runs can keep none; added 7 Dec, after S8's first
    # transfer stopped there), or no body whose every spring leads to a sensed one
    if not kept or not complete_:
        return None, None, kept, scores, Yslots, Uslots
    g1 = pg.Graph.make(pg.Spec.build(nb, kept, "diff", 2, p["r"], 0), nb, 2, T, np.random.default_rng(0),
                       p["reservoir"], tank_mus, share=p["share"], split=p["split"], hops=1, send="now",
                       mu=float("inf"), commands=True)
    g1.lam = 1e-8
    g = graph_cmd(p, nb, T, kept, tank_mus, float("inf"))
    gf, Yc = through_filter_cmd(p, g, g1, Yslots[train], Uslots[train], copies, prior, b, theta, complete_, fit, val,
                                folds)
    return gf, Yc, kept, scores, Yslots, Uslots


def predict_through(g, Yc_train, Utrain, Yslots_test, Uslots_test, copies, prior, b):
    """The graph's readout solved on its completed training runs, then its own filter on the test runs (commands
    known). Returns the predictions (runs, copies, T)."""
    with torch.no_grad():
        out = g.forward(Yc_train, slice(None), b, U=Utrain)
    lg = ss.linear_graph(g, out["Rv"])
    prof = ss.innovations(Yc_train, out["yhat"], b)
    runs, ns, _, T = Yslots_test.shape
    pred, _ = ss.kalman(lg, Yslots_test.numpy().reshape(runs, 2 * ns, T), copies, prof, prior,
                        U=Uslots_test.numpy().reshape(runs, 2 * ns, T))
    return pred, lg, prof


def setting(cfg, seed, k, q):
    p = cfg["s8"]
    w = config.world_from(cfg)
    b, sigma, n, T, lag = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"], p["lag"]
    ntr, nte = p["train_runs"], p["test_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all, test = slice(0, ntr), slice(ntr, ntr + nte)
    folds = pg.parts(ntr, p["folds"])
    world = layout_world(p, w, seed, k, q)
    P, edges, springs, pushed, hidden = world["P"], world["edges"], world["springs"], world["pushed"], world["hidden"]
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, pushed)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    C_all, Qn = rs._observe_and_jolt(4 * n, q)
    Ych, Uact, tilts, perm = world["Ych"], world["Uact"], world["tilts"], world["perm"]
    c = Ych.shape[2]
    sensed_mask = np.ones(2 * n, bool)
    sensed_mask[2 * hidden:2 * hidden + 2] = False
    prior = p["amplitude"] ** 2 + sigma**2
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Ych[train_all], axis=1) * p["ring_scale"],
                                p["ring_decay"])
    tank_mus = tuple(tank.mus) + (0j,)

    # the yardstick: the exact filter given the same band and the pushes
    Yte_w = world["Y"][test].reshape(nte, T, -1)
    Ufull = np.concatenate([world["Ucmd"][test], np.zeros((nte, 1, 4))], 1)
    _, xpart, _ = rs.kalman_partial(Phi, q, sigma**2, P0, Yte_w, sensed_mask, Gam, Ufull)
    clean = world["X"][test][:, b + 1:][..., rs.position_index(n)].reshape(nte, -1, 2 * n)
    clean_ch = clean[:, :, tilts][:, :, perm]
    err_ch = lambda pred: float(((pred[:, b:-1] - clean_ch) ** 2).mean() / sigma**2)        # pred (runs, T, c)
    exact = err_ch(xpart[:, :, tilts][:, :, perm])
    row = {"layout": k, "q": q, "springs": springs, "pushed": pushed, "hidden": hidden, "perm": perm.tolist(),
           "exact_partial": exact}
    t0 = time.time()

    # from scratch, and told the structure
    st = read_structure(p, Ych[train_all], Uact[train_all], fit, lag, w.dt)
    row["count"] = {"bodies": st["count"], "directions": st["directions"], "singular_over_noise": st["singular_over_noise"]}
    if st["count"] != 1:
        row["failed"] = f"the count says {st['count']} hidden bodies"
        print(f"layout {k}: {row['failed']}", flush=True)
        return row, {}
    owner = [tilts[perm[a]] // 2 for a, _ in st["bodies"][:-1]] + [hidden]
    true_bodies = sorted(tuple(sorted(j for j in range(c) if tilts[perm[j]] // 2 == v)) for v in range(n) if v != hidden)
    world_act = [(v, d) for v in pushed for d in range(2)]                  # actuator a pushes body v along d
    found_act = [(owner[cp // 2], cp % 2) for cp in st["act_copy"]]
    ha = st["halves"][0]
    dir_a = tilts[perm[ha[0]]] % 2                                          # the world direction slot coordinate 0 reads
    row["structure"] = {
        "directions_right": len({tilts[perm[j]] % 2 for j in ha}) == 1,
        "bodies_right": sorted(tuple(sorted(bd)) for bd in st["bodies"][:-1]) == true_bodies,
        "actuators_right": all(fv == v and (fd == d if dir_a == 0 else fd == 1 - d)
                               for (fv, fd), (v, d) in zip(found_act, world_act)),
        "asymmetry": st["asymmetry"], "frame_residual": st["frame_residual"]}
    gs, Ycs, kept, scores, Yslots, Uslots = learn_graph(p, st, Ych, Uact, train_all, fit, val, folds, b, T, tank_mus,
                                                        prior)
    found = sorted(tuple(sorted((owner[u], owner[v]))) for u, v in kept)
    row["structure"].update({"kept": [list(x) for x in found], "exact_graph": found == sorted(springs),
                             "energies": scores, "seconds": time.time() - t0})
    nb = len(st["bodies"])
    copies = np.ones(2 * nb, bool)
    copies[-2:] = False
    idx = [ch for bd in st["bodies"][:-1] for ch in bd]

    def to_channels(pred):
        out = np.empty((pred.shape[0], T, c))
        out[:, :, idx] = pred[:, :2 * (nb - 1)].transpose(0, 2, 1)
        return out

    if gs is None:
        row["failed"] = ("the reading kept no spring" if not kept else
                         "every sensed body is joined to the hidden one: no complete data for the readout")
        return row, {}
    pred, lg_s, prof_s = predict_through(gs, Ycs, Uslots[train_all], Yslots[test], Uslots[test], copies, prior, b)
    row["scratch"] = {"sensed": err_ch(to_channels(pred))}
    # told: the true bodies (in the read frame), the hidden body's slot, the true springs, the true actuators
    t1 = time.time()
    chan = {tilts[perm[j]]: j for j in range(c)}                            # world tilt -> its channel
    told_bodies = [(chan[2 * v], chan[2 * v + 1]) for v in range(n) if v != hidden] + [(c, c + 1)]
    told_owner = [v for v in range(n) if v != hidden] + [hidden]
    slot_of = {v: j for j, v in enumerate(told_owner)}
    told_act = [2 * slot_of[v] + d for v, d in world_act]                    # in the world's frame
    told_halves = ([chan[t] for t in sorted(chan) if t % 2 == 0], [chan[t] for t in sorted(chan) if t % 2 == 1])
    st_t = read_structure(p, Ych[train_all], Uact[train_all], fit, lag, w.dt,
                          told=(told_bodies, told_act, told_halves))
    gt, Yct, _, _, Ytold, Utold = learn_graph(p, st_t, Ych, Uact, train_all, fit, val, folds, b, T, tank_mus, prior,
                                              told_pairs=[tuple(sorted((slot_of[a], slot_of[v]))) for a, v in springs])
    if gt is not None:
        pred_t, _, _ = predict_through(gt, Yct, Utold[train_all], Ytold[test], Utold[test], copies, prior, b)
        idx_t = [ch for bd in told_bodies[:-1] for ch in bd]
        out_t = np.empty((nte, T, c))
        out_t[:, :, idx_t] = pred_t[:, :2 * (nb - 1)].transpose(0, 2, 1)
        row["told"] = {"sensed": err_ch(out_t), "seconds": time.time() - t1}
    for arm in ("scratch", "told"):
        if arm in row:
            row[arm]["over_exact_partial"] = row[arm]["sensed"] / exact
    if "told" in row:
        row["criterion_prediction"] = (row["scratch"]["over_exact_partial"] - 1) / (row["told"]["over_exact_partial"] - 1)

    # 2. goals: S7's episodes through the same band, the graph's own model and filter against LQG
    row["goals"] = goals(p, w, seed, k, q, world, Phi, Gam, C_all, Qn, P0, lg_s, prof_s, st, sensed_mask, prior)
    arrays = {"theta": pg.angles(gs.params).detach().numpy(), "readout": np.asarray(lg_s.R[0, :lg_s.C * lg_s.N]),
              "readout_constant": np.array(lg_s.r0), "tank_mus": np.array(tank_mus), "profile": np.asarray(prof_s)}
    print(f"layout {k} q {q:g} hidden {hidden} pushed {pushed}: count {st['count']}, structure "
          f"{'exact' if row['structure']['exact_graph'] and row['structure']['bodies_right'] else 'NOT exact'}, "
          f"actuators {'right' if row['structure']['actuators_right'] else 'WRONG'} | excess: scratch "
          f"{100 * (row['scratch']['over_exact_partial'] - 1):.2f}%"
          + (f", told {100 * (row['told']['over_exact_partial'] - 1):.2f}% (ratio {row['criterion_prediction']:.3f})"
             if "told" in row else "")
          + " | goals: " + ", ".join(f"{g_} {v['over_lqg']:.4f} ({100 * v['share_of_gain']:.1f}%)"
                                     for g_, v in row["goals"].items()), flush=True)
    return row, arrays


def transfer(cfg, seed, k, q, source, target_row):
    """Criterion 3: the layout k learned from its first m runs (`curve_runs`), from scratch (the whole reading and
    learning on those runs) and with the source layout's readout and tanks carried over (its structure read from the
    same runs, its angles then learned through the filter with the readout held). Scores the sensed channels' excess
    through each graph's filter; the runs each needs to come within `reach` times the scratch graph's on all of k's
    training runs (`target_row`)."""
    p = cfg["s8"]
    w = config.world_from(cfg)
    b, sigma, n, T, lag = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"], p["lag"]
    ntr, nte = p["train_runs"], p["test_runs"]
    test = slice(ntr, ntr + nte)
    world = layout_world(p, w, seed, k, q)
    Ych, Uact = world["Ych"], world["Uact"]
    c = Ych.shape[2]
    prior = p["amplitude"] ** 2 + sigma**2
    exact = target_row["exact_partial"]
    clean = world["X"][test][:, b + 1:][..., rs.position_index(n)].reshape(nte, -1, 2 * n)
    clean_ch = clean[:, :, world["tilts"]][:, :, world["perm"]]
    full = target_row["scratch"]["over_exact_partial"]
    r_src = torch.as_tensor(source["readout"])
    r0_src = torch.as_tensor(source["readout_constant"]).double()
    tank_src = tuple(complex(x) for x in source["tank_mus"])
    curve = []
    for m in p["curve_runs"]:
        vm = max(1, m // 5)
        fit_m, val_m = slice(0, m - vm), slice(m - vm, m)
        folds_m = pg.parts(m, max(d for d in range(1, min(m, p["folds"]) + 1) if m % d == 0))
        runs = np.r_[np.arange(m), np.arange(ntr, ntr + nte)]                 # the first m training runs, the test runs
        Y_m, U_m = Ych[runs], Uact[runs]
        tr = slice(0, m)
        tests = slice(m, m + nte)
        row = {"runs": m}
        t0 = time.time()
        st = read_structure(p, Y_m[tr], U_m[tr], fit_m, lag, w.dt)
        row["count"] = st["count"]
        if st["count"] != 1:
            curve.append({**row, "failed": f"the count says {st['count']}"})
            continue
        tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Y_m[tr], axis=1) * p["ring_scale"],
                                    p["ring_decay"])
        nb = len(st["bodies"])
        copies = np.ones(2 * nb, bool)
        copies[-2:] = False
        idx = [ch for bd in st["bodies"][:-1] for ch in bd]

        def excess(pred, idx=idx, nb=nb):
            out = np.empty((pred.shape[0], T, c))
            out[:, :, idx] = pred[:, :2 * (nb - 1)].transpose(0, 2, 1)
            return float(((out[:, b:-1] - clean_ch) ** 2).mean() / sigma**2) / exact

        # from scratch on m runs
        gs, Ycs, kept, _, Yslots, Uslots = learn_graph(p, st, Y_m, U_m, tr, fit_m, val_m, folds_m, b, T,
                                                       tuple(tank.mus) + (0j,), prior)
        # no spring kept: nothing to learn through and nothing to carry the readout onto, so the point fails, as a
        # wrong count does (added 7 Dec)
        if not kept:
            curve.append({**row, "failed": "the reading kept no spring"})
            print(f"  layout {k}, {m} runs: the reading kept no spring", flush=True)
            continue
        if gs is not None:
            pred, _, _ = predict_through(gs, Ycs, Uslots[tr], Yslots[tests], Uslots[tests], copies, prior, b)
            row["scratch"] = {"over_exact_partial": excess(pred), "seconds": time.time() - t0}
        # carried: the source's readout and tanks, the target's structure, angles learned through the filter
        t1 = time.time()
        pairs = [(u, v) for u in range(nb) for v in range(u + 1, nb)]
        idxs = [ch for bd in st["bodies"] for ch in bd]
        _, angle = ranking_from(st["K"][np.ix_(idxs, idxs)], pairs)
        theta = torch.as_tensor(np.array([angle[pairs.index(e)] for e in kept]))
        gc = graph_cmd(p, nb, T, kept, tank_src, float("inf"))
        theta, _ = through_filter_cmd(p, None, gc, Yslots[tr], Uslots[tr], copies, prior, b, theta, None, fit_m, val_m,
                                      folds_m, fixed=(r_src, r0_src, source["profile"]))
        gc.params = pg.at_angles(gc.params, theta)
        lg = ss.linear_graph(gc, torch.cat([r_src, r0_src.reshape(1)])[None, :, None].expand(2 * nb, -1, -1))
        pred, _ = ss.kalman(lg, Yslots[tests].numpy().reshape(nte, 2 * nb, T), copies, source["profile"], prior,
                            U=Uslots[tests].numpy().reshape(nte, 2 * nb, T))
        row["carried"] = {"over_exact_partial": excess(pred), "seconds": time.time() - t1}
        curve.append(row)
        print(f"  layout {k}, {m} runs: scratch "
              + (f"{100 * (row['scratch']['over_exact_partial'] - 1):.2f}%" if "scratch" in row else "failed")
              + f", carried {100 * (row['carried']['over_exact_partial'] - 1):.2f}% (all runs from scratch: "
              f"{100 * (full - 1):.2f}%)", flush=True)
    need = {}
    for arm in ("scratch", "carried"):
        ok = [c_["runs"] for c_ in curve if arm in c_ and c_[arm]["over_exact_partial"] - 1 <= p["reach"] * (full - 1)]
        need[arm] = min(ok) if ok else None
    return {"layout": k, "q": q, "curve": curve, "full_scratch": full, "runs_needed": need}


def layout_world(p, w, seed, k, q):
    """One layout of the new world: bodies, springs, the pushed and the hidden bodies, the runs (train then test),
    the sensed channels in their drawn order and the actuators' pushes per tick."""
    n, T = p["n"], p["steps"]
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    pushed = sorted(int(v) for v in np.random.default_rng([seed, k, 300]).choice(n, p["pushed"], replace=False))
    hidden = int(np.random.default_rng([seed, k, 600]).choice([v for v in range(n) if v not in pushed]))
    i = p["r1_levels"].index(q)
    Xtr, Ytr, Utr = pushed_data(w, P, edges, p, q, p["train_runs"], np.random.default_rng([seed, k, i, 0]),
                                np.random.default_rng([seed, k, i, 300]), pushed)
    Xte, Yte, Ute = pushed_data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]),
                                np.random.default_rng([seed, k, i, 301]), pushed)
    X, Y, Ucmd = np.concatenate([Xtr, Xte]), np.concatenate([Ytr, Yte]), np.concatenate([Utr, Ute])
    tilts = [2 * v + j for v in range(n) if v != hidden for j in range(2)]
    perm = np.random.default_rng([seed, k, 500]).permutation(len(tilts))  # channel j reads tilts[perm[j]]
    Ych = Y.reshape(len(Y), T, 2 * n)[:, :, tilts][:, :, perm]
    Uact = np.concatenate([Ucmd, np.zeros((len(Ucmd), 1, Ucmd.shape[2]))], 1)   # u(t) at tick t, none at the last
    return {"P": P, "edges": edges, "springs": springs, "pushed": pushed, "hidden": hidden, "X": X, "Y": Y,
            "Ucmd": Ucmd, "Ych": Ych, "Uact": Uact, "tilts": tilts, "perm": perm}


def goals(p, w, seed, k, q, world, Phi, Gam, C_all, Qn, P0, lg_full, prof, st, sensed_mask, prior):
    """S7's two goals at the gentle push cost, over the episode after the burn: the graph plans with its own model and
    filter (its slots and actuators as it read them); LQG with the true model and the exact partial filter."""
    n, T, b, nte = p["n"], p["steps"], p["burn"], p["test_runs"]
    sigma = p["noise"] * p["amplitude"]
    tilts, perm, act_copy, bodies = world["tilts"], world["perm"], st["act_copy"], st["bodies"]
    nb = len(bodies)
    rho = p["rho"]
    m = Gam.shape[1]
    E = T - 1 - b
    keep = ss.commanded(lg_full, act_copy)
    lg = ss.restrict(lg_full, keep)
    gains = ss.gains(lg, np.r_[np.ones(2 * (nb - 1), bool), np.zeros(2, bool)], prof, prior, T)
    sensed_slots = np.r_[np.ones(2 * (nb - 1), bool), np.zeros(2, bool)]
    sc = np.flatnonzero(sensed_mask)
    r = np.random.default_rng([seed, k, p["r1_levels"].index(q), 710])
    x0 = sphere.initial_states(n, nte, p["amplitude"], r, w.omega0)
    jolts, noise = r.normal(0.0, np.sqrt(q), (nte, T, 2 * n)), r.normal(0.0, sigma, (nte, T, 2 * n))
    channel_of_slotcopy = [ch for bd in bodies[:-1] for ch in bd]           # slot copy -> sensed channel
    world_of_channel = [tilts[perm[j]] for j in range(len(tilts))]          # sensed channel -> world tilt
    out = {}
    grng = np.random.default_rng([seed, k, 720])
    held = int(grng.choice([v for v in range(n) if v not in world["pushed"] and v != world["hidden"]]))
    phi = grng.uniform(0.0, 2 * np.pi)
    for goal in ("still", "hold"):
        xstar = np.zeros(2 * n)
        if goal == "hold":
            xstar[2 * held:2 * held + 2] = p["amplitude"] * np.array([np.cos(phi), np.sin(phi)])
        Rc = rho * np.eye(m)
        run = lambda ctrl: simulate(Phi, Gam, x0, jolts, noise, ctrl)
        score = lambda tp, xstar=xstar: cost(tp[0], tp[1], b, sc, xstar, rho)
        open_ = score(run(lambda t, y: np.zeros((nte, m))))
        sched = ct.backward(Phi, Gam, np.zeros(4 * n), *ct.goal_terms(C_all[sensed_mask], np.eye(len(sc)), xstar[sc]),
                            Rc, E)
        lqg = score(run(true_controller(Phi, Gam, C_all[sensed_mask], Qn, sigma**2, P0, T, nte, sensed_mask, sched, b)))
        # the graph: its goal on its sensed slot copies, each copy's preferred tilt the world's for that channel
        F, B, cvec, _ = ct.control_form(lg, act_copy)
        Gs = np.zeros((2 * (nb - 1), lg.S + lg.Q))
        Gs[np.arange(2 * (nb - 1)), lg.S + np.arange(2 * (nb - 1))] = 1.0
        xs_slots = np.array([xstar[world_of_channel[ch]] for ch in channel_of_slotcopy])
        sched_g = ct.backward(F, B, cvec, *ct.goal_terms(Gs, np.eye(2 * (nb - 1)), xs_slots), Rc, E,
                              ct.tank_structure(lg))
        f = ct.GraphFilter(lg, sensed_slots, None, None, T, nte, act_copy, gains)

        def graph_step(t, y, f=f, sched_g=sched_g):
            ych = y[:, [world_of_channel[j] for j in range(len(tilts))]]  # the world's tilts as the sensed channels
            s = f.observe(ych[:, channel_of_slotcopy])
            u = np.zeros((nte, m))
            if b <= t <= T - 2:
                K_, k_ = sched_g[T - 2 - t]
                u = -s @ K_.T + k_                                          # actuator a's push is its copy's command
            f.command(u)
            return u
        gcost = score(run(graph_step))
        out[goal] = {"open": open_, "lqg": lqg, "graph": gcost, "over_lqg": gcost / lqg,
                     "open_over_lqg": open_ / lqg, "share_of_gain": (open_ - gcost) / (open_ - lqg)}
    return out


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s8"]
    rows, arrays = [], {}
    for k in range(p["layouts"]):
        for q in p["levels"]:
            r, a = finished((k, q), lambda k=k, q=q: setting(cfg, seed, k, q))
            rows.append(r)
            arrays.update({f"{k}/{q}/{key}": v for key, v in a.items()})
    transfers = []
    for k in range(p["layouts"]):
        for q in p["levels"]:
            src = (k + 1) % p["layouts"]
            target = next(r for r in rows if r["layout"] == k and r["q"] == q)
            if "scratch" not in target or f"{src}/{q}/readout" not in arrays:
                continue
            source = {key: arrays[f"{src}/{q}/{key}"] for key in ("readout", "readout_constant", "tank_mus", "profile")}
            transfers.append(finished(("transfer", k, q), lambda k=k, q=q, source=source, target=target: (
                transfer(cfg, seed, k, q, source, target), {}))[0])
    summary = {}
    for q in p["levels"]:
        sel = [r for r in rows if r["q"] == q and "scratch" in r]
        summary[str(q)] = {
            "count_right": int(sum(r["count"]["bodies"] == 1 for r in rows if r["q"] == q)),
            "structure_exact": int(sum(r["structure"]["exact_graph"] and r["structure"]["bodies_right"] for r in sel)),
            "prediction_ratio": float(np.median([r["criterion_prediction"] for r in sel if "criterion_prediction" in r]))
            if sel else None,
            "goals_over_lqg": {g: float(np.median([r["goals"][g]["over_lqg"] for r in sel])) for g in ("still", "hold")}
            if sel else None,
            "goals_share": {g: float(np.median([r["goals"][g]["share_of_gain"] for r in sel])) for g in ("still", "hold")}
            if sel else None}
        tsel = [t for t in transfers if t["q"] == q]
        summary[str(q)]["runs_needed"] = {arm: [t["runs_needed"][arm] for t in tsel] for arm in ("scratch", "carried")}
    return {"rows": rows, "transfers": transfers, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, arrays


if __name__ == "__main__":
    main("s8", run)
