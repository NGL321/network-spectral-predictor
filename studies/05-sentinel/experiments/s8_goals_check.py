"""S8, an inspection after the run: why do the layouts whose directions were misread keep 87.3% of LQG's gain, for
both goals, in two different seeds (6·2 and 7·2)?

An episode's cost is quadratic in the pushes. For pushes fixed in advance on one draw of jolts and noise, pushes that
are LQG's scaled by alpha keep 1 - (1 - alpha)^2 of its gain over doing nothing, whatever the layout: J(alpha u*) =
J(0) - (2 alpha - alpha^2) (J(0) - J(u*)). This check rebuilds a layout's sentinel from what S8 saved (its readout,
its springs' angles, its tanks and its innovations' profile) on the structure S8 read (the same reading, then the same
choice of springs), replays S8's goal episodes, and compares the graph's pushes with LQG's, tick by tick:

  - the shares of LQG's gain as S8 saved them and as replayed (a check that the replay is S8's);
  - the graph's pushes regressed on LQG's: one scale alpha and how much of the graph's pushes it leaves unexplained,
    then a full 4 x 4 map from LQG's four pushes to the graph's;
  - the share LQG keeps when its pushes are scaled by that alpha (its filter told the pushes it made), beside
    1 - (1 - alpha)^2.

    python experiments/s8_goals_check.py               # 6·2 and 7·2 (misread), 6·0 (read right)
    python experiments/s8_goals_check.py 7:2 8:0       # seed:layout

S8's rows and arrays are read from the study's results, or from the folder S8_RESULTS names (a run still going).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from common import CONFIGS, STUDY
from learner import choose_ridge, energy_of
from s5_scratch import ranking_from
from s6_narrow import slot_runs
from s7_goals import cost, policy_at, simulate
from s8_sentinel import graph_cmd, layout_world, read_structure, slot_commands

from nsp import config, sheaf, sphere
from nsp import control as ct
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs


def saved(seed, k, q):
    """S8's row and arrays for one setting, from a finished seed or one still running."""
    roots = [STUDY / "results" / "s8"] + ([Path(os.environ["S8_RESULTS"])] if "S8_RESULTS" in os.environ else [])
    for root in roots:
        done, part = root / f"seed-{seed}", root / f"seed-{seed}.partial"
        if (done / "metrics.json").exists():
            row = next(r for r in json.loads((done / "metrics.json").read_text())["rows"] if r["layout"] == k)
            z, pre = np.load(done / "arrays.npz"), f"{k}/{q:g}/"
            return row, {key[len(pre):]: z[key] for key in z.files if key.startswith(pre)}
        if (part / f"{k}_{q:g}.json").exists():
            return json.loads((part / f"{k}_{q:g}.json").read_text())["row"], dict(np.load(part / f"{k}_{q:g}.npz"))
    raise FileNotFoundError(f"no saved S8 setting for seed {seed}, layout {k}")


def kept_pairs(p, st, fit, val, folds, b, tank_mus):
    """S8's choice of springs on a read structure (learn_graph's first lines): the pairs by strength, kept up to the
    count whose energy is least. Returns the kept slot pairs and the energies."""
    bodies, act_copy, K = st["bodies"], st["act_copy"], st["K"]
    nb = len(bodies)
    pairs = [(u, v) for u in range(nb) for v in range(u + 1, nb)]
    idx = [ch for bd in bodies for ch in bd]
    strength, angle = ranking_from(K[np.ix_(idx, idx)], pairs)
    Uslots_c = slot_commands(st["Uc"], act_copy, nb, st["Yc"].shape[1])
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
    return sorted(pairs[j] for j in order_[:int(np.argmin(scores))]), scores


def inspect(cfg, seed, k):
    p, w = cfg["s8"], config.world_from(cfg)
    q, b, n, T, lag = p["main_q"], p["burn"], p["n"], p["steps"], p["lag"]
    ntr, nte = p["train_runs"], p["test_runs"]
    sigma, rho = p["noise"] * p["amplitude"], p["rho"]
    fit, val, train_all = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr), slice(0, ntr)
    folds = pg.parts(ntr, p["folds"])
    row, arr = saved(seed, k, q)
    world = layout_world(p, w, seed, k, q)
    Phi, Gam = sheaf.exact_step_driven(w, world["P"], world["edges"], world["pushed"])
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    C_all, Qn = rs._observe_and_jolt(4 * n, q)
    hidden = world["hidden"]
    sensed_mask = np.ones(2 * n, bool)
    sensed_mask[2 * hidden:2 * hidden + 2] = False
    prior = p["amplitude"] ** 2 + sigma**2
    tank_mus = tuple(complex(x) for x in arr["tank_mus"])

    # the sentinel as S8 left it: the structure it read, the springs it kept, its saved readout and angles
    st = read_structure(p, world["Ych"][train_all], world["Uact"][train_all], fit, lag, w.dt)
    kept, scores = kept_pairs(p, st, fit, val, folds, b, tank_mus)
    nb = len(st["bodies"])
    same = np.allclose(scores, row["structure"]["energies"], rtol=1e-6, atol=0)
    print(f"seed {seed} layout {k} (hidden body {hidden}, pushed {world['pushed']}; directions "
          f"{'right' if row['structure']['directions_right'] else 'WRONG'}): {len(kept)} springs kept, energies "
          f"{'as S8 saved them' if same else 'NOT as saved'}")
    g = graph_cmd(p, nb, T, kept, tank_mus, float("inf"))
    g.params = pg.at_angles(g.params, torch.as_tensor(arr["theta"]))
    R = torch.cat([torch.as_tensor(arr["readout"]), torch.as_tensor(arr["readout_constant"]).double().reshape(1)])
    lg_full = ss.linear_graph(g, R[None, :, None].expand(2 * nb, -1, -1))
    prof = np.asarray(arr["profile"])

    # S8's goal episodes (goals() in s8_sentinel.py), with the pushes kept
    tilts, perm, act_copy, bodies = world["tilts"], world["perm"], st["act_copy"], st["bodies"]
    m, E = Gam.shape[1], T - 1 - b
    keep = ss.commanded(lg_full, act_copy)
    lg = ss.restrict(lg_full, keep)
    gains = ss.gains(lg, np.r_[np.ones(2 * (nb - 1), bool), np.zeros(2, bool)], prof, prior, T)
    sensed_slots = np.r_[np.ones(2 * (nb - 1), bool), np.zeros(2, bool)]
    sc = np.flatnonzero(sensed_mask)
    r = np.random.default_rng([seed, k, p["r1_levels"].index(q), 710])
    x0 = sphere.initial_states(n, nte, p["amplitude"], r, w.omega0)
    jolts, noise = r.normal(0.0, np.sqrt(q), (nte, T, 2 * n)), r.normal(0.0, sigma, (nte, T, 2 * n))
    channel_of_slotcopy = [ch for bd in bodies[:-1] for ch in bd]
    world_of_channel = [tilts[perm[j]] for j in range(len(tilts))]
    grng = np.random.default_rng([seed, k, 720])
    held = int(grng.choice([v for v in range(n) if v not in world["pushed"] and v != hidden]))
    phi = grng.uniform(0.0, 2 * np.pi)
    ep = slice(b, T - 1)                                                # the episode's pushes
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

        def lqg_scaled(alpha, sched=sched):
            f = ct.TrueFilter(Phi, Gam, C_all[sensed_mask], Qn, sigma**2, P0, T, nte)

            def step(t, y):
                s = f.observe(y[:, sensed_mask])
                pol = policy_at(sched, t, b, T, None)
                u = np.zeros((nte, m)) if pol is None else alpha * (-s @ pol[0].T + pol[1])
                f.command(u)
                return u
            return step
        tp_l = run(lqg_scaled(1.0))
        lqg = score(tp_l)
        F, B, cvec, _ = ct.control_form(lg, act_copy)
        Gs = np.zeros((2 * (nb - 1), lg.S + lg.Q))
        Gs[np.arange(2 * (nb - 1)), lg.S + np.arange(2 * (nb - 1))] = 1.0
        xs_slots = np.array([xstar[world_of_channel[ch]] for ch in channel_of_slotcopy])
        sched_g = ct.backward(F, B, cvec, *ct.goal_terms(Gs, np.eye(2 * (nb - 1)), xs_slots), Rc, E,
                              ct.tank_structure(lg))
        f = ct.GraphFilter(lg, sensed_slots, None, None, T, nte, act_copy, gains)

        def graph_step(t, y, f=f, sched_g=sched_g):
            ych = y[:, [world_of_channel[j] for j in range(len(tilts))]]
            s = f.observe(ych[:, channel_of_slotcopy])
            u = np.zeros((nte, m))
            if b <= t <= T - 2:
                K_, k_ = sched_g[T - 2 - t]
                u = -s @ K_.T + k_
            f.command(u)
            return u
        tp_g = run(graph_step)
        gcost = score(tp_g)
        share = (open_ - gcost) / (open_ - lqg)
        s8_share = row["goals"][goal]["share_of_gain"]
        ug, ul = tp_g[1][:, ep].reshape(-1, m), tp_l[1][:, ep].reshape(-1, m)
        alpha = float((ug * ul).sum() / (ul * ul).sum())
        left = float(((ug - alpha * ul) ** 2).sum() / (ug**2).sum())
        A = np.linalg.lstsq(ul, ug, rcond=None)[0]                     # ug ~ ul A
        left_A = float(((ug - ul @ A) ** 2).sum() / (ug**2).sum())
        s_scaled = (open_ - score(run(lqg_scaled(alpha)))) / (open_ - lqg)
        print(f"  {goal}: share {share:.5f} (S8 saved {s8_share:.5f}); pushes rms graph {np.sqrt((ug**2).mean()):.4f}, "
              f"LQG {np.sqrt((ul**2).mean()):.4f}")
        print(f"    one scale: alpha {alpha:.4f}, leaving {100 * left:.1f}% of the graph's pushes; LQG scaled by it "
              f"keeps {s_scaled:.5f} (1 - (1 - alpha)^2 = {1 - (1 - alpha) ** 2:.5f})")
        print(f"    a 4 x 4 map leaves {100 * left_A:.1f}%; its diagonal " + " ".join(f"{x:.3f}" for x in np.diag(A))
              + "; singular values " + " ".join(f"{x:.3f}" for x in np.linalg.svd(A, compute_uv=False)))


def main():
    torch.set_num_threads(1)
    cfg = config.load(CONFIGS / "s8.toml")
    picks = [tuple(int(x) for x in a.split(":")) for a in sys.argv[1:]] or [(6, 2), (7, 2), (6, 0)]
    for seed, k in picks:
        inspect(cfg, seed, k)


if __name__ == "__main__":
    main()
