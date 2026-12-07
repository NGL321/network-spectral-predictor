"""S7, an inspection after the run: why do short plans keep less of LQG's gain when pushes are dear?

In S7 the true model planning 16 ticks ahead kept about half of LQG's gain at the gentle push cost and about 70% at
the hard one; 64 ticks, 86% and 92%. This check rebuilds S7's world and test runs for one seed (the same named random
streams), every body sensed, goal `still`, and runs the true model's controllers alone (no graph is learned): the plan
to the episode's end and the plans of 16 and 64 ticks, each in closed loop, with the goal's cost and the pushes' cost
apart, the rms push, the size of each horizon's feedback gain (for the plan to the end, at the episode's middle), and
how fast the world under each gain calms its modes.

    python experiments/s7_horizon_check.py              # seed 0's three layouts, main level
    python experiments/s7_horizon_check.py 1 1e-8       # seed, level
"""

import sys

import numpy as np
from common import CONFIGS
from s7_goals import simulate, true_controller

from nsp import config, sheaf, sphere
from nsp import control as ct
from nsp import reservoir as rs


def main():
    cfg = config.load(CONFIGS / "s7.toml")
    p, w = cfg["s7"], config.world_from(cfg)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    q = float(sys.argv[2]) if len(sys.argv) > 2 else p["main_q"]
    b, sigma, n, T, nte = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"], p["test_runs"]
    i, E = p["r1_levels"].index(q), T - 1 - b
    for k in range(p["layouts"]):
        lrng = np.random.default_rng([seed, k])                             # S7's streams, as in its setting
        P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
        edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
        pushed = sorted(int(v) for v in np.random.default_rng([seed, k, 300]).choice(n, p["pushed"], replace=False))
        Phi, Gam = sheaf.exact_step_driven(w, P, edges, pushed)
        P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
        C_all, Qn = rs._observe_and_jolt(4 * n, q)
        sensed = np.ones(2 * n, bool)
        sc = np.flatnonzero(sensed)
        r = np.random.default_rng([seed, k, i, 710])                        # S7's test runs
        x0 = sphere.initial_states(n, nte, p["amplitude"], r, w.omega0)
        jolts, noise = r.normal(0.0, np.sqrt(q), (nte, T, 2 * n)), r.normal(0.0, sigma, (nte, T, 2 * n))
        for rho in p["rhos"]:
            sched = ct.backward(Phi, Gam, np.zeros(4 * n), *ct.goal_terms(C_all[sensed], np.eye(len(sc)),
                                                                           np.zeros(len(sc))), rho * np.eye(Gam.shape[1]), E)
            arms = {"no pushes": simulate(Phi, Gam, x0, jolts, noise, lambda t, y, m=Gam.shape[1]: np.zeros((nte, m)))}
            for h in (None, 16, 64):
                arms["to the end" if h is None else f"{h} ticks"] = simulate(Phi, Gam, x0, jolts, noise, true_controller(
                    Phi, Gam, C_all[sensed], Qn, sigma**2, P0, T, nte, sensed, sched, b, h))
            print(f"seed {seed} layout {k} q {q:g} rho {rho:g}")
            for a, (tilts, pushes) in arms.items():
                goal = float((tilts[:, b + 1:, sc] ** 2).sum(-1).mean())
                cost = float(rho * (pushes[:, b:-1] ** 2).sum(-1).mean())
                rms = float(np.sqrt((pushes[:, b:-1] ** 2).mean()))
                print(f"  {a:10} goal {goal:.3e}  pushes {cost:.3e}  rms push {rms:.4f}")
            # a horizon of h ticks replans every tick with the policy h ticks from a plan's end: its gain, and how fast
            # the world under that gain calms each of its modes (ticks to fall by a factor e; the modes come in pairs)
            policies = {f"{h} ticks": sched[h - 1][0] for h in (16, 64)}
            policies["to the end (middle)"] = sched[E // 2][0]
            print("  gain norms: " + ", ".join(f"{a} {np.linalg.norm(K):.3g}" for a, K in policies.items()))
            for a, K in policies.items():
                mod = np.clip(np.abs(np.linalg.eigvals(Phi - Gam @ K)), 1e-12, 1 - 1e-15)
                tau = np.sort(-1.0 / np.log(mod))[::2]
                print(f"  modes fall by e in ({a}): " + " ".join(f"{t:.0f}" if t < 1e5 else "never" for t in tau))
            # where the plan's fastest modes live: their share on the pushed bodies (tilts and rates, rates over omega0)
            lam, V = np.linalg.eig(Phi - Gam @ policies["to the end (middle)"])
            tau = -1.0 / np.log(np.clip(np.abs(lam), 1e-12, 1 - 1e-15))
            on = np.zeros(4 * n, bool)
            pos, rate = rs.position_index(n), rs.rate_index(n)
            for v in pushed:
                on[[pos[2 * v], pos[2 * v + 1], rate[2 * v], rate[2 * v + 1]]] = True
            scale = np.where(np.isin(np.arange(4 * n), rate), 1.0 / w.omega0, 1.0)
            share = [float((np.abs(V[:, j] * scale) ** 2)[on].sum() / (np.abs(V[:, j] * scale) ** 2).sum())
                     for j in np.argsort(tau)[:10:2]]
            print("  the plan to the end's five fastest modes, share on the pushed bodies: "
                  + " ".join(f"{s:.2f}" for s in share))


if __name__ == "__main__":
    main()
