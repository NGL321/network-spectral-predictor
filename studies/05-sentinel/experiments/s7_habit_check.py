"""S7, an inspection after the run: why did the habit do worse than doing nothing on one layout?

On seed 0's first layout at the quietest level, every body sensed, at the hard push cost, the habit kept 48% of LQG's
gain for `still`, and for `hold` cost 4.4 times LQG's, where doing nothing costs 1.9 times. This check rebuilds that
setting (the same named random streams; it reproduces both costs), learns the graph as S7 does, and follows the habit's
loop through the episode in seven windows of 57 ticks: the distance from the goal and the size of the pushes, on the
test runs and on the habit's own training episodes, against the plan's. Then the habit is refitted at each ridge of
S7's grid: its held-out error on the plan's commands (what S7 chose the ridge by), its weights' size, and its loop's
cost, share of LQG's gain and growth.

    python experiments/s7_habit_check.py                # seed 0, layout 0, quietest level
    python experiments/s7_habit_check.py 0 0 1e-8       # seed, layout, level
"""

import sys

import numpy as np
import torch
from common import CONFIGS
from g1_memory import data
from learner import finish, learn, start
from s3_pushes import pushed_data, vertex_commands
from s7_goals import cost, fit_habit, graph_controller, simulate

from nsp import config, sheaf, sphere
from nsp import control as ct
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs

WINDOW = 57                                                     # seven windows of the 399-tick episode


def windows(tilts, pushes, b, sc, xstar):
    """The rms distance from the goal and the rms push (norm over actuators), window by window."""
    dev = ((tilts[:, b + 1:, sc] - xstar[sc]) ** 2).sum(-1)
    pw = (pushes[:, b:-1] ** 2).sum(-1)
    E = dev.shape[1]
    return ([float(np.sqrt(dev[:, j:j + WINDOW].mean())) for j in range(0, E, WINDOW)],
            [float(np.sqrt(pw[:, j:j + WINDOW].mean())) for j in range(0, E, WINDOW)])


def main():
    torch.set_num_threads(1)
    cfg = config.load(CONFIGS / "s7.toml")
    p, w = cfg["s7"], config.world_from(cfg)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    q = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-8
    rho = min(p["rhos"])                                        # the hard push cost
    # S7's setting, as in s7_goals.setting: the same streams and the same learning
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr, nte = p["train_runs"], p["test_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    folds = pg.parts(ntr, p["folds"])
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    pushed = sorted(int(v) for v in np.random.default_rng([seed, k, 300]).choice(n, p["pushed"], replace=False))
    actuated = [2 * v + i for v in pushed for i in range(2)]
    i = p["r1_levels"].index(q)
    _, Yq = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    _, Ytr, Utr = pushed_data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]),
                              np.random.default_rng([seed, k, i, 300]), pushed)
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, pushed)
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Yq, axis=1) * p["ring_scale"], p["ring_decay"])
    Yt = torch.from_numpy(Ytr.transpose(0, 2, 3, 1).copy())
    Ut = vertex_commands(Utr, pushed, n, T)
    E = T - 1 - b
    spec = pg.Spec.build(n, springs, "diff", 2, p["r"], 0)
    g = start(pg.Graph.make(spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tuple(tank.mus) + (0j,),
                            share=p["share"], split=p["split"], hops=2, send="now", mu=float("inf"), commands=True),
              Yt, fit, b, Ut)
    learn(p, g, Yt, fit, val, folds, b, None, Ut)
    finish(g, Yt, fit, val, b, None, Ut)
    with torch.no_grad():
        out = g.forward(Yt, slice(0, ntr), b, U=Ut)
    lg = ss.linear_graph(g, out["Rv"])
    keep = ss.commanded(lg, actuated)
    at = np.cumsum(keep) - 1
    CN = lg.C * lg.N
    tank_index = np.array([[at[a * CN + j] for j in range(CN)] for a in actuated])
    model = (ss.restrict(lg, keep), ss.innovations(Yt, out["yhat"], b), tank_index)
    grng = np.random.default_rng([seed, k, 720])
    near = sorted({v for e in springs for v in e if v not in pushed and set(e) & set(pushed)})
    held = int(grng.choice(near))
    phi = grng.uniform(0.0, 2 * np.pi)
    goals = {"still": np.zeros(2 * n), "hold": np.zeros(2 * n)}
    goals["hold"][2 * held:2 * held + 2] = p["amplitude"] * np.array([np.cos(phi), np.sin(phi)])

    def runs_of(count, stream):
        r = np.random.default_rng([seed, k, i, stream])
        x0 = sphere.initial_states(n, count, p["amplitude"], r, w.omega0)
        return x0, r.normal(0.0, np.sqrt(q), (count, T, 2 * n)), r.normal(0.0, sigma, (count, T, 2 * n))
    test, own = runs_of(nte, 710), runs_of(p["habit_runs"], 711)
    sensed = np.ones(2 * n, bool)
    sc = np.flatnonzero(sensed)
    gains = ss.gains(model[0], sensed, model[1], p["amplitude"] ** 2 + sigma**2, T)
    F, B, c, _ = ct.control_form(model[0], actuated)
    Gs = np.zeros((len(sc), model[0].S + model[0].Q))
    Gs[np.arange(len(sc)), model[0].S + sc] = 1.0
    nfit = p["habit_runs"] - p["habit_val_runs"]
    print(f"seed {seed} layout {k} q {q:g}, every body sensed, rho {rho:g}; pushed {pushed}, held {held}")
    for goal, xstar in goals.items():
        sched = ct.backward(F, B, c, *ct.goal_terms(Gs, np.eye(len(sc)), xstar[sc]), rho * np.eye(len(actuated)), E,
                            ct.tank_structure(model[0]))
        run = lambda ctrl, runs=test: simulate(Phi, Gam, runs[0], runs[1], runs[2], ctrl)
        arms = {"no pushes": run(lambda t, y: np.zeros((nte, len(actuated)))),
                "plan": run(graph_controller(model, sensed, gains, T, nte, actuated, b, sched))}
        rec = []
        arms["plan, own"] = run(graph_controller(model, sensed, gains, T, p["habit_runs"], actuated, b, sched,
                                                 record=rec), own)
        wh, lam, rel = fit_habit(rec, nfit, p["habit_ridges"])
        arms["habit"] = run(graph_controller(model, sensed, gains, T, nte, actuated, b, habit=wh))
        arms["habit, own"] = run(graph_controller(model, sensed, gains, T, p["habit_runs"], actuated, b, habit=wh), own)
        costs = {a: cost(*v, b, sc, xstar, rho) for a, v in arms.items()}
        share = lambda x, c=costs: (c["no pushes"] - x) / (c["no pushes"] - c["plan"])
        print(f"\n{goal}: the habit as S7 chose it, ridge {lam:g}, held-out relative error {rel:.3f}, "
              f"weights' norm {np.linalg.norm(wh[:-1]):.3g}")
        for a, (tilts, pushes) in arms.items():
            d, u = windows(tilts, pushes, b, sc, xstar)
            print(f"  {a:10} cost {costs[a]:.3e} | distance by window " + " ".join(f"{v:.3f}" for v in d)
                  + " | push by window " + " ".join(f"{v:.3f}" for v in u))
        print("  the habit refitted at each ridge (test runs): held-out error, weights' norm, share of the plan's gain, "
              "last window's push over the second's")
        for lam in p["habit_ridges"]:
            wl, _, rl = fit_habit(rec, nfit, [lam])
            tilts, pushes = run(graph_controller(model, sensed, gains, T, nte, actuated, b, habit=wl))
            _, u = windows(tilts, pushes, b, sc, xstar)
            print(f"    ridge {lam:g}: error {rl:.3f}, norm {np.linalg.norm(wl[:-1]):.3g}, "
                  f"share {100 * share(cost(tilts, pushes, b, sc, xstar, rho)):.1f}%, growth {u[-1] / u[1]:.2f}")


if __name__ == "__main__":
    main()
