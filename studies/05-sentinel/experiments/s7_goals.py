"""S7: action selection. Can the graph reach goals with its own model? On S3's pushed world: S0's world and layouts,
two bodies pushed, the graph learned as S3 learned it (reading its commands, S0's learner), its readout linear.

Goals are priors on future senses: a preferred tilt for each sensed body, every one weighted alike, and a push costs
rho per unit squared (two costs: gentle, pushing about as hard as S3's random pushes, and hard, three to four times
harder, where a model's errors tell more). An episode is the ticks after the burn: the cost is the goal term on the sensed bodies' clean
tilts plus rho times the squared pushes, summed over the episode. Choosing commands by lowering the energy over the
ticks ahead is then exactly linear-quadratic control (`nsp.control`), and planning to the episode's end is the exact
minimiser of the episode's expected cost under the model used. Two goals: `still` (every sensed tilt at zero: calm the
swinging) and `hold` (one body that is not pushed, a spring away from a pushed one, held at a tilt of the world's
swing in a direction drawn per layout, the others at zero). Two bands: every body sensed, and one body hidden (not
pushed, not held), its tilts left out of the goal.

Controllers, run in closed loop on the same test runs (the same initial states, jolts and sense noise), with no pushes
during the burn:

  open        no pushes
  lqg         the exact Kalman filter (true model, the same readings, its own pushes known) and the plan to the
              episode's end on the true model: the yardstick, the optimal controller for this cost (LQG over a finite
              horizon, by the separation principle)
  lqg_h       the same filter and model, planning only h ticks ahead (replanned every tick)
  graph       the graph's own filter (S2a's: its innovations' variance tick by tick) and the plan to the episode's end
              with its own model
  graph_h     the same, planning only h ticks ahead
  true_axes   the graph at the true axes (readout solved on the same runs), planning to the end: what its angles'
              errors cost
  habit       the pushed copies' own predictor of their commands: one readout for the motor family, from each copy's
              tank (its reading, its springs' two hops, its past pushes), as every vertex predicts its own next state;
              trained on the commands `graph` chose in episodes of its own, then used alone, no planning (and no clock)

Scores: the mean cost per tick of the episode, over LQG's; and the share of LQG's gain over doing nothing that a
controller keeps, (open - it) / (open - lqg), which a part of the cost no controller can change (modes the pushes
cannot reach) does not dilute.
"""

import os
import time

import numpy as np
import torch
from common import finished, main
from g1_memory import data
from learner import finish, learn, start
from s3_pushes import pushed_data, vertex_commands

from nsp import config, sheaf, sphere
from nsp import control as ct
from nsp import pgraph as pg
from nsp import pgraph_ss as ss
from nsp import reservoir as rs


def simulate(Phi, Gam, x0, jolts, noise, controller):
    """The world in closed loop: at each tick the controller reads the noisy tilts and returns its pushes, held over
    the tick. Returns the clean tilts (runs, T, 2n) and the pushes (runs, T, m)."""
    runs, T, _ = noise.shape
    n = x0.shape[1] // 4
    pos, vel = rs.position_index(n), rs.rate_index(n)
    X = x0.copy()
    tilts, pushes = np.empty((runs, T, 2 * n)), np.empty((runs, T, Gam.shape[1]))
    for t in range(T):
        tilts[:, t] = X[:, pos]
        u = controller(t, X[:, pos] + noise[:, t])
        pushes[:, t] = u
        X = X @ Phi.T + u @ Gam.T
        X[:, vel] += jolts[:, t]
    return tilts, pushes


def cost(tilts, pushes, b, sensed, xstar, rho):
    """Mean cost per tick of the episode: the sensed tilts' squared distance from the goal at ticks b+1 .. T-1, and
    rho times the squared pushes of ticks b .. T-2 (the last tick's pushes move nothing measured)."""
    g = ((tilts[:, b + 1:, sensed] - xstar[sensed]) ** 2).sum(-1)
    u = rho * (pushes[:, b:-1] ** 2).sum(-1)
    return float((g + u).mean())


def policy_at(schedule, t, b, T, horizon):
    """The policy (K, k) at tick t of an episode of commands b .. T-2: planned to the episode's end (horizon None,
    T-1-t ticks to go) or h ticks ahead; None outside the episode."""
    if t < b or t > T - 2:
        return None
    return schedule[(T - 2 - t) if horizon is None else horizon - 1]


def true_controller(Phi, Gam, Cobs, Qn, s2, P0, T, runs, sensed, schedule, b, horizon=None):
    f = ct.TrueFilter(Phi, Gam, Cobs, Qn, s2, P0, T, runs)

    def step(t, y):
        s = f.observe(y[:, sensed])
        pol = policy_at(schedule, t, b, T, horizon)
        u = np.zeros((runs, Gam.shape[1])) if pol is None else -s @ pol[0].T + pol[1]
        f.command(u)
        return u
    return step


def graph_controller(model, sensed, gains, T, runs, actuated, b, schedule=None, horizon=None, habit=None,
                     record=None):
    """The graph's own filter (its gains precomputed), and its commands from its plan (a schedule of policies on its
    state) or from the habit (one readout for the actuated copies' tanks). `record` (a list) collects the actuated
    copies' tank states and their commands. model: (the linear graph, its innovations' variance, each actuated copy's
    tank states)."""
    lg, _, tank_index = model
    f = ct.GraphFilter(lg, sensed, None, None, T, runs, actuated, gains)

    def step(t, y):
        s = f.observe(y[:, sensed])
        u = np.zeros((runs, len(actuated)))
        if b <= t <= T - 2:
            if habit is not None:
                u = s[:, tank_index] @ habit[:-1] + habit[-1]
            else:
                pol = policy_at(schedule, t, b, T, horizon)
                u = -s @ pol[0].T + pol[1]
            if record is not None:
                record.append((s[:, tank_index], u.copy()))
        f.command(u)
        return u
    return step


def fit_habit(record, runs_fit, grid):
    """The motor family's readout: each actuated copy's command from its own tank state, one readout for all, ridge
    chosen on the last runs. record: [(tanks (runs, m, CN), u (runs, m))] tick by tick. Returns the weights (CN + 1),
    the ridge, and the held-out error relative to the commands' variance."""
    Z = np.stack([r[0] for r in record], 1)                                 # (runs, T', m, CN)
    U = np.stack([r[1] for r in record], 1)                                 # (runs, T', m)

    def feats(part):
        A = Z[part].reshape(-1, Z.shape[-1])
        return np.concatenate([A, np.ones((len(A), 1))], 1)
    fit, val = slice(0, runs_fit), slice(runs_fit, None)
    A, y = feats(fit), U[fit].reshape(-1)
    scale = np.sqrt((A ** 2).mean(0)) + 1e-30

    def solve(A, y, lam):
        As = A / scale
        return np.linalg.solve(As.T @ As + lam * len(y) * np.eye(As.shape[1]), As.T @ y) / scale
    errs = [float(((feats(val) @ solve(A, y, lam) - U[val].reshape(-1)) ** 2).mean()) for lam in grid]
    lam = grid[int(np.argmin(errs))]
    return solve(feats(slice(None)), U.reshape(-1), lam), lam, min(errs) / float(U[val].var())


def setting(cfg, seed, k, q):
    started = time.time()
    p = cfg["s7"]
    w = config.world_from(cfg)
    b, sigma, n, T = p["burn"], p["noise"] * p["amplitude"], p["n"], p["steps"]
    ntr, nte = p["train_runs"], p["test_runs"]
    fit, val = slice(0, ntr - p["val_runs"]), slice(ntr - p["val_runs"], ntr)
    train_all = slice(0, ntr)
    folds = pg.parts(ntr, p["folds"])
    lrng = np.random.default_rng([seed, k])                                 # R1's layout stream
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    pushed = sorted(int(v) for v in np.random.default_rng([seed, k, 300]).choice(n, p["pushed"], replace=False))
    actuated = [2 * v + i for v in pushed for i in range(2)]
    i = p["r1_levels"].index(q)
    _, Yq = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))           # S0's training runs
    _, Ytr, Utr = pushed_data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]),
                              np.random.default_rng([seed, k, i, 300]), pushed)           # S3's training runs
    Phi, Gam = sheaf.exact_step_driven(w, P, edges, pushed)
    P0 = rs.initial_covariance(n, p["amplitude"], w.omega0)
    C_all, Qn = rs._observe_and_jolt(4 * n, q)
    tank = rs.Tank.with_ringing(p["traces"], rs.spectral_periods(Yq, axis=1) * p["ring_scale"], p["ring_decay"])
    tank_mus = tuple(tank.mus) + (0j,)                                      # S3's tank (S0's, from S0's runs)
    Yt = torch.from_numpy(Ytr.transpose(0, 2, 3, 1).copy())
    Ut = vertex_commands(Utr, pushed, n, T)
    E = T - 1 - b                                                           # the episode's commands: ticks b .. T-2

    # the graph, learned as S3 learned it with a linear readout, and the same graph at the true axes
    spec = pg.Spec.build(n, springs, "diff", 2, p["r"], 0)
    make = lambda: pg.Graph.make(spec, n, 2, T, np.random.default_rng(0), p["reservoir"], tank_mus, share=p["share"],
                                 split=p["split"], hops=2, send="now", mu=float("inf"), commands=True)
    g = start(make(), Yt, fit, b, Ut)
    learn(p, g, Yt, fit, val, folds, b, None, Ut)
    finish(g, Yt, fit, val, b, None, Ut)
    nax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    true_theta = np.arctan2(nax[:, 1], nax[:, 0])
    gt = start(make(), Yt, fit, b, Ut)
    gt.params = pg.at_angles(gt.params, torch.from_numpy(true_theta))
    finish(gt, Yt, fit, val, b, None, Ut)
    models = {}
    for name, gg in (("graph", g), ("true_axes", gt)):
        with torch.no_grad():
            out = gg.forward(Yt, train_all, b, U=Ut)
        lg = ss.linear_graph(gg, out["Rv"])
        keep = ss.commanded(lg, actuated)                   # the copies never pushed: their command tanks stay zero
        at = np.cumsum(keep) - 1
        CN = lg.C * lg.N
        tank_index = np.array([[at[a * CN + j] for j in range(CN)] for a in actuated])
        models[name] = (ss.restrict(lg, keep), ss.innovations(Yt, out["yhat"], b), tank_index)
    angle = float(np.median(np.degrees(np.abs(pg.wrap(pg.angles(g.params).detach().numpy() - true_theta)))))

    # the goals' bodies: held (a neighbour of a pushed body), hidden (neither pushed nor held)
    grng = np.random.default_rng([seed, k, 720])
    near = sorted({v for e in springs for v in e if v not in pushed and set(e) & set(pushed)})
    held = int(grng.choice(near))
    phi = grng.uniform(0.0, 2 * np.pi)
    hidden = int(grng.choice([v for v in range(n) if v not in pushed and v != held]))
    goals = {"still": np.zeros(2 * n), "hold": np.zeros(2 * n)}
    goals["hold"][2 * held:2 * held + 2] = p["amplitude"] * np.array([np.cos(phi), np.sin(phi)])

    # the runs controlled: their own streams (initial states, jolts, sense noise), the same for every controller
    def runs_of(count, stream):
        r = np.random.default_rng([seed, k, i, stream])
        x0 = sphere.initial_states(n, count, p["amplitude"], r, w.omega0)
        return x0, r.normal(0.0, np.sqrt(q), (count, T, 2 * n)), r.normal(0.0, sigma, (count, T, 2 * n))
    test = runs_of(nte, 710)
    own = runs_of(p["habit_runs"], 711)
    prior = p["amplitude"] ** 2 + sigma**2
    rows, seconds, arrays = [], {}, {}
    tick = started

    def clock(what):
        nonlocal tick
        seconds[what] = seconds.get(what, 0.0) + time.time() - tick
        tick = time.time()
    clock("learning")
    for band in ("full", "hidden"):
        sensed = np.ones(2 * n, bool)
        if band == "hidden":
            sensed[2 * hidden:2 * hidden + 2] = False
        sc = np.flatnonzero(sensed)
        Wg = np.eye(len(sc))
        gains = {name: ss.gains(m[0], sensed, m[1], prior, T) for name, m in models.items()}
        clock("filter gains")
        for goal, rho in [(g, r) for g in goals for r in p["rhos"]]:
            xstar, Rc = goals[goal], rho * np.eye(len(actuated))
            res = {}
            run = lambda ctrl, runs=test: simulate(Phi, Gam, runs[0], runs[1], runs[2], ctrl)
            shown = k == 0 and q == p["main_q"] and band == "full" and rho == p["rhos"][0]

            def score(tp, arm=None, sc=sc, xstar=xstar, rho=rho, shown=shown, goal=goal):
                if shown and arm in ("open", "lqg", "graph", "habit"):     # one test run, for the notebook
                    arrays[f"{goal}/{arm}/tilts"], arrays[f"{goal}/{arm}/pushes"] = tp[0][0], tp[1][0]
                return cost(tp[0], tp[1], b, sc, xstar, rho)
            res["open"] = score(run(lambda t, y: np.zeros((nte, len(actuated)))), "open")
            sched = ct.backward(Phi, Gam, np.zeros(4 * n), *ct.goal_terms(C_all[sensed], Wg, xstar[sensed]), Rc, E)
            for h in [None, *p["horizons"]]:
                res["lqg" if h is None else f"lqg_{h}"] = score(run(true_controller(
                    Phi, Gam, C_all[sensed], Qn, sigma**2, P0, T, nte, sensed, sched, b, h)), "lqg" if h is None else None)
            clock("lqg")
            for name, m in models.items():
                lg = m[0]
                F, B, c, _ = ct.control_form(lg, actuated)
                Gs = np.zeros((len(sc), lg.S + lg.Q))
                Gs[np.arange(len(sc)), lg.S + sc] = 1.0
                sched = ct.backward(F, B, c, *ct.goal_terms(Gs, Wg, xstar[sensed]), Rc, E, ct.tank_structure(lg))
                clock("planning")
                for h in [None, *p["horizons"]] if name == "graph" else [None]:
                    res[name if h is None else f"{name}_{h}"] = score(run(graph_controller(
                        m, sensed, gains[name], T, nte, actuated, b, sched, h)), name if h is None else None)
                clock("closed loop")
                if name != "graph":
                    continue
                rec = []
                run(graph_controller(m, sensed, gains[name], T, p["habit_runs"], actuated, b, sched, record=rec), own)
                wh, lam, rel = fit_habit(rec, p["habit_runs"] - p["habit_val_runs"], p["habit_ridges"])
                res["habit"] = score(run(graph_controller(m, sensed, gains[name], T, nte, actuated, b, habit=wh)),
                                     "habit")
                res["habit_fit"] = {"ridge": lam, "held_out_relative_error": rel}
                clock("habit")
            costs = {a: v for a, v in res.items() if not isinstance(v, dict)}
            over = {a: v / res["lqg"] for a, v in costs.items()}
            share = {a: (res["open"] - v) / (res["open"] - res["lqg"]) for a, v in costs.items()}
            rows.append({"layout": k, "q": q, "band": band, "goal": goal, "rho": rho, "pushed": pushed, "held": held,
                         "hidden": hidden if band == "hidden" else None, "cost": res, "over_lqg": over,
                         "share_of_gain": share, "angle_deg": angle,
                         "state_size": models["graph"][0].S + models["graph"][0].Q, "seconds": dict(seconds)})
            print(f"layout {k} q {q:g} {band} {goal} rho {rho:g}: open/lqg {over['open']:.3f} | " + ", ".join(
                f"{a} {over[a]:.4f} ({100 * share[a]:.1f}%)" for a in over if a not in ("open", "lqg")), flush=True)
    if arrays:
        arrays["example/burn"], arrays["example/held"] = np.array(b), np.array(held)
    return rows, arrays


def run(cfg: dict, seed: int):
    torch.set_num_threads(os.cpu_count() or 1)
    p = cfg["s7"]
    rows, arrays = [], {}
    for k in range(p["layouts"]):
        for q in p["levels"]:
            r, a = finished((k, q), lambda k=k, q=q: setting(cfg, seed, k, q))
            rows += r
            arrays.update(a)
    summary = {}
    for q in p["levels"]:
        for band, goal, rho in [(a, g, r) for a in ("full", "hidden") for g in ("still", "hold") for r in p["rhos"]]:
            sel = [r for r in rows if r["q"] == q and r["band"] == band and r["goal"] == goal and r["rho"] == rho]
            summary[f"{q}/{band}/{goal}/{rho}"] = {
                "over_lqg": {a: float(np.median([r["over_lqg"][a] for r in sel])) for a in sel[0]["over_lqg"]},
                "share_of_gain": {a: float(np.median([r["share_of_gain"][a] for r in sel]))
                                  for a in sel[0]["share_of_gain"]}}
    return {"rows": rows, "summary": summary, "sigma": p["noise"] * p["amplitude"]}, arrays


if __name__ == "__main__":
    main("s7", run)
