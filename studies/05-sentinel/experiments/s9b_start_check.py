"""S9b, an inspection after the run: where S0's learner goes wrong in a damped world, the start or the steps.

S0's learner starts every edge from a closed-form fit (`pg.granger_init`: one joint least-squares fit predicts each
vertex's next reading from its own reservoir and from its differences to its neighbours, one 2 x 2 block per pair;
an edge reads along its block's top singular vector) and then takes 60 Adam steps on the cross-fitted energy. Adam's
steps are about 0.2 degrees each (S0's estimate), so 60 of them turn an edge by some 12 degrees at most: an edge that
starts further off than that cannot come back within the budget, whatever the energy says.

This check rebuilds each S9b setting up to its start (the same named random streams; S0's own at friction 0) and
prints, against the springs' true axes:

  - the start's angle errors (median and worst over the eight springs, and how many start more than 12 degrees off);
  - how clearly each block names one direction: its second singular value over its first (0 for a block that pulls
    along one axis only, 1 for one that pulls equally along both), median over the springs;
  - from the run's own results: the learned edges' angle errors, the furthest any edge turned in its 60 steps
    (learned angle against start angle), and both arms' error over the exact filter;
  - with `--energy`, the start's cross-fitted energy with the ridges chosen as the run chose them, beside the value the
    run recorded as its first step (a check that the start rebuilt is the run's).

    python experiments/s9b_start_check.py                       # every setting of S9b's seeds, frictions 0, 0.1, 0.3
    python experiments/s9b_start_check.py 0 1 1e-8 0.3          # seed, layout, level, friction (one setting)
    python experiments/s9b_start_check.py --energy 0 1 1e-8 0.3  # and its start's energy against the run's record
"""

import copy
import json
import sys
import time

import numpy as np
import torch
from common import CONFIGS, RESULTS
from g1_memory import data, tank_reference
from g4_readout import READOUTS

from nsp import config, sheaf
from nsp import pgraph as pg

REACH_DEG = 12.0          # 60 Adam steps of about 0.2 degrees (S0's estimate)


def start(cfg, seed, k, q, g, energy=False):
    """S9b's setting (S0's at friction 0) up to the closed-form start: its angles (degrees off the true axes, signed),
    its blocks' singular-value ratios and, with `energy`, its cross-fitted energy as `pg.train_crossfit` first
    records it."""
    c = copy.deepcopy(cfg)
    c["world"]["gamma"] = g
    p = c["s9b"]
    w = config.world_from(c)
    b, n, T = p["burn"], p["n"], p["steps"]
    ntr = p["train_runs"]
    fit = slice(0, ntr - p["val_runs"])
    lrng = np.random.default_rng([seed, k])
    P = sheaf.layout(n, lrng, p["box"], p["min_sep"])
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), p["chords"], lrng)
    springs = [tuple(sorted(e)) for e in edges]
    i = p["r1_levels"].index(q)
    _, Ytr = data(w, P, edges, p, q, ntr, np.random.default_rng([seed, k, i, 0]))
    _, Yte = data(w, P, edges, p, q, p["test_runs"], np.random.default_rng([seed, k, i, 1]))
    _, mus = tank_reference(P, edges, Ytr, Yte, b, p)
    Yt = torch.from_numpy(Ytr.transpose(0, 2, 3, 1).copy())                 # the training runs, (runs, n, 2, T)
    start_mu, tried = READOUTS["default"]
    spec = pg.Spec.build(n, springs, "diff", 2, p["r"], 0)
    nax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    true_theta = np.arctan2(nax[:, 1], nax[:, 0])
    grng = np.random.default_rng([seed, k, i, 100 + p["g1_variants"].index("tied")])
    g0 = pg.Graph.make(spec, n, 2, T, grng, p["reservoir"], tuple(mus) + (0j,), share=p["share"], split=p["split"],
                       hops=2, send="now", mu=start_mu)
    g0.lam = 1e-8
    M = pg.granger_blocks(g0, Yt, fit, b)
    params = pg.granger_init(g0, Yt, fit, b, grng, blocks=M)
    off = np.degrees(pg.wrap(pg.angles(params).numpy() - true_theta))
    ratio = []
    for a, bb in spec.ends:
        S = np.linalg.svd(0.5 * (M[(int(bb), int(a))] + M[(int(a), int(bb))]), compute_uv=False)
        ratio.append(float(S[1] / S[0]))
    e0 = None
    if energy:                                  # as train_crossfit's first step: ridges chosen, then the energy
        gc = copy.copy(g0)
        gc.params, gc.lam, gc.mu = params, 1e-8, start_mu
        folds = pg.parts(ntr, p["folds"])
        pg.select_ridge_crossfit(gc, Yt, folds, b, pg.RIDGES, tried, p["stride"])
        with torch.no_grad():
            e0 = float(pg.crossfit_energy(gc, Yt, folds, b, params, p["stride"]))
    return off, np.array(ratio), e0


def learned(seed, k, q, g):
    """From the run's own results: the learned angles (degrees, signed), the recorded start energy, and both arms'
    error over the exact filter (S0's results at friction 0)."""
    name, sel = ("s0", lambda r: True) if g == 0 else ("s9b", lambda r: float(r["friction"]) == float(g))
    m = json.loads((RESULTS / name / f"seed-{seed}" / "metrics.json").read_text())
    row = next(r for r in m["rows"] if r["layout"] == k and float(r["q"]) == float(q) and sel(r))
    a = row["arms"]
    return (np.array(a["crossfit"]["angle_deg"]), a["crossfit"]["curve"][0], a["crossfit"]["over_exact"],
            a["true"]["over_exact"])


def turn(a, b):
    """The angle between two edge directions, degrees, folded as edges are (an edge and its negative are the same)."""
    return np.abs((np.asarray(a) - np.asarray(b) + 90.0) % 180.0 - 90.0)


def main():
    cfg = config.load(CONFIGS / "s9b.toml")
    torch.set_num_threads(1)
    p = cfg["s9b"]
    args = [x for x in sys.argv[1:] if x != "--energy"]
    energy = "--energy" in sys.argv
    if len(args) == 4:
        settings = [(int(args[0]), int(args[1]), float(args[2]), float(args[3]))]
    else:
        settings = [(s, k, q, g) for q in p["levels"] for g in [0.0, *p["frictions"]]
                    for s in cfg["run"]["seeds"] for k in range(p["layouts"])]
    print(f"{'seed':>4} {'lay':>3} {'level':>6} {'fric':>4} | {'start med':>9} {'max':>5} {'>12°':>4} {'s2/s1':>5} | "
          f"{'learned med':>11} {'max':>5} {'turned':>6} | {'learned':>7} {'true':>6}"
          + ("  | start energy: rebuilt / recorded" if energy else ""))
    for s, k, q, g in settings:
        t0 = time.time()
        off, ratio, e0 = start(cfg, s, k, q, g, energy)
        ang, e0_run, over_l, over_t = learned(s, k, q, g)
        a, la = np.abs(off), np.abs(ang)
        print(f"{s:>4} {k:>3} {q:>6.0e} {g:>4} | {np.median(a):9.3f} {a.max():5.1f} {int((a > REACH_DEG).sum()):>4} "
              f"{np.median(ratio):5.3f} | {np.median(la):11.3f} {la.max():5.1f} {turn(ang, off).max():6.1f} | "
              f"{over_l:7.3f} {over_t:6.3f}"
              + (f"  | {e0:.6e} / {e0_run:.6e} ({e0 / e0_run - 1:+.1e})" if energy else "")
              + f"   {time.time() - t0:4.0f} s", flush=True)


if __name__ == "__main__":
    main()
