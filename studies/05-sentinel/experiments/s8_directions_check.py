"""S8, an inspection after the run: why did seed 6's layout 2 misread the directions while reading the bodies, the
springs and the actuators right?

The directions are read (S5, S6) as the balanced +-1 pattern on the sensed channels nearest the span of the completed
coupling's four least-moved motions: a shift of every body along one direction stretches no spring, and with six
bodies on eight springs the free motions are exactly four (two shifts, the turn, one mechanism). This check rebuilds
S8's runs for one seed (the same named random streams), reads each layout as S8 does up to the directions, and
prints, against the truth:

  - whether the found halves are the true ones, and the bodies with a channel in the wrong half;
  - the patterns' distances to the estimated span (found, runner-up, true) and the true pattern's rank;
  - the same search on the true coupling (the geometry alone);
  - the bottom of the estimated and the true coupling's spectrum, and the angles between the estimated span and the
    true free motions on the sensed channels;
  - an alternative score: each pattern's least stretch |C [v; h]| over the hidden channels h, ranked;

then, per layout, how nearly free the world's fifth motion is (its stiffness over the sixth's), and a tally of both
scores against the truth. Seeds past 8 are layouts no stage has used: a test of the alternative on unseen layouts.

    python experiments/s8_directions_check.py            # seed 6's layouts
    python experiments/s8_directions_check.py 6 7 8      # S8's seeds
    python experiments/s8_directions_check.py 9 10 11    # unseen layouts
"""

import itertools
import sys

import numpy as np
from common import CONFIGS
from s6_narrow import complete, directions_completed, hidden_count, lagged, stiffness
from s8_sentinel import layout_world, residual

from nsp import config, sheaf


def patterns(c):
    """The balanced +-1 patterns with channel 0 in half a, as half a's channels."""
    return [(0, *rest) for rest in itertools.combinations(range(1, c), c // 2 - 1)]


def span_distance(C, c, half):
    """The pattern's distance to the span of C's four least-moved motions on the sensed channels (S5's score)."""
    E = np.linalg.eigh(C)[1][:c, :4]
    v = -np.ones(c)
    v[list(half)] = 1.0
    return float(np.linalg.norm(E @ np.linalg.lstsq(E, v, rcond=None)[0] - v) / np.linalg.norm(v))


def least_stretch(C, c, half):
    """The smallest stretch the pattern's shift causes, the hidden channels free: min over h of |C [v; h]| / |v|."""
    v = -np.ones(c)
    v[list(half)] = 1.0
    A, b = C[:, c:], C[:, :c] @ v
    return float(np.linalg.norm(b + A @ np.linalg.lstsq(A, -b, rcond=None)[0]) / np.linalg.norm(v))


def rank_of(C, c, half, score):
    scored = sorted((score(C, c, h), h) for h in patterns(c))
    return next(i for i, (_, h) in enumerate(scored) if sorted(h) == sorted(half)) + 1, scored


def main():
    cfg = config.load(CONFIGS / "s8.toml")
    p, w = cfg["s8"], config.world_from(cfg)
    seeds = [int(a) for a in sys.argv[1:]] or [6]
    q, lag, n, ntr = p["main_q"], p["lag"], p["n"], p["train_runs"]
    fit, train_all = slice(0, ntr - p["val_runs"]), slice(0, ntr)
    tally = {"S5's reading": 0, "least stretch": 0}
    for seed in seeds:
        for k in range(p["layouts"]):
            world = layout_world(p, w, seed, k, q)
            Ych, Uact = world["Ych"][train_all], world["Uact"][train_all]
            tilts, perm, hidden = world["tilts"], world["perm"], world["hidden"]
            c = Ych.shape[2]
            # S8's reading, up to the directions (read_structure's first lines)
            M, R, H = lagged(Ych[fit], lag, Uact[fit])
            _, _, _, Vt = hidden_count(R, p["rank_factor"])
            Yc, _ = complete(Ych, residual(Ych, Uact, M, H, lag), Vt, 1, lag, p["starts"], Uact)
            Mc, _, _ = lagged(Yc[fit], lag, Uact[:, lag:-lag][fit])
            K = stiffness(Mc, lag, w.dt)
            C = K - np.linalg.eigvalsh(K).min() * np.eye(c + 2)
            ha, _, d_res, d_next = directions_completed(C, c)
            # the truth in the same channel order, the hidden body's tilts last
            chan = {tilts[perm[j]]: j for j in range(c)}
            true_a = sorted(chan[t] for t in chan if t % 2 == tilts[perm[0]] % 2)
            order = [tilts[perm[j]] for j in range(c)] + [2 * hidden, 2 * hidden + 1]
            L = sheaf.sheaf_laplacian(world["P"], world["edges"])
            Kt = (w.omega0**2 * np.eye(2 * n) + w.kappa * L)[np.ix_(order, order)]
            Ct = Kt - np.linalg.eigvalsh(Kt).min() * np.eye(c + 2)
            wrong = sorted({tilts[perm[j]] // 2 for j in set(ha) ^ set(true_a)})   # a channel in the wrong half
            lam = np.linalg.eigvalsh(L)
            print(f"seed {seed} layout {k} (hidden body {hidden}; fifth motion {lam[4] / lam[5]:.1e} as stiff as the "
                  "sixth): directions " + ("right" if sorted(ha) == true_a else f"WRONG for bodies {wrong}"))
            r_true, _ = rank_of(C, c, true_a, span_distance)
            print(f"  distance to the estimated span: found {d_res:.3f}, runner-up {d_next:.3f}, true "
                  f"{span_distance(C, c, true_a):.3f} (ranks {r_true} of {len(patterns(c))})")
            ta, _, t_res, t_next = directions_completed(Ct, c)
            print(f"  on the true coupling: {'right' if sorted(ta) == true_a else 'WRONG'} (distance {t_res:.1e}, "
                  f"runner-up {t_next:.3f})")
            print("  bottom of the spectrum, estimated: " + " ".join(f"{x:.4f}" for x in np.linalg.eigvalsh(C)[:6])
                  + " | true: " + " ".join(f"{x:.1e}" for x in np.linalg.eigvalsh(Ct)[:6]))
            Qa = np.linalg.qr(np.linalg.eigh(C)[1][:c, :4])[0]
            Qb = np.linalg.qr(np.linalg.eigh(Ct)[1][:c, :4])[0]
            cos = np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), -1.0, 1.0)
            print("  angles between the estimated four and the true free motions (deg): "
                  + " ".join(f"{np.degrees(np.arccos(x)):.1f}" for x in cos))
            r_st, scored = rank_of(C, c, true_a, least_stretch)
            print(f"  least stretch instead: the true pattern ranks {r_st}; best {scored[0][0]:.3f}, next "
                  f"{scored[1][0]:.3f}; S5's pick {least_stretch(C, c, ha):.3f}")
            tally["S5's reading"] += sorted(ha) == true_a
            tally["least stretch"] += r_st == 1
    total = len(seeds) * p["layouts"]
    print("directions right: " + ", ".join(f"{a} {v} of {total}" for a, v in tally.items()))


if __name__ == "__main__":
    main()
