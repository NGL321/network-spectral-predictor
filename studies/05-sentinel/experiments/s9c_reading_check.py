"""S9c, an inspection after the run: why friction cost the sentinel its reading where S8 read it right.

The reading (S8's, from S6), in four steps:

  1. the time-symmetric fit x(t+L) + x(t-L) ~ M x(t) over the sensed channels, the pushes as regressors;
  2. the hidden body counted from what the fit leaves unexplained (its residual), and two channels completed for it,
     tick by tick, from the residual's two leading directions;
  3. the fit again over the completed channels, and its stiffness K;
  4. the parts: the channels split into the two directions of swing, then paired into bodies (the pairing whose
     blocks between bodies come nearest rank one, since a spring pulls along one axis), and each actuator's channel
     the one its pushes move most. The springs and the actuators are named by body, so a wrong pairing takes both.

The fit assumes no friction. With friction gamma the same for every body, x(t) = e^{-gamma t/2} z(t), z a world
without friction (stiffness K - gamma^2/4, pushes scaled by e^{gamma t/2}), so

    a x(t+L) + x(t-L) / a = M' x(t) + (pushes),      a = e^{gamma L dt / 2},

holds exactly, noise aside: S9a's damped time-symmetric fit, its one more number (a) told here rather than fitted.
The friction-blind fit leaves (a - 1/a)/2 of x(t+L) - x(t-L) in its residual, about 2% of the two-sided difference
at 0.1/s with L = 8 ticks, in every channel.

This check rebuilds each S9c layout (the same named random streams, at the main level) and reads it with one thing
changed at a time:

  - the world: S8's (no friction; the same draws) or S9c's;
  - the directions: S8's reading (the balanced pattern nearest the span of the four least-stiff motions) or S8r's (the
    pattern's least stretch, the hidden body's channels free; registered 7 Dec, not yet run);
  - the fit told friction: the damped fit with a told;
  - the hidden body given: its own readings (noisy as any sensed body's) in place of the completion, an oracle no
    reading has;
  - four times the runs: 80 training runs from the same named streams (drawn afresh: not S9c's 20 and 60 more).

Without friction and with S8's reading it reproduces S8's record, and with friction S9c's: every mark and every
residual direction, in all nine layouts.

It prints, for each: the hidden body's two residual directions over the noise; whether the directions, the bodies and
the actuators come out right; and the pairing's margin, the true pairing's score over the best other pairing's (below
1 the true pairing wins; none when no pairing tried is the true one). The springs need the graph learned (minutes);
they are left out.

    python experiments/s9c_reading_check.py            # every layout of S9c's seeds
    python experiments/s9c_reading_check.py 6 0        # seed, layout
"""

import copy
import sys
import time
from contextlib import contextmanager, nullcontext

import numpy as np
import s6_narrow
import s8_sentinel as s8
from common import CONFIGS
from s5_scratch import pairings

from nsp import config

# each way: (label, what it changes from S9c's reading)
WAYS = {"none": ("no friction: S8's reading (S8)", {"friction": False}),
        "none_hidden": ("no friction: S8's reading, the hidden body given", {"friction": False, "hidden": True}),
        "none_stretch": ("no friction: S8r's directions", {"friction": False, "stretch": True}),
        "friction": ("friction: S8's reading (S9c)", {}),
        "stretch": ("friction: S8r's directions", {"stretch": True}),
        "stretch_told": ("S8r's directions, the fit told friction", {"stretch": True, "told": True}),
        "stretch_hidden": ("S8r's directions, the hidden body given", {"stretch": True, "hidden": True}),
        "stretch_both": ("S8r's directions, the fit told and the body given", {"stretch": True, "told": True,
                                                                               "hidden": True}),
        "stretch_more": ("S8r's directions, four times the runs", {"stretch": True, "runs": 4})}


@contextmanager
def hidden_given(Yh, lag):
    """The completion replaced by the hidden body's own readings Yh (runs, T, 2)."""
    complete0 = s8.complete

    def complete(Ys, R, Vt, h, lag_, starts, U=None):
        Yc = np.concatenate([Ys[:, lag:-lag], Yh[:, lag:-lag]], 2)
        Mc = s6_narrow.lagged(Yc, lag, U[:, lag:-lag])[0]
        return Yc, float(np.linalg.norm(Mc - Mc.T) / np.linalg.norm(Mc))

    s8.complete = complete
    try:
        yield
    finally:
        s8.complete = complete0


@contextmanager
def damped_fit(a):
    """The reading's fit as the damped time-symmetric one, a x(t+L) + x(t-L)/a ~ M x(t) (a = 1: as it stands)."""
    lagged0, residual0 = s6_narrow.lagged, s8.residual

    def lagged(Y, lag, U=None):
        c, T = Y.shape[2], Y.shape[1]
        X, Z = Y[:, lag:-lag], a * Y[:, 2 * lag:] + Y[:, :-2 * lag] / a
        if U is None:
            M = np.linalg.lstsq(X.reshape(-1, c), Z.reshape(-1, c), rcond=None)[0].T
            return M, Z - X @ M.T
        m = U.shape[2]
        A = np.concatenate([X] + [U[:, lag + j:T - lag + j] for j in range(-lag, lag)], 2)
        coef = np.linalg.lstsq(A.reshape(-1, A.shape[2]), Z.reshape(-1, c), rcond=None)[0].T
        return coef[:, :c], Z - A @ coef.T, coef[:, c:].reshape(c, 2 * lag, m).transpose(1, 0, 2)

    def residual(Y, U, M, H, lag):
        T = Y.shape[1]
        R = (a * Y[:, 2 * lag:] + Y[:, :-2 * lag] / a) - Y[:, lag:-lag] @ M.T
        for j in range(-lag, lag):
            R = R - U[:, lag + j:T - lag + j] @ H[j + lag].T
        return R

    s6_narrow.lagged = s8.lagged = lagged
    s8.residual = residual
    try:
        yield
    finally:
        s6_narrow.lagged, s8.lagged, s8.residual = lagged0, lagged0, residual0


def read(cfg, seed, k, way):
    """One layout read one way (a key of WAYS): the reading's marks as S8's run grades them, and the pairing's
    margin."""
    f = WAYS[way][1]
    c_ = copy.deepcopy(cfg)
    gamma = float(c_["world"]["gamma"])
    if not f.get("friction", True):
        c_["world"]["gamma"] = 0.0
    p = c_["s9c"]
    p["train_runs"] *= f.get("runs", 1)
    if f.get("stretch"):
        p["directions"] = "stretch"
    w = config.world_from(c_)
    ntr, lag, n = p["train_runs"], p["lag"], p["n"]
    fit, train_all = slice(0, ntr - p["val_runs"]), slice(0, ntr)
    world = s8.layout_world(p, w, seed, k, p["main_q"])
    Ych, Uact, tilts, perm, hidden = world["Ych"], world["Uact"], world["tilts"], world["perm"], world["hidden"]
    c = Ych.shape[2]
    a = np.exp(gamma * lag * w.dt / 2) if f.get("told") else 1.0
    Yh = world["Y"].reshape(len(world["Y"]), p["steps"], 2 * n)[:, :, 2 * hidden:2 * hidden + 2]
    with damped_fit(a), (hidden_given(Yh[train_all], lag) if f.get("hidden") else nullcontext()):
        st = s8.read_structure(p, Ych[train_all], Uact[train_all], fit, lag, w.dt)
    out = {"way": way, "seed": seed, "layout": k, "count": st["count"], "sv": st["singular_over_noise"][:2]}
    if st["count"] != 1:
        return out
    # the marks, as s8_sentinel.setting grades them
    owner = [tilts[perm[j]] // 2 for j, _ in st["bodies"][:-1]] + [hidden]
    true_bodies = sorted(tuple(sorted(j for j in range(c) if tilts[perm[j]] // 2 == v)) for v in range(n) if v != hidden)
    world_act = [(v, d) for v in world["pushed"] for d in range(2)]
    found_act = [(owner[cp // 2], cp % 2) for cp in st["act_copy"]]
    ha, hb = st["halves"]
    dir_a = tilts[perm[ha[0]]] % 2
    out.update({"directions": len({tilts[perm[j]] % 2 for j in ha}) == 1,
                "bodies": sorted(tuple(sorted(bd)) for bd in st["bodies"][:-1]) == true_bodies,
                "actuators": all(fv == v and (fd == d if dir_a == 0 else fd == 1 - d)
                                 for (fv, fd), (v, d) in zip(found_act, world_act)),
                "asymmetry": st["asymmetry"]})
    # the pairing's margin: the true pairing's score over the best other's
    scored = pairings(st["K"][:c, :c], ha, hb)
    is_true = lambda bodies: sorted(tuple(sorted(bd)) for bd in bodies) == true_bodies
    true_score = [s for s, bd in scored if is_true(bd)]
    other = min(s for s, bd in scored if not is_true(bd))
    out["margin"] = true_score[0] / other if true_score else None
    return out


def right(r):
    """All three marks right (the count, of one hidden body, first)."""
    return r["count"] == 1 and all(r[key] for key in ("directions", "bodies", "actuators"))


def row_text(r):
    sv = f"{r['sv'][0]:5.2f} {r['sv'][1]:5.2f}"
    if r["count"] != 1:
        return f"{sv}  count {r['count']}"
    marks = "".join("✓" if r[key] else "✗" for key in ("directions", "bodies", "actuators"))
    return f"{sv}  {marks}  " + ("  —" if r["margin"] is None else f"{r['margin']:5.2f}")


def check(cfg, layouts=None):
    """Every layout read every way: {way: [result per layout]}."""
    p = cfg["s9c"]
    layouts = layouts or [(s, k) for s in cfg["run"]["seeds"] for k in range(p["layouts"])]
    return {way: [read(cfg, s, k, way) for s, k in layouts] for way in WAYS}


def main():
    cfg = config.load(CONFIGS / "s9c.toml")
    args = sys.argv[1:]
    t0 = time.time()
    res = check(cfg, [(int(args[0]), int(args[1]))] if len(args) == 2 else None)
    print("the hidden body's two residual directions over the noise | directions, bodies, actuators (✓ right) | the "
          "pairing's margin (the true pairing's score ÷ the best other's: below 1 the true one wins)")
    for way, rs in res.items():
        print(f"\n{WAYS[way][0]}: {sum(right(r) for r in rs)} of {len(rs)} read right")
        for r in rs:
            print(f"  {r['seed']}·{r['layout']}  {row_text(r)}")
    print(f"\n{'':<44}" + " ".join(f"{r['seed']}·{r['layout']}" for r in res["none"]))
    for way, rs in res.items():
        print(f"{WAYS[way][0]:<44}" + " ".join(f"{'✓' if right(r) else '✗':^3}" for r in rs)
              + f"   {sum(right(r) for r in rs)}")
    print(f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
