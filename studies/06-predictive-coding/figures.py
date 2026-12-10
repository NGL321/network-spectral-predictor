"""Figures and summaries for Part 4's notebooks (the network runs itself). Notebooks call these; every number shown is
computed from the results when the notebook runs."""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from nsp import study, viz

STUDY = Path(__file__).resolve().parent
C = viz.COLORS

DESCRIBE = {
    "world.omega0": "lone pendulum frequency (rad/s)", "world.kappa": "spring stiffness ÷ inertia (1/s²)",
    "world.dt": "sampling step (s)", "world.d": "position coordinates per body (2 = two tilts)",
    "run.seeds": "seeds run: each names three layouts",
    "n": "bodies", "chords": "springs beyond the ring", "box": "pivot box (rod lengths)",
    "min_sep": "closest pivots (rod lengths)", "layouts": "layouts per seed", "amplitude": "initial swing (rad)",
    "noise": "sense noise, as a fraction of the swing", "r1_levels": "R1's rate-noise levels: their places name the "
    "random streams", "levels": "noise levels run: the quietest and the main", "burn": "ticks before scoring",
    "steps": "ticks per run", "train_runs": "training runs", "val_runs": "training runs held out to choose ridges",
    "test_runs": "test runs", "split": "one vertex per body and direction", "reservoir": "vertex reservoirs (R1w's "
    "ringing tank)", "share": "one readout shared by every vertex (the closed form's reference)",
    "r": "channels per edge", "traces": "ringing traces in the tank", "ring_decay": "tank decay (ticks)",
    "ring_scale": "tank periods relative to the spectral peak",
    "step": "the delta rule's normalized step (set on development seed 99)",
    "step_scaled": "the scaled delta rule's step (the same)",
    "passes": "passes through the training runs (P0: one tick at a time; P1b: of learning in the loop)",
    "path": "path readouts: ticks ahead and behind", "rolled": "horizons the whole graph is rolled forward",
    "start_every": "rollouts start every this many ticks after the burn",
    "tied_stride": "the tied path's starts: every this many ticks", "tied_iterations": "L-BFGS iterations on the "
    "tied path's energy",
    "check_L": "the check's window (ticks)", "check_precision": "the check's sensor precision, times 1/σ²",
    "live": "(window L, dynamics' variance as a multiple of the clamped graph's): the arms learned in the loop",
    "contrast_L": "the contrasts' window (ticks)",
    "contrast_passes": "the contrasts' passes",
    "arms": "the arms: (window L, form, steps K) in P1a; in P1c, EM's form, what it learns, its start and evaluations",
    "settings": "(level, bodies unsensed): S2's three",
}
S = study.Study(STUDY, {"p0": "p0_readouts", "p1": "p1_states", "p1b": "p1b_sensors", "p1c": "p1c_em"},
                DESCRIBE)
cfg, ensure_results, ledger = S.cfg, S.ensure_results, S.ledger
log, spread, say = study.log, study.spread, study.say
SEED_MARKERS = ("o", "s", "^", "D", "v")


def setup():
    viz.style()
    plt.rcParams["figure.dpi"] = 100
    warnings.filterwarnings("ignore", message="The figure layout has changed to tight")


def seed_of(run) -> int:
    return int(run["dir"].name.split("-")[1])


def rows(runs, q=None):
    out = [(seed_of(r), row) for r in runs for row in r["metrics"]["rows"]]
    return [(sd, row) for sd, row in out if q is None or float(row["q"]) == float(q)]


def levels(runs):
    """The levels run, the main (louder) one first."""
    return sorted({float(row["q"]) for _, row in rows(runs)}, reverse=True)


def level_name(q):
    return "main" if float(q) == 1e-7 else "quietest"


# --------------------------------------------------------------------------------------------------- P0

P0_ARMS = {"closed": "closed form (shared)", "rls": "recursive least squares, 1 pass",
           "closed_vertex": "closed form, per vertex", "delta_scaled_5": "delta rule, scaled, 5 passes",
           "delta_5": "delta rule, 5 passes", "delta_1": "delta rule, 1 pass",
           "delta_vertex_5": "delta rule per vertex, 5 passes"}
P0_COLOR = {"closed": C["in"], "rls": C["nominal"], "closed_vertex": C["spring"], "delta_scaled_5": C["near"],
            "delta_5": C["out"], "delta_1": C["out"], "delta_vertex_5": C["train"]}


def p0_value(row, arm):
    """An arm's one-tick error over the exact filter's."""
    if arm in ("closed", "closed_vertex", "rls"):
        return row[arm]["one_tick"]
    name, n = arm.rsplit("_", 1)
    return row[name][n]


def p0_learning(runs):
    """Every learning rule's one-tick error over the exact filter's, layout by layout (markers by seed), at each level."""
    qs = levels(runs)
    seeds = sorted({sd for sd, _ in rows(runs)})
    names = list(P0_ARMS)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.5 * len(names) + 2.2), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, arm in enumerate(names):
            for i, sd in enumerate(seeds):
                v = [p0_value(row, arm) for s, row in rows(runs, q) if s == sd]
                ax.scatter(v, np.full(len(v), y + (i - 1) * 0.16), marker=SEED_MARKERS[i], s=22,
                           color=P0_COLOR[arm], alpha=0.8, zorder=3,
                           label=f"seed {sd}" if (y == 0 and ax is np.atleast_1d(axes)[0]) else None)
            med = np.median([p0_value(row, arm) for _, row in rows(runs, q)])
            ax.plot([med, med], [y - 0.35, y + 0.35], color=C["actual"], lw=1.6, zorder=4)
            ax.text(med * 1.08, y + 0.32, f"{med:.3f}", fontsize=8, color=C["actual"], va="bottom")
        ax.set_xscale("log")
        ax.axvline(1.0, color=C["muted"], lw=0.8, ls=":")
        ax.set_title(f"{level_name(q)} level", loc="left", fontsize=10)
        ax.set_xlabel("one-tick error ÷ the exact Kalman filter's (log)")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(names)), [P0_ARMS[a] for a in names])
    ax0.invert_yaxis()
    ax0.legend(loc="upper right", fontsize=8)
    fig.suptitle("Learned one tick at a time, the delta rule stalls far above the closed form; recursive least squares "
                 "is the closed form", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def p0_horizons(runs):
    """Left: the untied forward readouts and the one-step readout rolled forward, over the exact filter's k-tick error
    (medians, both levels). Middle: the backward readouts' error recovering the clean past, over the sense noise.
    Right: the tied path against the one-step readout, rolled forward."""
    qs = levels(runs)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ks = sorted(int(k) for k in rows(runs)[0][1]["forward"])
    for q, ls in zip(qs, ("-", "--")):
        rs_ = [row for _, row in rows(runs, q)]
        fw = [np.median([r["forward"][str(k)] for r in rs_]) for k in ks]
        hs = sorted(int(h) for h in rs_[0]["rolled_one_step"])
        ro = [np.median([r["rolled_one_step"][str(h)] for r in rs_]) for h in hs]
        ti = [np.median([r["tied"]["rolled"][str(h)] for r in rs_]) for h in hs]
        axes[0].plot(ks, fw, ls, color=C["nominal"], marker="o", ms=4, label=f"untied k-tick readout, {level_name(q)}")
        axes[0].plot([h for h in hs if h <= max(ks)], [v for h, v in zip(hs, ro) if h <= max(ks)], ls,
                     color=C["in"], marker="s", ms=4, label=f"one-step readout rolled, {level_name(q)}")
        bk = [[r["backward"][str(k)] for r in rs_] for k in ks]
        axes[1].plot(ks, [np.median(v) for v in bk], ls, color=C["actual"], marker="o", ms=4,
                     label=f"{level_name(q)} (median; bars: range)")
        axes[1].vlines(ks, [min(v) for v in bk], [max(v) for v in bk], color=C["muted"], lw=1)
        axes[2].plot(hs, ro, ls, color=C["in"], marker="s", ms=4, label=f"one-step readout, {level_name(q)}")
        axes[2].plot(hs, ti, ls, color=C["out"], marker="^", ms=4, label=f"tied 8-tick path, {level_name(q)}")
    axes[0].set_xlabel("ticks ahead (k)")
    axes[0].set_ylabel("error ÷ the exact filter's k-tick error")
    axes[0].set_title("Forward: a readout per column, or one rolled", loc="left", fontsize=10)
    axes[1].set_xlabel("ticks behind (k)")
    axes[1].set_ylabel("error recovering the clean past ÷ σ²")
    axes[1].axhline(1.0, color=C["muted"], lw=0.8, ls=":")
    axes[1].set_title("Backward: how much past the tank holds", loc="left", fontsize=10)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xlabel("ticks rolled forward (h)")
    axes[2].set_ylabel("error ÷ the exact filter's h-tick error")
    axes[2].set_title("Tied path against one step, rolled", loc="left", fontsize=10)
    for ax in axes:
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    return fig


def p0_expectations(runs):
    """The registered expectations, counted at each level: rows for `viz.inspection_report`."""
    out = []
    for q in levels(runs):
        rs_ = [row for _, row in rows(runs, q)]
        n, lv = len(rs_), level_name(q)

        def status(k, need):
            return "in" if k >= need else "out"

        k1 = sum(r["closed"]["graph_check"] < 1e-6 for r in rs_)
        out.append({"characteristic": f"(1) {lv}: the rebuilt tanks reproduce the graph's predictions (to 1e-6)",
                    "nominal": f"{n} of {n}", "actual": f"{k1} of {n} (largest {max(r['closed']['graph_check'] for r in rs_):.1e})",
                    "status": status(k1, n)})
        k2 = sum(r["rls"]["max_diff_from_closed"] < 1e-4 and abs(r["rls"]["one_tick"] / r["closed"]["one_tick"] - 1) < 1e-3
                 for r in rs_)
        out.append({"characteristic": f"(2) {lv}: recursive least squares, one pass, is the closed form",
                    "nominal": f"{n} of {n}", "actual": f"{k2} of {n} (weights within "
                    f"{max(r['rls']['max_diff_from_closed'] for r in rs_):.1e})", "status": status(k2, n)})
        k3a = sum(r["delta"]["5"] >= 1.5 for r in rs_)
        k3b = sum(r["delta_vertex"]["5"] > r["delta"]["5"] for r in rs_)
        k3c = sum(r["delta_scaled"]["5"] >= 1.5 for r in rs_)
        k3d = sum(r["conditioning"]["raw"] > 1e10 and r["conditioning"]["scaled"] > 1e10 for r in rs_)
        out.append({"characteristic": f"(3) {lv}: the delta rule stalls (shared, 5 passes, ≥ 1.5×; per vertex worse; "
                    "scaled ≥ 1.5×; inputs' condition number above 1e10)",
                    "nominal": "≥ 7, ≥ 7, ≥ 7, 9 of 9",
                    "actual": f"{k3a}, {k3b}, {k3c}, {k3d} of {n} (shared median "
                    f"{np.median([r['delta']['5'] for r in rs_]):.2f}×; condition median "
                    f"{np.median([r['conditioning']['raw'] for r in rs_]):.0e})",
                    "status": "in" if (k3a >= 7 and k3b >= 7 and k3c >= 7 and k3d == n) else "out"})
        k4 = sum(r["closed_vertex"]["one_tick"] > r["closed"]["one_tick"] for r in rs_)
        out.append({"characteristic": f"(4) {lv}: per vertex in closed form worse than shared", "nominal": "≥ 7 of 9",
                    "actual": f"{k4} of {n} (median {np.median([r['closed_vertex']['one_tick'] for r in rs_]):.3f}×)",
                    "status": status(k4, 7)})
        ks = sorted(int(k) for k in rs_[0]["forward"])
        hs = [h for h in ks if str(h) in rs_[0]["rolled_one_step"]]

        def within(r, hs=hs):
            return all(abs(r["forward"][str(h)] / r["rolled_one_step"][str(h)] - 1) <= 0.01 for h in hs)
        k5 = sum(within(r) for r in rs_)
        out.append({"characteristic": f"(5) {lv}: untied forward readouts within 1% of the one-step readout rolled "
                    f"(k = {', '.join(map(str, hs))})", "nominal": "≥ 7 of 9", "actual": f"{k5} of {n}",
                    "status": status(k5, 7)})
        mono = sum(all(r["backward"][str(k + 1)] <= r["backward"][str(k)] + 1e-9 for k in ks[:-1])
                   and r["backward"][str(max(ks))] < 0.3 for r in rs_)
        out.append({"characteristic": f"(6) {lv}: the backward readouts' error falls with the lag, below 0.3 σ² at "
                    f"{max(ks)} ticks", "nominal": "≥ 7 of 9",
                    "actual": f"{mono} of {n} (at {max(ks)}: median "
                    f"{np.median([r['backward'][str(max(ks))] for r in rs_]):.2f})", "status": status(mono, 7)})
        k7 = sum(abs(r["tied"]["one_tick"] / r["closed"]["one_tick"] - 1) < 0.002
                 and abs(r["tied"]["rolled"]["64"] / r["rolled_one_step"]["64"] - 1) < 0.005 for r in rs_)
        out.append({"characteristic": f"(7) {lv}: the tied path moves one tick < 0.2% and 64 rolled < 0.5%",
                    "nominal": "≥ 7 of 9", "actual": f"{k7} of {n} (energy fell to median "
                    f"{np.median([r['tied']['energy']['end'] for r in rs_]):.5f} of its start)",
                    "status": status(k7, 7)})
    return out


# --------------------------------------------------------------------------------------------------- P1

def p1_settings(runs):
    """The settings run, as (level, bodies hidden): the main level with one hidden first."""
    keys = {(float(row["q"]), int(row["hidden_count"])) for _, row in rows(runs)}
    return sorted(keys, key=lambda k: (k[1], -k[0] if k[0] == 1e-7 else 1))


def p1_rows(runs, q, hc):
    return [(sd, row) for sd, row in rows(runs, q) if int(row["hidden_count"]) == hc]


def p1_name(q, hc):
    return f"{level_name(q)}, {hc} hidden"


def p1_arm(row, form, L, K=0):
    return row["arms"][f"{form}_{L}_{K}"]


def p1_windows(runs):
    """The window's minimum against its length L (L = 0: one-step temporal predictive coding), each layout's error over
    the exact partial filter's, with the graph's own Kalman filter as the line it approaches. One panel per setting."""
    sets = p1_settings(runs)
    Ls = sorted({int(a.split("_")[1]) for _, row in rows(runs) for a in row["arms"] if a.startswith("exact_")})
    pos = {L: i for i, L in enumerate(Ls)}
    seeds = sorted({sd for sd, _ in rows(runs)})
    fig, axes = plt.subplots(1, len(sets), figsize=(4.6 * len(sets), 4.2), sharey=True)
    for ax, (q, hc) in zip(np.atleast_1d(axes), sets):
        rs_ = p1_rows(runs, q, hc)
        for i, sd in enumerate(seeds):
            for j, row in enumerate(r for s, r in rs_ if s == sd):
                x = [pos[L] + (i - 1) * 0.06 for L in Ls]
                v = [p1_arm(row, "exact", L)["ratio"] for L in Ls]
                ax.plot(x, v, "-", color=C["muted"], lw=0.6, alpha=0.6)
                ax.scatter(x, v, marker=SEED_MARKERS[i], s=18, color=C["in"], zorder=3,
                           label=f"seed {sd}" if j == 0 else None)
        med = [np.median([p1_arm(r, "exact", L)["ratio"] for _, r in rs_]) for L in Ls]
        for L, m in zip(Ls, med):
            ax.text(pos[L] + 0.12, m, f"{m:.3f}" if m < 10 else f"{m:.0f}", fontsize=8, color=C["actual"],
                    va="center")
        kal = np.median([r["kalman"]["ratio"] for _, r in rs_])
        ax.axhline(kal, color=C["nominal"], lw=1.2, ls="--", label=f"the graph's Kalman filter (median {kal:.3f})")
        ax.set_yscale("log")
        ax.set_xticks(range(len(Ls)), [f"{L}" if L else "0\n(one step)" for L in Ls])
        ax.set_xlabel("window L (ticks back)")
        ax.set_title(p1_name(q, hc), loc="left", fontsize=10)
        ax.legend(fontsize=7.5, loc="upper right")
    np.atleast_1d(axes)[0].set_ylabel("one-tick error ÷ the exact partial filter's (log)")
    fig.suptitle("Relaxing the energy over a longer window approaches the graph's own Kalman filter; one step does not "
                 "see the hidden body", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def p1_relaxation(runs):
    """Left: K steps of relaxation against the window's minimum at the same L (error units, value units), each layout's
    ratio. Right: the hidden copies' latest estimate, over the sense noise, against the Kalman filter's."""
    sets = p1_settings(runs)
    names = [a.split("_") for a in rows(runs)[0][1]["arms"]]
    arms = [(f, int(L), int(K)) for f, L, K in names if f == "errors"] + \
        [(f, int(L), int(K)) for f, L, K in names if f == "states"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.55 * len(arms) * len(sets) + 2))
    ylabels, y = [], 0
    for q, hc in sets:
        rs_ = [r for _, r in p1_rows(runs, q, hc)]
        for form, L, K in arms:
            v = [p1_arm(r, form, L, K)["ratio"] / p1_arm(r, "exact", L)["ratio"] for r in rs_]
            col = C["in"] if form == "errors" else C["out"]
            axes[0].scatter(v, np.full(len(v), y), s=18, color=col, alpha=0.8, zorder=3)
            axes[0].plot([np.median(v)] * 2, [y - 0.35, y + 0.35], color=C["actual"], lw=1.6)
            axes[0].text(np.median(v), y + 0.38, f"{np.median(v):.4f}", fontsize=7.5, ha="center", va="top")
            ylabels.append(f"{p1_name(q, hc)} · {'error' if form == 'errors' else 'value'} units, L {L}, K {K}")
            y += 1
    axes[0].set_yticks(range(len(ylabels)), ylabels, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xscale("log")
    axes[0].axvline(1.0, color=C["muted"], lw=0.8, ls=":")
    axes[0].set_xlabel("error ÷ the window's minimum at the same L (log)")
    axes[0].set_title("K steps of relaxation against the window's minimum", loc="left", fontsize=10)
    Ls = sorted({int(a.split("_")[1]) for _, row in rows(runs) for a in row["arms"] if a.startswith("exact_")})
    for (q, hc), mk in zip(sets, SEED_MARKERS):
        rs_ = [r for _, r in p1_rows(runs, q, hc)]
        med = [np.median([p1_arm(r, "exact", L)["hidden"] / r["kalman"]["hidden"] for r in rs_]) for L in Ls]
        line, = axes[1].plot(range(len(Ls)), med, "-", marker=mk, ms=5, label=f"{p1_name(q, hc)}: window's minimum")
        eL = [(L, K) for f, L, K in arms if f == "errors"]
        emed = [np.median([p1_arm(r, "errors", L, K)["hidden"] / r["kalman"]["hidden"] for r in rs_]) for L, K in eL]
        axes[1].plot([Ls.index(L) for L, _ in eL], emed, "--", marker=mk, ms=5, mfc="none", color=line.get_color(),
                     label=f"{p1_name(q, hc)}: error units, K {eL[0][1]}")
    axes[1].set_yscale("log")
    axes[1].axhline(1.0, color=C["muted"], lw=0.8, ls=":")
    axes[1].set_xticks(range(len(Ls)), [str(L) for L in Ls])
    axes[1].set_xlabel("window L")
    axes[1].set_ylabel("hidden copies' estimate error ÷ the Kalman filter's (median)")
    axes[1].set_title("The hidden body's own estimate", loc="left", fontsize=10)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


# The registered bounds (PLAN.md, P1a)
P1_ONE_STEP = 10.0                  # (1) one step at least this many times the exact partial filter
P1_KALMAN = {(1e-7, 1): 0.01, (1e-8, 1): 0.02, (1e-7, 2): 0.10}   # (3) L = 256 within this of the Kalman filter
P1_RELAX = 0.01                     # (4) error units within this of their window's minimum
P1_HIDDEN = {(1e-7, 1): 1.1, (1e-8, 1): 1.1, (1e-7, 2): 3.0}      # (6) hidden estimate at L = 256 within this factor
P1_SLOW = 2.0                       # (7) error units' hidden estimate at the longest L at least this factor worse


def p1_expectations(runs):
    """The registered expectations, counted per setting: rows for `viz.inspection_report`."""
    out = []
    Ls = sorted({int(a.split("_")[1]) for _, row in rows(runs) for a in row["arms"] if a.startswith("exact_")})
    long, mids = max(Ls), [L for L in Ls if L > 0]
    for q, hc in p1_settings(runs):
        rs_ = [r for _, r in p1_rows(runs, q, hc)]
        n, nm = len(rs_), p1_name(q, hc)

        def status(k, need):
            return "in" if k >= need else "out"

        one = [p1_arm(r, "exact", 0)["ratio"] for r in rs_]
        k1 = sum(v >= P1_ONE_STEP for v in one)
        out.append({"characteristic": f"(1) {nm}: one step (L = 0) at least {P1_ONE_STEP:g}× the exact partial filter",
                    "nominal": f"{n} of {n}", "actual": f"{k1} of {n} (median {np.median(one):.0f}×)",
                    "status": status(k1, n)})
        k2 = sum(all(p1_arm(r, "exact", a)["ratio"] > p1_arm(r, "exact", b)["ratio"] for a, b in itertools.pairwise(mids))
                 for r in rs_)
        out.append({"characteristic": f"(2) {nm}: the window's minimum falls as L grows ({', '.join(map(str, mids))})",
                    "nominal": "≥ 8 of 9", "actual": f"{k2} of {n}", "status": status(k2, 8)})
        tol = P1_KALMAN[(q, hc)]
        gap = [p1_arm(r, "exact", long)["ratio"] / r["kalman"]["ratio"] - 1 for r in rs_]
        k3 = sum(g <= tol for g in gap)
        out.append({"characteristic": f"(3) {nm}: at L = {long}, within {tol:.0%} of the graph's Kalman filter",
                    "nominal": "≥ 7 of 9", "actual": f"{k3} of {n} (median {np.median(gap):+.2%}, worst "
                    f"{max(gap):+.2%})", "status": status(k3, 7)})
        eL = sorted(int(a.split("_")[1]) for a in rs_[0]["arms"] if a.startswith("errors_"))
        eK = {int(a.split("_")[1]): int(a.split("_")[2]) for a in rs_[0]["arms"] if a.startswith("errors_")}
        rel = {L: [p1_arm(r, "errors", L, eK[L])["ratio"] / p1_arm(r, "exact", L)["ratio"] - 1 for r in rs_]
               for L in eL}
        if hc == 1:      # within the bound at every L
            k4 = sum(all(rel[L][i] <= P1_RELAX for L in eL) for i in range(n))
            what = f"within {P1_RELAX:.0%} of their window's minimum at L = {', '.join(map(str, eL))}"
        else:            # within it at the shorter L, short of it at the longest
            k4 = sum(all(rel[L][i] <= P1_RELAX for L in eL[:-1]) and rel[eL[-1]][i] > P1_RELAX for i in range(n))
            what = (f"within {P1_RELAX:.0%} of their window's minimum at L = {', '.join(map(str, eL[:-1]))}, "
                    f"more than {P1_RELAX:.0%} short at L = {eL[-1]}")
        out.append({"characteristic": f"(4) {nm}: error units, {eK[eL[0]]} steps a tick, {what}",
                    "nominal": "≥ 7 of 9", "actual": f"{k4} of {n} (medians " + ", ".join(
                        f"L {L}: {np.median(rel[L]):+.2%}" for L in eL) + ")", "status": status(k4, 7)})
        sa = next(a for a in rs_[0]["arms"] if a.startswith("states_"))
        _, sL, sK = sa.split("_")
        k5 = sum(r["arms"][sa]["ratio"] > p1_arm(r, "errors", int(sL), eK[int(sL)])["ratio"] for r in rs_)
        out.append({"characteristic": f"(5) {nm}: value units ({sK} steps) worse than error units ({eK[int(sL)]}) "
                    f"at L = {sL}", "nominal": "≥ 7 of 9",
                    "actual": f"{k5} of {n} (value units' median {np.median([r['arms'][sa]['ratio'] for r in rs_]):.3f})",
                    "status": status(k5, 7)})
        hid = [p1_arm(r, "exact", long)["hidden"] / r["kalman"]["hidden"] for r in rs_]
        f6 = P1_HIDDEN[(q, hc)]
        k6 = sum(h <= f6 for h in hid)
        out.append({"characteristic": f"(6) {nm}: the hidden copies' estimate at L = {long} within {f6:g} times the "
                    "Kalman filter's error", "nominal": "≥ 7 of 9",
                    "actual": f"{k6} of {n} (median {np.median(hid):.3f}×, Kalman's median "
                    f"{np.median([r['kalman']['hidden'] for r in rs_]):.2f} σ²)", "status": status(k6, 7)})
        slow = [p1_arm(r, "errors", eL[-1], eK[eL[-1]])["hidden"] / p1_arm(r, "exact", eL[-1])["hidden"] for r in rs_]
        k7 = sum(v >= P1_SLOW for v in slow)
        out.append({"characteristic": f"(7) {nm}: error units' hidden estimate at L = {eL[-1]} at least {P1_SLOW:g} "
                    "times their window minimum's", "nominal": "≥ 7 of 9",
                    "actual": f"{k7} of {n} (median {np.median(slow):.1f}×)", "status": status(k7, 7)})
    return out


# --------------------------------------------------------------------------------------------------- P1b

P1B_ARMS = {"live_32_1": ("learned in the loop, L 32, c 1", C["in"], "-"),
            "live_32_0.6": ("learned in the loop, L 32, c 0.6", C["nominal"], "-"),
            "live_16_1": ("learned in the loop, L 16, c 1", C["near"], "-"),
            "committed": ("learned from the committed states", C["out"], "--"),
            "measured": ("precision re-measured from point errors", C["train"], "--")}


def p1b_passes(runs):
    """Top: each arm's one-tick error over the exact filter's, pass by pass (pass 0: inference alone), medians over the
    layouts with their range, on a log scale. Bottom: the arms learned in the loop alone, zoomed, against the clamped
    graph's median. One column per level."""
    qs = levels(runs)
    fig, axes = plt.subplots(2, len(qs), figsize=(13, 8.2), squeeze=False)
    for col, q in enumerate(qs):
        rs_ = [r for _, r in rows(runs, q)]
        cl = np.median([r["clamped"] for r in rs_])
        for row, arms in ((0, list(P1B_ARMS)), (1, [a for a in P1B_ARMS if a.startswith("live_")])):
            ax = axes[row, col]
            for arm in arms:
                if arm not in rs_[0]["arms"]:
                    continue
                lab, colr, ls = P1B_ARMS[arm]
                V = np.array([r["arms"][arm]["ratios"] for r in rs_])
                x = np.arange(V.shape[1])
                lo = 1 if row == 1 else 0                     # the zoom starts after inference alone
                ax.plot(x[lo:], np.median(V, 0)[lo:], ls, color=colr, marker="o", ms=4, label=lab)
                ax.fill_between(x[lo:], V.min(0)[lo:], V.max(0)[lo:], color=colr, alpha=0.10, lw=0)
            ax.axhline(cl, color=C["actual"], lw=1.2, ls=":", label=f"clamped (median {cl:.4f})")
            if row == 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
                ax.yaxis.set_minor_formatter(mticker.FormatStrFormatter("%.2f"))
                ax.set_title(f"{level_name(q)} level, every arm (log)", loc="left", fontsize=10)
            else:
                ax.set_title(f"{level_name(q)} level, learned in the loop (zoom)", loc="left", fontsize=10)
            ax.set_xticks(range(max(len(r["arms"][a]["ratios"]) for r in rs_ for a in r["arms"])))
            ax.legend(fontsize=7.5, loc="upper left" if row == 0 else "upper right")
        axes[1, col].set_xlabel("pass (0: inference alone, the readout fitted to readings)")
    for row in range(2):
        axes[row, 0].set_ylabel("one-tick error ÷ the exact filter's")
    fig.suptitle("Sensor edges of finite precision: the readout relearned in the loop, pass by pass", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout()
    return fig


def p1b_expectations(runs):
    """The registered expectations, counted per level: rows for `viz.inspection_report`."""
    out = []
    qs = levels(runs)
    by = {q: [r for _, r in rows(runs, q)] for q in qs}
    lives = [a for a in by[qs[0]][0]["arms"] if a.startswith("live_")]

    def status(k, need):
        return "in" if k >= need else "out"

    for q in qs:
        rs_, lv = by[q], level_name(q)
        n = len(rs_)
        dev = [abs(r["arms"]["check"]["ratios"][-1] / r["clamped"] - 1) for r in rs_]
        k1 = sum(d < 1e-3 for d in dev)
        out.append({"characteristic": f"(1) {lv}: the check (π_s = 10⁴/σ²) reproduces the clamped graph within 0.1%",
                    "nominal": f"{n} of {n}", "actual": f"{k1} of {n} (worst {max(dev):.2%})", "status": status(k1, n)})
        k2 = sum(all(r["arms"][a]["ratios"][0] > r["clamped"] for a in lives) for r in rs_)
        out.append({"characteristic": f"(2) {lv}: inference alone is worse than the clamped graph",
                    "nominal": f"{n} of {n}", "actual": f"{k2} of {n} (median pass 0, L 32 c 1: "
                    f"{np.median([r['arms'][lives[0]]['ratios'][0] for r in rs_]):.3f})", "status": status(k2, n)})
        conv = sum(all(abs(r["arms"][a]["ratios"][-1] / r["arms"][a]["ratios"][-2] - 1) < 2e-3 for a in lives)
                   for r in rs_)
        out.append({"characteristic": f"(5) {lv}: converged, the last two passes within 0.2%, every live arm",
                    "nominal": "≥ 7 of 9", "actual": f"{conv} of {n}", "status": status(conv, 7)})
    quiet, mainq = min(qs), max(qs)
    rs_ = by[quiet]
    n = len(rs_)
    beat = {a: sum(r["arms"][a]["ratios"][-1] < r["clamped"] for r in rs_) for a in lives}
    out.append({"characteristic": "(3a) quietest: learning in the loop beats the clamped graph, at each (L, c)",
                "nominal": "≥ 7 of 9 each", "actual": ", ".join(f"{a.replace('live_', '')}: {k}" for a, k in beat.items()),
                "status": "in" if min(beat.values()) >= 7 else "out"})
    frac = [(r["arms"]["live_32_0.6"]["ratios"][-1] - 1) / (r["clamped"] - 1) for r in rs_]
    k3 = sum(f <= 0.75 for f in frac)
    out.append({"characteristic": "(3b) quietest: at (32, 0.6), the excess at most three quarters of the clamped graph's",
                "nominal": "≥ 7 of 9", "actual": f"{k3} of {n} (median share {np.median(frac):.0%}; "
                f"{np.median([r['arms']['live_32_0.6']['ratios'][-1] for r in rs_]):.4f} against "
                f"{np.median([r['clamped'] for r in rs_]):.4f})", "status": status(k3, 7)})
    rm = by[mainq]
    d4 = [r["arms"]["live_32_1"]["ratios"][-1] / r["clamped"] - 1 for r in rm]
    k4 = sum(abs(d) <= 5e-3 for d in d4)
    out.append({"characteristic": "(4) main: learning in the loop at (32, 1) within 0.5% of the clamped graph",
                "nominal": "≥ 7 of 9", "actual": f"{k4} of {len(rm)} (median {np.median(d4):+.2%})",
                "status": status(k4, 7)})
    k6 = sum(r["arms"]["committed"]["ratios"][3] > r["arms"]["live_16_1"]["ratios"][3] for r in rs_)
    out.append({"characteristic": "(6) quietest: learning from the committed states worse than from the live tank "
                "states after three passes", "nominal": "≥ 7 of 9", "actual": f"{k6} of {n} (median "
                f"{np.median([r['arms']['committed']['ratios'][3] for r in rs_]):.3f} against "
                f"{np.median([r['arms']['live_16_1']['ratios'][3] for r in rs_]):.3f})", "status": status(k6, 7)})
    k7 = sum(all(b < a for a, b in itertools.pairwise(r["arms"]["measured"]["dyn_var"]))
             and r["arms"]["measured"]["ratios"][3] >= 2 * r["arms"]["live_16_1"]["ratios"][3] for r in rs_)
    out.append({"characteristic": "(7) quietest: precision re-measured from point errors runs away (its variance falls "
                "every pass; after three, at least twice the live arm)", "nominal": "≥ 7 of 9",
                "actual": f"{k7} of {n} (median after three passes "
                f"{np.median([r['arms']['measured']['ratios'][3] for r in rs_]):.2f})", "status": status(k7, 7)})
    order = ["(1)", "(2)", "(3a)", "(3b)", "(4)", "(5)", "(6)", "(7)"]
    return sorted(out, key=lambda r: order.index(r["characteristic"].split()[0]))


# --------------------------------------------------------------------------------------------------- P1c

P1C_ARMS = {"full": ("every covariance term (sense noise told)", C["in"], "-"),
            "full_obs": ("every term, sense noise learned", C["nominal"], "-"),
            "own": ("each tick's own covariance (cross-time dropped)", C["near"], "--"),
            "point": ("smoothed means alone", C["out"], "--")}


def p1b_live(seed, layout, q):
    """P1b's arm learned in the loop at (32, 0.6), final pass, for the same layout and level (None if absent)."""
    for r in S.ensure_results("p1b"):
        if seed_of(r) == seed:
            for row in r["metrics"]["rows"]:
                if int(row["layout"]) == int(layout) and float(row["q"]) == float(q):
                    return row["arms"]["live_32_0.6"]["ratios"][-1]
    return None


def p1c_evals(runs):
    """Top: each arm's one-tick error over the exact filter's, evaluation by evaluation (medians over the layouts, with
    their range), log scale. Bottom: the learned dynamics' variance over sigma^2 (log). One column per level."""
    qs = levels(runs)
    fig, axes = plt.subplots(2, len(qs), figsize=(13, 8.2), squeeze=False)
    for col, q in enumerate(qs):
        rs_ = [r for _, r in rows(runs, q)]
        cl = np.median([r["clamped"] for r in rs_])
        lv = [p1b_live(sd, r["layout"], q) for sd, r in rows(runs, q)]
        for arm, (lab, colr, ls) in P1C_ARMS.items():
            if arm not in rs_[0]["arms"]:
                continue
            for row, key in ((0, "ratios"), (1, "s_dyn")):
                V = np.array([r["arms"][arm][key] for r in rs_])
                x = np.arange(1, V.shape[1] + 1)
                axes[row, col].plot(x, np.median(V, 0), ls, color=colr, marker="o", ms=3, label=lab)
                axes[row, col].fill_between(x, V.min(0), V.max(0), color=colr, alpha=0.10, lw=0)
        axes[0, col].axhline(cl, color=C["actual"], lw=1.2, ls=":", label=f"clamped (median {cl:.4f})")
        if all(v is not None for v in lv):
            axes[0, col].axhline(np.median(lv), color=C["muted"], lw=1.2, ls="-.",
                                 label=f"P1b, learned in the loop (median {np.median(lv):.4f})")
        for row in range(2):
            ax = axes[row, col]
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3g"))
            ax.yaxis.set_minor_formatter(mticker.FormatStrFormatter("%.3g"))
        axes[0, col].set_title(f"{level_name(q)} level: one-tick error ÷ the exact filter's", loc="left", fontsize=10)
        axes[1, col].set_title(f"{level_name(q)} level: the learned dynamics' variance ÷ σ²", loc="left", fontsize=10)
        axes[1, col].set_xlabel("EM evaluation")
        axes[0, col].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("The covariance terms put back: EM on the graph's own linear model, evaluation by evaluation", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def p1c_expectations(runs):
    """The registered expectations: rows for `viz.inspection_report`."""
    out = []
    qs = levels(runs)
    quiet, mainq = min(qs), max(qs)

    def status(k, need):
        return "in" if k >= need else "out"

    rq = rows(runs, quiet)
    n = len(rq)
    full = [r["arms"]["full"]["ratios"][-1] for _, r in rq]
    k1 = sum(f < r["clamped"] for f, (_, r) in zip(full, rq))
    out.append({"characteristic": "(1) quietest: full EM beats the clamped graph", "nominal": "≥ 8 of 9",
                "actual": f"{k1} of {n} (median {np.median(full):.4f} against "
                f"{np.median([r['clamped'] for _, r in rq]):.4f})", "status": status(k1, 8)})
    lv = [p1b_live(sd, r["layout"], quiet) for sd, r in rq]
    k2 = sum(f < v for f, v in zip(full, lv) if v is not None)
    out.append({"characteristic": "(2) quietest: full EM beats P1b's arm learned in the loop (32, 0.6)",
                "nominal": "≥ 7 of 9", "actual": f"{k2} of {n} (P1b's median {np.median([v for v in lv if v]):.4f})",
                "status": status(k2, 7)})
    share = [(f - 1) / (r["clamped"] - 1) for f, (_, r) in zip(full, rq)]
    k3 = sum(s <= 0.25 for s in share)
    out.append({"characteristic": "(3) quietest: full EM's excess at most a quarter of the clamped graph's",
                "nominal": "≥ 7 of 9", "actual": f"{k3} of {n} (median share {np.median(share):.0%})",
                "status": status(k3, 7)})
    rm = rows(runs, mainq)
    d4 = [r["arms"]["full"]["ratios"][-1] / r["clamped"] - 1 for _, r in rm]
    k4 = sum(abs(d) <= 0.005 for d in d4)
    out.append({"characteristic": "(4) main: full EM within 0.5% of the clamped graph", "nominal": "≥ 7 of 9",
                "actual": f"{k4} of {len(rm)} (median {np.median(d4):+.2%})", "status": status(k4, 7)})
    k5 = sum(min(r["arms"]["full"]["s_dyn"]) > 0.01 for q in qs for _, r in rows(runs, q))
    nn = sum(len(rows(runs, q)) for q in qs)
    out.append({"characteristic": "(5) full EM does not run away: the dynamics' variance stays above σ²/100 throughout",
                "nominal": f"{nn} of {nn}", "actual": f"{k5} of {nn} (lowest "
                f"{min(min(r['arms']['full']['s_dyn']) for q in qs for _, r in rows(runs, q)):.3f} σ²)",
                "status": status(k5, nn)})
    so = [r["arms"]["full_obs"]["s_obs"][-1] for _, r in rq]
    k6a = sum(0.3 <= v <= 0.9 for v in so)
    k6b = sum(r["arms"]["full_obs"]["ratios"][-1] > r["arms"]["full"]["ratios"][-1] for _, r in rq)
    out.append({"characteristic": "(6) quietest: the sense noise, learned, settles below the truth (0.3 to 0.9 σ²); "
                "and predicts worse than told", "nominal": "≥ 7 of 9 each",
                "actual": f"{k6a}, {k6b} of {n} (median {np.median(so):.2f} σ²; "
                f"{np.median([r['arms']['full_obs']['ratios'][-1] for _, r in rq]):.4f})",
                "status": "in" if min(k6a, k6b) >= 7 else "out"})
    k7 = sum(r["arms"]["own"]["ratios"][-1] > max(r["arms"]["full"]["ratios"][-1], r["clamped"])
             for q in qs for _, r in rows(runs, q))
    out.append({"characteristic": "(7) the cross-time term dropped: worse than full EM and than the clamped graph, "
                "both levels", "nominal": "≥ 14 of 18", "actual": f"{k7} of {nn} (medians " + ", ".join(
                    f"{level_name(q)} {np.median([r['arms']['own']['ratios'][-1] for _, r in rows(runs, q)]):.4f}"
                    for q in qs) + ")", "status": status(k7, 14)})
    k8 = sum(all(b < a for a, b in itertools.pairwise(r["arms"]["point"]["s_dyn"]))
             and r["arms"]["point"]["s_dyn"][-1] < 0.01 and r["arms"]["point"]["ratios"][-1] >= 1.2 * r["clamped"]
             for q in qs for _, r in rows(runs, q))
    out.append({"characteristic": "(8) point errors collapse: the variance falls every evaluation, below σ²/100 at the "
                "fourth, the error at least 1.2 times the clamped graph's, both levels", "nominal": "≥ 14 of 18",
                "actual": f"{k8} of {nn}", "status": status(k8, 14)})
    return out
