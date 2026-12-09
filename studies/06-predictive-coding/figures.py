"""Figures and summaries for Part 4's notebooks (the network runs itself). Notebooks call these; every number shown is
computed from the results when the notebook runs."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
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
    "passes": "passes through the training runs, one tick at a time",
    "path": "path readouts: ticks ahead and behind", "rolled": "horizons the whole graph is rolled forward",
    "start_every": "rollouts start every this many ticks after the burn",
    "tied_stride": "the tied path's starts: every this many ticks", "tied_iterations": "L-BFGS iterations on the "
    "tied path's energy",
}
S = study.Study(STUDY, {"p0": "p0_readouts"}, DESCRIBE)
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
