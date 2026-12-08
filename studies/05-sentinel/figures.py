"""Figures for the S series (Part 3: the road to the sentinel). Notebooks call these; the machinery stays in `nsp`.

Vocabulary as elsewhere: *actual* = the generated world, *nominal* = a model's prediction.
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown

from nsp import study, viz

STUDY = Path(__file__).resolve().parent
C = viz.COLORS
DESCRIBE = {
    "world.omega0": "a lone pendulum's frequency (rad/s)", "world.kappa": "spring stiffness ÷ inertia (1/s²)",
    "world.dt": "sampling step (s)", "world.d": "position coordinates per body (2 = spherical: two tilts)",
    "world.gamma": "friction, the same for every body (1/s): at 0.1 a run keeps about a fifth of its swing",
    "run.seeds": "seeds run (each names three layouts)", "n": "bodies per layout",
    "chords": "extra springs across the ring", "box": "pivots are drawn in a box of this side (rod lengths)",
    "min_sep": "closest two pivots may be (rod lengths)", "layouts": "random layouts per seed (R1's first ones)",
    "amplitude": "tilt scale (rod lengths)", "noise": "sense noise on the tilts, fraction of the swing",
    "r1_levels": "R1's rate-jolt levels: their positions name the random streams",
    "levels": "rate-jolt levels run here: the quietest and the main one", "main_q": "the main rate-jolt level",
    "burn": "steps discarded while the reservoirs fill", "steps": "steps per run", "train_runs": "training runs per layout",
    "val_runs": "the last training runs, held out: G4's edges learned from these alone",
    "test_runs": "test runs per layout",
    "g1_variants": "G1's variants, in order (their positions name G1's random streams)",
    "split": "each vertex as two copies of one column, one per tilt direction, one readout for all of them",
    "reservoir": "every reservoir a copy of R1w's designed tank", "share": "one readout per family (copies of one column)",
    "r": "linear channels per edge", "adam_steps": "Adam steps on the edges after their closed-form start",
    "learning_rate": "Adam's step size", "stride": "while training, readouts solved on every n-th row (all at the end)",
    "traces": "the tank's decays, at 1, 2, 4, … ticks", "ring_decay": "the tank's ringing modes: decay time (ticks)",
    "ring_scale": "ringing periods: the training data's band times this",
    "folds": "cross-fitting: the training runs in this many parts, each held out once",
    "refine_iterations": "L-BFGS iterations over one angle per edge (strong Wolfe line search)",
    "hessian_step": "central differences in each spring's angle (radians)",
    "arms": "how the edges learn (see *The question*)",
    "objective": "the energy edges learn from: crossfit (all training runs) or holdout (the last few)",
    "refine": "after Adam, L-BFGS over the angles", "gate_lr": "Adam's step on the gates' logits",
    "l1": "penalty on the sum of the gates (energy divided by its start)",
    "position_steps": "steps fitting positions to the closed-form angles, before learning",
    "rankings": "how the pairs are ranked (see *The question*)",
    "hidden_counts": "bodies left unsensed, drawn per layout (the two include the one)",
    "pushed": "bodies pushed, drawn per layout",
    "push": "each push a torque per inertia (rad/s²), drawn afresh every tick and held over it",
    "curve_runs": "training runs the learners see (the first few)",
    "em_iterations": "the EM arm's rounds of inference and closed-form refits (0: off)",
    "sweep_directions": "a coarse sweep over each angle before learning through the filter (0: off)",
    "filter_rounds": "learning through the filter: rounds of L-BFGS, gains and readout recomputed between them",
    "settled_deg": "stop once no angle moves more than this in a round (degrees)",
    "filter_iterations": "L-BFGS iterations per round",
    "reach": "'reached': excess within this many times scratch's with all 20 runs",
    "omegas": "the kinds of body: lone frequencies (rad/s)",
    "stiff": "half the springs this many times stiffer",
    "iterations": "L-BFGS iterations for the gated and oracle fits",
    "lag": "the time-symmetric fit's lag L, ticks: x(t + L) + x(t - L) from x(t)",
    "slots": "the pool: vertices available, more than there are bodies",
    "candidates": "pairings of the two directions' channels tried, at most",
    "pairing_margin": "pairings tried: those scored within this factor of the best",
    "rhos": "what a push costs per unit squared, against a squared tilt",
    "horizons": "ticks ahead: of planning (S7), of prediction (S7b)", "habit_runs": "episodes the planner controls to teach the habit",
    "habit_val_runs": "the last of them choose the habit's ridge", "habit_ridges": "the habit readout's ridges tried",
    "runs": "single runs per layout and level, each run in every condition",
    "seek_after": "ticks of random pushes before the first choice", "every": "ticks between choices (the fit redone)",
    "rule": "which mode the chosen pushes drive (see *The question*)",
    "frictions": "friction the same for every body, 1/s: each rate loses this times itself per second",
    "per_body_max": "each body its own friction, drawn from [0, this] per layout (1/s)",
    "run_counts": "each fit reads the first m training runs",
    "rank_factor": "a hidden direction: a singular value of the residual above this many times the noise's",
    "starts": "the completion's least squares, from this many starts",
    "cva_past": "subspace identification: past and future windows (ticks)",
    "cva_threshold": "subspace identification's order: canonical correlations above this",
    "coverage": "the central interval checked for calibration", "band": "spectra compared up to this frequency "
    "(cycles per tick; the pendulums sit near 0.016)", "segment": "Welch segments (ticks)",
    "calibration_scale": "reservoir noise used once to measure its effect on the readings, then rescaled",
    "start_every": "(a) a rollout starts every this many ticks of each test run, after the burn",
    "swing_layouts": "(b) N1's layouts", "swing_box": "(b) N1's pivot box (rod lengths)",
    "swing_min_sep": "(b) N1's closest pivots (rod lengths)", "swing_amplitudes": "(b) tilt scales (rod lengths)",
    "swing_world_index": "(b) each swing's place in N1's worlds: it names N1's random streams",
    "substeps": "(b) RATTLE substeps per sample", "rho": "what a push costs per unit squared (the goals' test)",
    "criteria": "the sentinel test's thresholds (prediction and transfer: Noah's placeholders; goals: the share of LQG's gain, Noah, 6 Dec)",
}
S = study.Study(STUDY, {"s0": "s0_edges", "s1": "s1_springs", "s1l": "s1l_lagged", "s2": "s2_hidden",
                          "s2b": "s2b_learn_hidden", "s3": "s3_pushes", "s4": "s4_transfer", "s4b": "s4b_kinds",
                          "s5": "s5_scratch", "s6": "s6_narrow", "s7": "s7_goals", "s7a": "s7a_sampling",
                          "s7b": "s7b_horizons", "s7d": "s7d_seek", "s8": "s8_sentinel",
                          "s9a": "s9a_fits", "s9b": "s9b_damped", "s9c": "s9c_sentinel",
                          "s8r": "s8r_sentinel"},
                DESCRIBE)
cfg, ensure_results, ledger = S.cfg, S.ensure_results, S.ledger
log, spread, say = study.log, study.spread, study.say


def setup():
    viz.style()
    plt.rcParams["figure.dpi"] = 100
    warnings.filterwarnings("ignore", message="The figure layout has changed to tight")


def rows(runs, q=None):
    out = [row for r in runs for row in r["metrics"]["rows"]]
    return [row for row in out if q is None or float(row["q"]) == float(q)]


def levels(runs):
    """The noise levels run, the main (louder) one first."""
    keys = runs[0]["metrics"]["summary"]
    return sorted((float(q) for q in keys if q.replace(".", "", 1).replace("e-", "", 1).isdigit()), reverse=True)


def level_name(runs, q):
    return "main" if float(q) == float(runs[0]["meta"]["config"][runs[0]["dir"].parent.name]["main_q"]) else "quietest"


def seed_of(run) -> int:
    return int(run["dir"].name.split("-")[1])


SEED_MARKERS = ("o", "s", "^", "D", "v")


def _room(axes, values):
    """Room on the right for the median labels of a log axis."""
    lo, hi = max(min(values), 1e-4), max(values)
    for ax in np.atleast_1d(axes):
        ax.set_xlim(lo / 1.6, hi * 3.2)


# --------------------------------------------------------------------------------------------------- S0

S0_ARMS = {"part1": "Part 1 (given the sheaf)", "true": "true axes", "adam": "G4's learning (Adam, 4 runs)",
           "adam_refine": "… then L-BFGS, same 4 runs", "crossfit": "Adam, cross-fitted over all 20 runs",
           "crossfit_refine": "… then L-BFGS, cross-fitted"}
S0_COLOR = {"part1": C["spring"], "true": C["in"], "adam": C["out"], "adam_refine": C["out"],
            "crossfit": C["nominal"], "crossfit_refine": C["nominal"]}


G4 = STUDY.parent / "04-predictive-graph" / "results" / "g4"


def g4_learned(runs):
    """G4's own result for each setting S0 ran: (seed, layout, q) -> the excess ratio of its learned difference edges
    (default readout), read from Part 2's committed results."""
    out = {}
    for sd in sorted({seed_of(r) for r in runs}):
        for row in json.loads((G4 / f"seed-{sd}" / "metrics.json").read_text())["rows"]:
            out[(sd, row["layout"], float(row["q"]))] = row["over_exact"]["diff_now_2_default"]
    return out


def s0_reproduces(runs):
    """S0's `adam` arm against G4's learned edges, setting by setting: the largest relative difference in the excess
    ratio, and how many settings were compared."""
    ref = g4_learned(runs)
    pairs = [(row["arms"]["adam"]["over_exact"], ref[(seed_of(r), row["layout"], float(row["q"]))])
             for r in runs for row in r["metrics"]["rows"]]
    return max(abs(a / g - 1) for a, g in pairs), len(pairs)


def s0_value(row, arm):
    """An arm's extra error variance over the exact filter (fraction)."""
    return (row["part1"] if arm == "part1" else row["arms"][arm]["over_exact"]) - 1


def s0_excess(runs, q, arm):
    return np.array([s0_value(row, arm) for row in rows(runs, q)])


def s0_ratio(runs, q, arm):
    """Learned ÷ true axes, per layout: the cost of learning."""
    return np.array([s0_value(row, arm) / s0_value(row, "true") for row in rows(runs, q)])


def s0_arms(runs):
    """Every arm's excess over the exact filter: each layout (markers by seed) and the median over all (bar)."""
    qs, seeds, names = levels(runs), sorted({seed_of(r) for r in runs}), list(S0_ARMS)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.55 * len(names) + 2.2), sharey=True)
    seen = []
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, m in enumerate(names):
            col = S0_COLOR[m]
            for i, sd in enumerate(seeds):
                v = 100 * s0_excess([r for r in runs if seed_of(r) == sd], q, m)
                seen += list(v)
                ax.scatter(v, np.full(len(v), y + (i - (len(seeds) - 1) / 2) * 0.18),
                           marker=SEED_MARKERS[i % len(SEED_MARKERS)], s=22, color=col, alpha=0.75, zorder=3,
                           label=f"seed {sd}" if (y == 0 and ax is np.atleast_1d(axes)[0]) else None)
            med = 100 * float(np.median(s0_excess(runs, q, m)))
            ax.plot([med, med], [y - 0.38, y + 0.38], color=col, lw=2.6, zorder=4)
            ax.text(max(100 * s0_excess(runs, q, m).max(), med) * 1.15, y, viz.fmt(med, 3) + "%", fontsize=8.5,
                    color=C["actual"], va="center")
        ax.set_xscale("log")
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
    _room(axes, [v for v in seen if v > 0])
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(names)))
    ax0.set_yticklabels([S0_ARMS[m] for m in names], fontsize=9.5)
    ax0.set_ylim(len(names) - 0.5, -0.6)
    ax0.legend(loc="lower right", fontsize=8.5, frameon=False, title="each layout; bar: median of all",
               title_fontsize=8.5)
    fig.suptitle("Where learned edges land, against the true axes and Part 1", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s0_objective(runs):
    """Each training objective at the learned angles, relative to the same objective at the true axes: below zero,
    the edges fit the runs they learned from better than the truth does."""
    qs = levels(runs)
    arms = ["adam", "adam_refine", "crossfit", "crossfit_refine"]
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 3.6), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, m in enumerate(arms):
            v = np.array([100 * (row["arms"][m]["objective"]["learned"] / row["arms"][m]["objective"]["true"] - 1)
                          for row in rows(runs, q)])
            ax.scatter(v, np.full(len(v), y) + np.linspace(-0.2, 0.2, len(v)), s=20, color=S0_COLOR[m], alpha=0.8)
            ax.text(1.02, y, f"{int((v < 0).sum())} of {len(v)} below", transform=ax.get_yaxis_transform(),
                    fontsize=8.5, va="center", color=C["actual"])
        ax.axvline(0, color=C["actual"], lw=0.8)
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.set_xlabel("training objective at the learned angles vs the true axes (%)")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(arms)))
    ax0.set_yticklabels([S0_ARMS[m] for m in arms], fontsize=9.5)
    ax0.set_ylim(len(arms) - 0.5, -0.6)
    fig.suptitle("Do the edges stop short, or fit their own runs too well?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s0_cost(runs):
    """Each learned arm's cost (its test error over the exact filter's minus the true axes', at the true axes'
    ridges) against the cost predicted spring by spring from each spring's slope and curvature at the true axes."""
    arms = ["adam", "crossfit"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    allv = []
    for m in arms:
        for q, mk in zip(levels(runs), ("o", "^")):
            pr = [100 * row["arms"][m]["cost"]["predicted"] for row in rows(runs, q)]
            ac = [100 * row["arms"][m]["cost"]["actual"] for row in rows(runs, q)]
            allv += pr + ac
            ax.scatter(pr, ac, marker=mk, s=26, color=S0_COLOR[m], alpha=0.8,
                       label=f"{S0_ARMS[m]}, {level_name(runs, q)}")
    lo, hi = min(allv), max(allv)
    ax.plot([lo, hi], [lo, hi], color=C["muted"], lw=0.8, ls="--")
    ax.set_xlabel("predicted from each spring's slope and curvature (points of excess, %)")
    ax.set_ylabel("actual (points of excess, %)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_title("What the angle errors cost: predicted against actual")
    ax = axes[1]
    curvs = {q: np.concatenate([np.asarray(row["sensitivity"]["curvature"]) for row in rows(runs, q)])
             for q in levels(runs)}
    every = np.concatenate(list(curvs.values()))
    bins = np.logspace(np.log10(every.min() / 1e3) - 0.02, np.log10(every.max() / 1e3) + 0.02, 30)
    for (q, curv), col in zip(curvs.items(), (C["nominal"], C["spring"])):
        ax.hist(curv / 1e3, bins=bins, color=col, alpha=0.6, label=level_name(runs, q))
    ax.set_xscale("log")
    ax.set_xlabel("curvature of the excess in one spring's angle (thousands per radian², log)")
    ax.set_ylabel("springs")
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_title("How sharply each spring's angle matters")
    fig.suptitle("The cost of an angle error, spring by spring", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s0_table(runs):
    """Medians over every layout: excess, learned ÷ true axes, median angle error, time."""
    qs = levels(runs)
    lines = ["| Arm | " + " | ".join(f"excess, {level_name(runs, q)}" for q in qs) + " | "
             + " | ".join(f"learned ÷ true, {level_name(runs, q)}" for q in qs) + " | "
             + " | ".join(f"median angle off, {level_name(runs, q)}" for q in qs) + " | time per setting |",
             "|---" * (2 + 3 * len(qs)) + "|"]
    for m in S0_ARMS:
        ex = " | ".join(viz.fmt(100 * float(np.median(s0_excess(runs, q, m))), 3) + "%" for q in qs)
        if m in ("part1", "true"):
            rat = " | ".join("—" for _ in qs)
            ang = " | ".join("—" if m == "part1" else "0" for _ in qs)
            sec = "—" if m == "part1" else ""
        else:
            rat = " | ".join(viz.fmt(float(np.median(s0_ratio(runs, q, m))), 3) for q in qs)
            ang = " | ".join(viz.fmt(float(np.median([row["arms"][m]["median_angle_deg"] for row in rows(runs, q)])),
                                     3) + "°" for q in qs)
            sec = viz.fmt(float(np.median([row["arms"][m]["seconds"] for row in rows(runs)])) / 60, 2) + " min"
        lines.append(f"| {S0_ARMS[m]} | {ex} | {rat} | {ang} | {sec} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S1

S1_ARMS = {"closed": "closed-form fit over all pairs", "gated": "gated edges, free angles",
           "gated_pos": "gated edges, axes from positions", "lagged": "time-symmetric fit (addendum)"}
S1_COLOR = {"closed": C["spring"], "gated": C["nominal"], "gated_pos": C["out"], "lagged": C["in"]}


def with_addendum(runs, runs_l):
    """S1's runs with the addendum's ranking (`s1l`, the same seeds, layouts and levels) added to every row's arms."""
    by = {(seed_of(r), row["layout"], float(row["q"])): row for r in runs_l for row in r["metrics"]["rows"]}
    for r in runs:
        for row in r["metrics"]["rows"]:
            extra = by.get((seed_of(r), row["layout"], float(row["q"])))
            if extra is not None:
                row["arms"]["lagged"] = extra["arms"]["lagged"]
    return runs


def s1_rankings(runs):
    """The rankings these runs made (`rankings` in the config), in S1_ARMS' order."""
    return [m for m in S1_ARMS if m in rows(runs)[0]["arms"]]


def s1_auroc(runs):
    """Each ranking's AUROC (springs against the other pairs), every layout, both levels."""
    qs, names = levels(runs), s1_rankings(runs)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, q in zip(axes[:2], qs):
        for y, m in enumerate(names):
            v = np.array([row["arms"][m]["auroc"] for row in rows(runs, q)])
            ax.scatter(v, np.full(len(v), y) + np.linspace(-0.22, 0.22, len(v)), s=22, color=S1_COLOR[m], alpha=0.8)
            ax.plot([np.median(v)] * 2, [y - 0.35, y + 0.35], color=S1_COLOR[m], lw=2.4)
        ax.set_xlim(min(0.45, ax.get_xlim()[0]), 1.02)
        ax.axvline(0.5, color=C["muted"], lw=0.8, ls=":")
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.set_xlabel("AUROC: springs against the other pairs")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([S1_ARMS[m] for m in names] if ax is axes[0] else [""] * len(names), fontsize=9)
        ax.set_ylim(len(names) - 0.5, -0.6)
    ax = axes[2]                                    # one layout's strengths, springs marked
    row = rows(runs, qs[-1])[0]
    lab = np.array([tuple(pr) in {tuple(s) for s in row["springs"]} for pr in row["pairs"]])
    st = np.asarray(row["arms"]["closed"]["score"])
    if "lagged" in names:                            # the two closed forms against each other
        sl = np.asarray(row["arms"]["lagged"]["score"])
        for flag, col, lbl in ((True, C["nominal"], "springs"), (False, C["off"], "other pairs")):
            ax.scatter(st[lab == flag] / st.max(), sl[lab == flag] / sl.max(), color=col, s=30, label=lbl)
        ax.set_xlabel("closed-form block strength (÷ largest)")
        ax.set_ylabel("time-symmetric block strength (÷ largest)")
        ax.legend(fontsize=8, loc="center right")
    else:
        order = np.argsort(-st)
        ax.bar(range(len(st)), st[order] / st.max(), color=[C["nominal"] if lab[j] else C["off"] for j in order])
        ax.set_xticks(range(len(st)))
        ax.set_xticklabels([f"{a}{b}" for a, b in np.asarray(row["pairs"])[order]], fontsize=7.5)
        ax.set_ylabel("block strength (÷ largest)")
    ax.set_title(f"One layout (seed {seed_of(runs[0])}, layout 0, {level_name(runs, qs[-1])}): springs in blue")
    fig.suptitle("Which pairs are springs", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s1_keep(runs):
    """How many pairs to keep: the learner's energy with the top k pairs of each ranking, every layout, relative to
    its best k; the springs' count marked."""
    qs, names = levels(runs), s1_rankings(runs)
    fig, axes = plt.subplots(len(names), len(qs), figsize=(13, 2.9 * len(names) + 0.6), sharex=True, squeeze=False)
    for i, m in enumerate(names):
        for j, q in enumerate(qs):
            ax = axes[i, j]
            for row in rows(runs, q):
                e = np.asarray(row["arms"][m]["energies"])
                ax.plot(range(len(e)), 100 * (e / e.min() - 1), color=S1_COLOR[m], alpha=0.55, lw=1.2)
                ax.scatter([row["arms"][m]["k"]], [0.0], color=S1_COLOR[m], s=18, zorder=3)
            ax.axvline(len(rows(runs, q)[0]["springs"]), color=C["actual"], lw=0.8, ls=":")
            ax.set_yscale("symlog", linthresh=0.1)
            ax.set_title(f"{S1_ARMS[m]} · q = {q:.0e} ({level_name(runs, q)})", fontsize=10)
            ax.set_ylabel("energy over its best (%)")
            if i == len(names) - 1:
                ax.set_xlabel("pairs kept (the ranking's top k); dotted: the springs' count")
    fig.suptitle("How many pairs to keep: the learner's own energy chooses", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s1_table(runs):
    """Per ranking and level: median AUROC, graphs found exactly, pairs kept wrongly or missed, and the kept graph's
    excess against the known springs' graph."""
    qs = levels(runs)
    lines = [("| Ranking | Level | median AUROC | exact graph found | wrong pairs kept (total) | springs missed (total) "
              "| kept graph ÷ known springs (excess, median) |"), "|---|---|---|---|---|---|---|"]
    for m in s1_rankings(runs):
        for q in qs:
            sel = rows(runs, q)
            lines.append(f"| {S1_ARMS[m]} | {level_name(runs, q)} | "
                         f"{viz.fmt(float(np.median([r['arms'][m]['auroc'] for r in sel])), 3)} | "
                         f"{sum(r['arms'][m]['exact_graph'] for r in sel)} of {len(sel)} | "
                         f"{sum(r['arms'][m]['false_kept'] for r in sel)} | {sum(r['arms'][m]['springs_missed'] for r in sel)} | "
                         f"{viz.fmt(float(np.median([r['arms'][m]['ratio_to_known'] for r in sel])), 3)} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S2

S2_ARMS = {"exact_full": "exact filter, every body sensed", "graph_full": "the graph, every body sensed",
           "perfect_kalman": "true axes, the graph's own inference", "graph_kalman": "learned graph, its own inference",
           "sensed_only": "a graph of the sensed bodies alone"}
S2_COLOR = {"exact_full": C["in"], "graph_full": C["spring"], "perfect_kalman": C["near"],
            "graph_kalman": C["nominal"], "sensed_only": C["out"]}


def s2_levels(runs):
    return sorted({float(row["q"]) for row in rows(runs)}, reverse=True)


def s2_hidden_counts(runs):
    return sorted({len(row["hidden"]) for row in rows(runs)})


def s2_rows(runs, q, h):
    return [row for row in rows(runs, q) if len(row["hidden"]) == h]


def s2_arms(runs):
    """Every predictor's error on the sensed bodies, over the exact filter given the same partial readings."""
    qs, hs = s2_levels(runs), s2_hidden_counts(runs)
    fig, axes = plt.subplots(len(hs), len(qs), figsize=(13, 2.2 * len(hs) + 2.4), sharey=True, squeeze=False)
    for i, h in enumerate(hs):
        for j, q in enumerate(qs):
            ax = axes[i, j]
            for y, m in enumerate(S2_ARMS):
                v = 100 * (np.array([row["arms"][m]["over_exact_partial"] for row in s2_rows(runs, q, h)]) - 1)
                ax.scatter(v, np.full(len(v), y) + np.linspace(-0.2, 0.2, len(v)), s=20, color=S2_COLOR[m],
                           alpha=0.8)
                med = float(np.median(v))
                ax.plot([med] * 2, [y - 0.35, y + 0.35], color=S2_COLOR[m], lw=2.4)
                ax.text(1.01, y, viz.fmt(med, 2) + "%", transform=ax.get_yaxis_transform(), fontsize=8.5,
                        va="center")
            ax.axvline(0, color=C["actual"], lw=0.8)
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_title(f"{h} hidden · q = {q:.0e} ({'main' if q == max(qs) else 'quietest'})", fontsize=10)
            ax.set_yticks(range(len(S2_ARMS)))
            ax.set_yticklabels(list(S2_ARMS.values()), fontsize=9)
            ax.set_ylim(len(S2_ARMS) - 0.5, -0.6)
            if i == len(hs) - 1:
                ax.set_xlabel("sensed bodies: excess over the exact filter, same readings (%)")
    fig.suptitle("Bodies the graph cannot sense", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------------------- S3

S3_ARMS = {"exact_unknown": "exact filter, pushes unknown", "graph_blind": "the graph, blind to its pushes",
           "true_known": "true axes, reading its commands", "graph_known": "learned graph, reading its commands"}
S3_COLOR = {"exact_unknown": C["out"], "graph_blind": C["off"], "true_known": C["near"], "graph_known": C["nominal"]}
S3_CONDITIONS = {"quiet": "quiet: no pushes", "jolted": "jolted: the pushes unknown",
                 "pushed": "pushed: the pushes read"}
S3_CCOLOR = {"quiet": C["muted"], "jolted": C["out"], "pushed": C["nominal"]}


def s3_arms(runs):
    """Every predictor's error over the exact filter given the pushes, each layout and the median."""
    qs = levels(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 3.6), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, m in enumerate(S3_ARMS):
            v = 100 * (np.array([row["arms"][m]["over_exact"] for row in rows(runs, q)]) - 1)
            ax.scatter(v, np.full(len(v), y) + np.linspace(-0.2, 0.2, len(v)), s=20, color=S3_COLOR[m], alpha=0.8)
            med = float(np.median(v))
            ax.plot([med] * 2, [y - 0.35, y + 0.35], color=S3_COLOR[m], lw=2.4)
            ax.text(1.01, y, viz.fmt(med, 2) + "%", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center")
        ax.set_xscale("symlog", linthresh=1.0)
        ax.axvline(0, color=C["actual"], lw=0.8)
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.set_xlabel("error over the exact filter given the pushes (%)")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(S3_ARMS)))
    ax0.set_yticklabels(list(S3_ARMS.values()), fontsize=9.5)
    ax0.set_ylim(len(S3_ARMS) - 0.5, -0.6)
    fig.suptitle("What its pushes do: predicting a pushed world", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s3_curve_values(runs, q, cond, key):
    """Per run count: every layout's value of `key` in condition `cond` at level q. -> (run counts, list of arrays)"""
    counts = sorted({c["runs"] for row in rows(runs, q) for c in row["curve"]})
    return counts, [np.array([c[key] for row in rows(runs, q) for c in row["curve"]
                              if c["condition"] == cond and c["runs"] == m]) for m in counts]


def s3_curve(runs):
    """Do pushes help it learn: the springs' angle error, the ranking's AUROC, and the layouts whose top pairs are
    exactly the springs, from the first few runs."""
    qs = levels(runs)
    fig, axes = plt.subplots(3, len(qs), figsize=(13, 9.6), sharex=True, squeeze=False)
    for j, q in enumerate(qs):
        for cond, label in S3_CONDITIONS.items():
            shift = 1 + 0.04 * (list(S3_CONDITIONS).index(cond) - 1)
            counts, vals = s3_curve_values(runs, q, cond, "angle_springs_deg")
            med = [float(np.median(v)) for v in vals]
            axes[0, j].plot(counts, med, "-o", color=S3_CCOLOR[cond], label=label, ms=4)
            for m, v in zip(counts, vals):
                axes[0, j].scatter(np.full(len(v), m) * shift, v, s=8, color=S3_CCOLOR[cond], alpha=0.35)
            counts, vals = s3_curve_values(runs, q, cond, "auroc")
            axes[1, j].plot(counts, [float(np.median(v)) for v in vals], "-o", color=S3_CCOLOR[cond], ms=4)
            counts, vals = s3_curve_values(runs, q, cond, "top_exact")
            axes[2, j].plot(np.array(counts) * shift, [int(np.sum(v)) for v in vals], "-o", color=S3_CCOLOR[cond],
                            ms=4)
        axes[0, j].set_yscale("log")
        axes[0, j].set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        axes[0, j].set_ylabel("springs' median angle error (°, log)")
        axes[1, j].set_ylabel("ranking's AUROC (median)")
        n_layouts = len(rows(runs, q))
        axes[2, j].set_ylabel(f"layouts with exactly the\nsprings on top (of {n_layouts})")
        axes[2, j].set_ylim(-0.5, n_layouts + 0.5)
        axes[2, j].set_xscale("log", base=2)
        axes[2, j].set_xticks(counts)
        axes[2, j].set_xticklabels([str(m) for m in counts])
        axes[2, j].set_xlabel("training runs the closed-form fit sees")
    axes[0, 0].legend(fontsize=8.5, frameon=False)
    fig.suptitle("Do pushes help it learn? The closed-form fit from a few runs", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------------------- S2b

S2B_ARMS = {"privileged": "learned with every body sensed (S2a)", "through_filter": "learned never sensing them"}
S2B_COLOR = {"privileged": C["spring"], "through_filter": C["nominal"], "em": C["out"]}


def s2b_arms(runs):
    """The sensed bodies' error over the exact partial filter, each layout, for each way of learning."""
    qs, hs = s2_levels(runs), s2_hidden_counts(runs)
    names = [m for m in ("privileged", "through_filter", "em") if any(m in row["arms"] for row in rows(runs))]
    fig, axes = plt.subplots(len(hs), len(qs), figsize=(13, 1.0 * len(names) * len(hs) + 2.0), sharey=True,
                             squeeze=False)
    for i, h in enumerate(hs):
        for j, q in enumerate(qs):
            ax = axes[i, j]
            for y, m in enumerate(names):
                sel = s2_rows(runs, q, h)
                v = 100 * (np.array([row["arms"][m]["over_exact_partial"] for row in sel if m in row["arms"]]) - 1)
                missing = sum(m not in row["arms"] for row in sel)
                if len(v):
                    ax.scatter(v, np.full(len(v), y) + np.linspace(-0.2, 0.2, len(v)), s=20, color=S2B_COLOR[m],
                               alpha=0.8)
                    med = float(np.median(v))
                    ax.plot([med] * 2, [y - 0.35, y + 0.35], color=S2B_COLOR[m], lw=2.4)
                label = (viz.fmt(med, 3) + "%" if len(v) else "") + (f" (not run at {missing})" if missing else "")
                ax.text(1.01, y, label, transform=ax.get_yaxis_transform(), fontsize=8.5, va="center")
            ax.set_xscale("symlog", linthresh=1.0)
            ax.axvline(0, color=C["actual"], lw=0.8)
            ax.set_title(f"{h} never sensed · q = {q:.0e} ({'main' if q == max(qs) else 'quietest'})", fontsize=10)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels([S2B_ARMS.get(m, m) for m in names], fontsize=9)
            ax.set_ylim(len(names) - 0.5, -0.6)
            if i == len(hs) - 1:
                ax.set_xlabel("sensed bodies: excess over the exact filter, same readings (%)")
    fig.suptitle("Learning bodies it never senses", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s2b_angles(runs):
    """The hidden bodies' springs: their angle error at the start, round by round through the filter, and after the
    completed runs are learned; one line per layout."""
    qs, hs = s2_levels(runs), s2_hidden_counts(runs)
    fig, axes = plt.subplots(1, len(hs), figsize=(13, 4.4), sharey=True, squeeze=False)
    for j, h in enumerate(hs):
        ax = axes[0, j]
        for q, col in zip(qs, (C["nominal"], C["spring"])):
            for row in s2_rows(runs, q, h):
                if "through_filter" not in row["arms"]:        # no complete body: not run (the row says why)
                    continue
                hist = row["arms"]["through_filter"]["history"]
                v = [float(np.median(st["hidden_springs_deg"])) for st in hist]
                ax.plot(range(len(v)), v, color=col, alpha=0.55, lw=1.2)
                ax.scatter([len(v) - 1], [v[-1]], color=col, s=14, zorder=3)
            ax.plot([], [], color=col, label="main" if q == max(qs) else "quietest")
        ax.set_yscale("log")
        ax.set_title(f"{h} never sensed", fontsize=10)
        ax.set_xlabel("start, rounds through the filter, then learned on the completed runs")
        ax.legend(fontsize=8.5, frameon=False)
    axes[0, 0].set_ylabel("hidden bodies' springs:\nmedian angle error (°, log)")
    fig.suptitle("How the hidden springs' angles are found", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def learner_stops(runs, q, arm="through_filter"):
    """Each setting at level q where S2b's learner ran: (row, where it stopped over the lowest end at this level).
    Where it stopped is the last round's objective; the lowest end is the least of them over the level's settings."""
    sel = [row for row in rows(runs, q) if arm in row["arms"] and "history" in row["arms"][arm]]
    ends = [[st["sensed_error"] for st in row["arms"][arm]["history"] if "sensed_error" in st][-1][1] for row in sel]
    return [(row, e / min(ends) - 1) for row, e in zip(sel, ends)] if ends else []


def s2b_stops(runs, arm="through_filter"):
    """Where learning through the filter stops (S2b's learner; `arm` names the row's arm that ran it). Left panels:
    the objective (the sensed copies' one-step error through the graph's own filter, the readout and gains recomputed
    at the angles) at the start of each round, over the lowest any setting at that level ended at; one line per
    setting, coloured by whether it stopped within 10% of that lowest end. Right: where it stopped against how well
    the learned graph then predicts the sensed bodies of the test runs."""
    qs = s2_levels(runs)
    fig, axes = plt.subplots(1, len(qs) + 1, figsize=(14, 4.3), squeeze=False,
                             gridspec_kw={"width_ratios": [1] * len(qs) + [1.15]})
    hmark = {1: "o", 2: "s"}
    for j, q in enumerate(qs):
        ax = axes[0, j]
        stops = learner_stops(runs, q, arm)
        near = 0
        for row, x in stops:
            t = [st["sensed_error"] for st in row["arms"][arm]["history"] if "sensed_error" in st]
            floor = t[-1][1] / (1 + x)
            near += x <= 0.10
            v = [100 * (e0 / floor - 1) for e0, _ in t] + [100 * x]
            ax.plot(range(len(v)), v, color=C["in"] if x <= 0.10 else C["out"], alpha=0.65, lw=1.2,
                    ls="-" if len(row["hidden"]) == 1 else (0, (4, 2)))
            axes[0, -1].scatter(100 * x, 100 * (row["arms"][arm]["over_exact_partial"] - 1),
                                marker=hmark[len(row["hidden"])], s=30, alpha=0.8,
                                color=C["nominal"] if q == max(qs) else C["near"])
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_xlabel("round through the filter (last point: where it stopped)")
        ax.set_title(f"{'Main' if q == max(qs) else 'Quietest'} level: {near} of {len(stops)} settings stop "
                     "within 10% of the lowest end", fontsize=10)
    axes[0, 0].set_ylabel("objective over the lowest end at its level (%)")
    handles = [axes[0, 0].plot([], [], color=C["in"] if ok else C["out"], label=lab)[0]
               for ok, lab in ((True, "stopped within 10% of the lowest end"), (False, "stopped above it"))]
    handles += axes[0, 0].plot([], [], color=C["muted"], ls=(0, (4, 2)), label="two never sensed")
    fig.legend(handles=handles, fontsize=8.5, frameon=False, loc="lower left", ncol=3, bbox_to_anchor=(0.04, 0.0))
    ax = axes[0, -1]
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("where it stopped: objective over the level's lowest end (%)")
    ax.set_ylabel("test runs: sensed bodies' excess over\nthe exact partial filter (%)")
    for q in qs:
        ax.scatter([], [], color=C["nominal"] if q == max(qs) else C["near"], s=30,
                   label="main level" if q == max(qs) else "quietest level")
    for h, m in hmark.items():
        ax.scatter([], [], color=C["muted"], marker=m, s=30, label=f"{h} never sensed")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("Where it stops decides how well it predicts", fontsize=10)
    fig.suptitle("Learning through the filter ends in one of two places", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


# --------------------------------------------------------------------------------------------------- S4

def s4_curve(runs, arms, title, key="over_exact"):
    """Excess over the exact filter against the training runs seen, median over layouts (each layout faint)."""
    qs = levels(runs)
    colors = {"scratch": C["muted"], "transfer": C["nominal"], "gated": C["nominal"], "oracle": C["in"]}
    labels = {"scratch": "from scratch", "transfer": "transfer: the source's readout", "gated": "gated stored kinds",
              "oracle": "stored kinds, told which"}
    fig, axes = plt.subplots(1, len(qs), figsize=(6.6 * len(qs), 4.2), squeeze=False)
    for ax, q in zip(axes[0], qs):
        for arm in arms:
            counts = sorted({c["runs"] for row in rows(runs, q) for c in row["curve"] if arm in c})
            per = [[100 * (c[arm][key] - 1) for row in rows(runs, q) for c in row["curve"] if c["runs"] == m and arm in c]
                   for m in counts]
            for row in rows(runs, q):
                pts = [(c["runs"], 100 * (c[arm][key] - 1)) for c in row["curve"] if arm in c]
                ax.plot(*zip(*pts), color=colors[arm], alpha=0.18, lw=1)
            ax.plot(counts, [float(np.median(v)) for v in per], "-o", color=colors[arm], label=labels[arm], ms=4, lw=2)
        ax.set_xscale("log", base=2)
        ticks = sorted({c["runs"] for row in rows(runs, q) for c in row["curve"]})
        ax.set_xticks(ticks, [str(m) for m in ticks])
        ax.minorticks_off()
        ax.set_yscale("log")
        ax.set_xlabel("training runs seen")
        ax.set_ylabel("extra error variance over the exact filter (%, log)")
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.legend(fontsize=8.5, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def runs_need(t, arm, total):
    """The runs an arm needs to come within reach, and whether that is a bound: (runs, exact?). Scratch on all of
    the layout's runs is within reach by definition, so a scratch curve that never reaches needs more than its last
    point and at most `total`."""
    need = t["runs_needed"][arm]
    if need is not None:
        return need, True
    last = max(c["runs"] for c in t["curve"] if c["runs"] < total)      # S4a's curve also holds scratch's all
    return (last, False) if arm == "scratch" else (None, False)


def need_ratios(rows_, arm, total):
    """Per layout, the runs `arm` needs over the runs scratch needs, as (low, high) bounds: equal when scratch
    reached on its curve; (arm / total, arm / last point) when it had not; infinite when `arm` never reached."""
    out = []
    for t in rows_:
        mc, _ = runs_need(t, arm, total)
        ms, exact = runs_need(t, "scratch", total)
        if mc is None:
            out.append((float("inf"), float("inf")))
        elif exact:
            out.append((mc / ms, mc / ms))
        else:
            out.append((mc / total, mc / ms))
    return out


def match_runs(t, arm, m, key="over_exact", total=None):
    """The runs scratch needs to match what `arm` reaches with m runs: the first place scratch's curve (its all-runs
    point included) comes down to that excess, interpolated in log runs and log excess between its points. Returns
    (runs, exact?): (last point, False) when scratch never comes down to it, meaning more than that; (None, False)
    when `arm` has no value at m. S4a's curve holds scratch's 20-run point; S8's records it apart (`full_scratch`,
    pass `total`), score its runs by `over_exact_partial`, and may lack a point where its count failed."""
    at = next((c for c in t["curve"] if c["runs"] == m), None)
    if at is None or arm not in at:
        return None, False
    target = at[arm][key] - 1
    pts = [(c["runs"], c["scratch"][key] - 1) for c in sorted(t["curve"], key=lambda c: c["runs"]) if "scratch" in c]
    if total is not None and "full_scratch" in t:
        pts.append((total, t["full_scratch"] - 1))
    if pts[0][1] <= target:
        return pts[0][0], True
    for (n0, e0), (n1, e1) in itertools.pairwise(pts):
        if e1 <= target:
            f = (np.log(e0) - np.log(target)) / (np.log(e0) - np.log(e1))
            return float(np.exp(np.log(n0) + f * (np.log(n1) - np.log(n0)))), True
    return pts[-1][0], False


def s4_worth(runs, arm="transfer", label="carried readout"):
    """How many of the new layout's runs the carried readout is worth: for each count of runs it learned from, the
    runs learning from scratch needs to match it (faint: layouts; solid: the median; triangles: scratch had not matched
    it by its last point). Above the dashed line the carried readout saves data; above the dotted one, by 3 times."""
    qs = levels(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(6.2 * len(qs), 4.3), squeeze=False)
    for ax, q in zip(axes[0], qs):
        rs_ = rows(runs, q)
        counts = sorted({c["runs"] for t in rs_ for c in t["curve"] if arm in c})
        top = max(c["runs"] for t in rs_ for c in t["curve"])
        med = []
        for i, m in enumerate(counts):
            vals = [match_runs(t, arm, m) for t in rs_]
            xs = m * np.exp(np.linspace(-0.12, 0.12, len(vals)))
            for x, (v, exact) in zip(xs, vals):
                if exact:
                    ax.scatter(x, v, s=16, color=C["nominal"], alpha=0.45, lw=0)
                else:
                    ax.scatter(x, top * 1.18, s=26, marker="^", color=C["nominal"], alpha=0.45, lw=0)
            med.append(float(np.median([v if exact else np.inf for v, exact in vals])))
        fin = [(m, v) for m, v in zip(counts, med) if np.isfinite(v)]
        ax.plot(*zip(*fin), "-o", color=C["nominal"], lw=2, ms=5, label=f"{label}: median")
        for m, v in zip(counts, med):
            if not np.isfinite(v):                       # more than half the layouts not matched by scratch
                ax.scatter(m, top * 1.18, s=60, marker="^", color=C["nominal"], zorder=3)
        xx = np.array([0.8, 20])
        ax.plot(xx, xx, "--", color=C["muted"], lw=1, label="worth its own runs (no saving)")
        ax.plot(xx, 3 * xx, ":", color=C["muted"], lw=1.2, label="worth 3 times its runs (the sentinel's mark)")
        ax.axhline(top, color=C["off"], lw=0.8)
        ax.text(0.85, top * 1.05, f"scratch with all {top} runs", fontsize=8, color=C["muted"], va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xlim(0.8, 20)
        ax.set_ylim(0.8, top * 1.4)
        ax.set_xticks(counts, [str(m) for m in counts])
        ax.set_yticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.minorticks_off()
        ax.set_xlabel("the new layout's runs the carried readout learned from")
        ax.set_ylabel("runs scratch needs to match it (log)")
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("What the carried readout is worth, in the new layout's runs", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s4_table(runs, arm="transfer"):
    """Layout by layout, both levels: what scratch reaches with every run, the runs each needs to come within reach
    of it, and the two registered comparisons (4 runs; 16 runs against scratch's with every run)."""
    exp = runs[0]["dir"].parent.name
    total = int(runs[0]["meta"]["config"][exp]["train_runs"])
    reach = float(runs[0]["meta"]["config"][exp]["reach"])
    lines = [(f"| Level | Seed · layout (source) | Scratch, all {total} runs | Reach (×{reach:g}) | Runs needed: scratch · "
              "carried | 4 runs: scratch · carried | 16 runs: carried ÷ scratch's all |"), "|---" * 7 + "|"]
    for q in levels(runs):
        for r in runs:
            for t in r["metrics"]["rows"]:
                if float(t["q"]) != q:
                    continue
                ref = 100 * (t["scratch_all"] - 1)
                at = {c["runs"]: c for c in t["curve"]}
                parts = []
                for a in ("scratch", arm):
                    m, exact = runs_need(t, a, total)
                    parts.append("> 16" if m is None else (f"{m}" if exact else f"> {m}"))
                four = (f"{viz.fmt(100 * (at[4]['scratch']['over_exact'] - 1), 3)}% · "
                        f"{viz.fmt(100 * (at[4][arm]['over_exact'] - 1), 3)}%")
                sixteen = viz.fmt((at[16][arm]["over_exact"] - 1) / (t["scratch_all"] - 1), 3)
                lines.append(f"| {level_name(runs, q)} | {seed_of(r)} · {t['layout']} ({t['source']}) | "
                             f"{viz.fmt(ref, 3)}% | {viz.fmt(reach * ref, 3)}% | {' · '.join(parts)} | {four} | "
                             f"{sixteen} |")
    return Markdown("\n".join(lines))


def s4b_table(runs):
    """Layout by layout: how many bodies' kinds the gates name at each count of runs, the springs' scales' error,
    and the three arms' excess with 4 runs."""
    lines = [("| Seed · layout | Kinds named with 1 · 2 · 4 · 8 · 16 runs | Scales' error, 4 runs | "
              "4 runs: gated · told the kinds · scratch |"), "|---" * 4 + "|"]
    for r in runs:
        for t in r["metrics"]["rows"]:
            at = {c["runs"]: c for c in t["curve"]}
            named = " · ".join(f"{at[m]['gated']['kinds_right']}" for m in sorted(at)) + f" (of {len(t['body_kind'])})"
            ex = " · ".join(f"{viz.fmt(100 * (at[4][a]['over_exact'] - 1), 3)}%" for a in ("gated", "oracle", "scratch"))
            lines.append(f"| {seed_of(r)} · {t['layout']} | {named} | {viz.fmt(100 * at[4]['gated']['scale_error'], 3)}% | "
                         f"{ex} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S7

S7_ARMS = {"open": "no pushes", "lqg_16": "true model, 16 ticks ahead", "graph_16": "graph, 16 ticks ahead",
           "lqg_64": "true model, 64 ticks ahead", "graph_64": "graph, 64 ticks ahead",
           "graph": "graph, to the episode's end", "true_axes": "graph at the true axes, to the end",
           "habit": "habit: the motor family's readout, no planning"}
S7_COLOR = {"open": C["off"], "lqg_16": C["muted"], "graph_16": C["spring"], "lqg_64": C["muted"],
            "graph_64": C["spring"], "graph": C["nominal"], "true_axes": C["in"], "habit": C["out"]}


def s7_rows(runs, q=None, band=None, goal=None, rho=None):
    return [r for r in rows(runs, q) if (band is None or r["band"] == band) and (goal is None or r["goal"] == goal)
            and (rho is None or float(r["rho"]) == float(rho))]


def s7_rhos(runs):
    return sorted({float(r["rho"]) for r in rows(runs)}, reverse=True)


def row_levels(runs):
    """The noise levels in the rows (main, louder, first): for stages whose summary is keyed by more than the level."""
    return sorted({float(r["q"]) for r in rows(runs)}, reverse=True)


def s7_share(runs, band):
    """The share of LQG's gain over doing nothing that each controller keeps, (open - it) / (open - LQG), for one band:
    a panel per goal and push cost; dots are layouts (filled: main level; open: quietest), bars the medians. A share
    below -20% is drawn as an arrowhead at the panel's edge with its value beside it."""
    qs, rhos = row_levels(runs), s7_rhos(runs)
    combos = [(g, r) for g in ("still", "hold") for r in rhos]
    fig, axes = plt.subplots(1, len(combos), figsize=(4.0 * len(combos), 4.4), sharey=True)
    arms = list(S7_ARMS)
    floor = -20.0                                   # shares below this are drawn at the edge, their value written
    for ax, (goal, rho) in zip(axes, combos):
        clipped = False
        for y, arm in enumerate(arms):
            for qi, q in enumerate(qs):
                v = np.array([100 * r["share_of_gain"][arm] for r in s7_rows(runs, q, band, goal, rho)])
                if not len(v):
                    continue
                jit = np.linspace(-0.2, 0.2, len(v)) + (0.06 if qi else -0.06)
                off = v < floor
                ax.scatter(v[~off], y + jit[~off], s=16, color=S7_COLOR[arm], alpha=0.8,
                           facecolors=S7_COLOR[arm] if qi == 0 else "none")
                for val, yy in zip(v[off], y + jit[off]):
                    clipped = True
                    ax.scatter([floor], [yy], s=30, marker="<", color=S7_COLOR[arm],
                               facecolors=S7_COLOR[arm] if qi == 0 else "none")
                    ax.annotate(f"{val:.0f}%".replace("-", "−"), (floor, yy), xytext=(6, 0), textcoords="offset points",
                                va="center", fontsize=8, color=C["muted"])
                if qi == 0:
                    ax.plot([max(np.median(v), floor)] * 2, [y - 0.35, y + 0.35], color=S7_COLOR[arm], lw=2.2)
        if clipped:
            ax.set_xlim(floor - 6, 106)
        ax.axvline(100, color=C["actual"], lw=0.8, ls=":")
        ax.axvline(0, color=C["muted"], lw=0.8, ls=":")
        ax.set_title(f"{goal}, push cost {viz.fmt(rho, 2)}", fontsize=10)
        ax.set_xlabel("share of LQG's gain kept (%)")
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([S7_ARMS[a] for a in arms], fontsize=8.5)
        ax.set_ylim(len(arms) - 0.5, -0.6)
    fig.suptitle(f"What each controller keeps of LQG's gain · {'every body sensed' if band == 'full' else 'one body hidden'}"
                 " (bars: main level's median; open dots: quietest)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s7_example(runs):
    """One test run (layout 0 of the first seed, main level, every body sensed, the gentler push cost): the swing
    left in the sensed bodies, and the pushes, for doing nothing, LQG, the graph's plan and the habit; then the held
    body's tilt against its goal."""
    a = runs[0]["arrays"]
    b, held = int(a["example/burn"]), int(a["example/held"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    t0 = b - 40
    for arm, col in (("open", C["off"]), ("lqg", C["actual"]), ("graph", C["nominal"]), ("habit", C["out"])):
        x = a[f"still/{arm}/tilts"]
        axes[0].plot(np.arange(t0, len(x)), np.sqrt((x[t0:] ** 2).sum(1)), color=col, lw=1.2, label=S7_ARMS.get(arm, "LQG"))
        u = a[f"still/{arm}/pushes"]
        axes[1].plot(np.arange(t0, len(u)), np.sqrt((u[t0:] ** 2).sum(1)), color=col, lw=1.0)
        h = a[f"hold/{arm}/tilts"][:, 2 * held:2 * held + 2]
        axes[2].plot(np.arange(t0, len(h)), h[t0:, 0], color=col, lw=1.1)
    for ax in axes:
        ax.axvline(b, color=C["muted"], lw=0.8, ls=":")
        ax.set_xlabel("tick (dotted: the episode starts)")
    axes[0].set_ylabel("swing left, every sensed tilt (rod lengths)")
    axes[0].set_title("Goal 'still': calm the swinging")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set_ylabel("push, both pushed bodies (rad/s²)")
    axes[1].set_title("What it costs: the pushes")
    axes[2].set_ylabel("held body's first tilt (rod lengths)")
    axes[2].set_title("Goal 'hold': one body held off centre")
    fig.suptitle("Planning by lowering the energy ahead, in closed loop", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s7_table(runs):
    """Medians over layouts: cost over LQG and share of its gain, every arm, band, goal and push cost, per level."""
    lines = ["| Level | Band | Goal | Push cost | " + " | ".join(S7_ARMS[a] for a in S7_ARMS if a != "open")
             + " | no pushes |", "|---" * (5 + len(S7_ARMS) - 1) + "|"]
    for q in row_levels(runs):
        for band in ("full", "hidden"):
            for goal in ("still", "hold"):
                for rho in s7_rhos(runs):
                    sel = s7_rows(runs, q, band, goal, rho)
                    if not sel:
                        continue
                    cell = lambda a, sel=sel: (f"{viz.fmt(float(np.median([r['over_lqg'][a] for r in sel])), 4)} "
                                               f"({viz.fmt(100 * float(np.median([r['share_of_gain'][a] for r in sel])), 3)}%)")
                    lines.append(f"| {level_name(runs, q)} | {band} | {goal} | {viz.fmt(rho, 2)} | "
                                 + " | ".join(cell(a) for a in S7_ARMS if a != "open") + f" | {cell('open')} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S7d

S7D_CONDITIONS = {"quiet": "quiet: no pushes", "random": "random pushes (white)",
                  "resonant": "resonant: a mode drawn at random", "seek": "chosen: Wynn's rule"}
S7D_COLOR = {"quiet": C["muted"], "random": C["out"], "resonant": C["in"], "seek": C["nominal"]}


def s7d_reveal(runs):
    """A row per level. Left: each run's median spring-angle error under each condition (dots: runs, filled when the
    top eight pairs are exactly the springs; bars: medians). Middle: run by run, chosen pushes against random ones.
    Right: the least-seen direction's variance each condition left, in sense-noise variances."""
    qs = row_levels(runs)
    fig, axes = plt.subplots(len(qs), 3, figsize=(15.5, 4.0 * len(qs)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.5, 1, 1]})
    conds = [c for c in S7D_CONDITIONS if c in rows(runs)[0]["conditions"]]
    for i, q in enumerate(qs):
        sel = rows(runs, q)
        for col, key in ((0, "angle_deg"), (2, "seen_least")):
            ax = axes[i, col]
            for y, c in enumerate(conds):
                v = np.array([r["conditions"][c][key] for r in sel])
                ex = np.array([bool(r["conditions"][c]["exact"]) for r in sel])
                jit = np.linspace(-0.25, 0.25, len(v))
                ax.scatter(v[ex], y + jit[ex], s=16, color=S7D_COLOR[c])
                ax.scatter(v[~ex], y + jit[~ex], s=16, facecolors="none", edgecolors=S7D_COLOR[c])
                ax.plot([np.median(v)] * 2, [y - 0.35, y + 0.35], color=S7D_COLOR[c], lw=2.2)
                ax.annotate(viz.fmt(float(np.median(v)), 2), (np.median(v), y - 0.38), fontsize=8, ha="center",
                            va="bottom", color=S7D_COLOR[c])
            ax.set_xscale("log")
            _plain_log(ax)
            ax.set_yticks(range(len(conds)))
            ax.set_yticklabels([f"{S7D_CONDITIONS[c]}: {sum(bool(r['conditions'][c]['exact']) for r in sel)} of "
                                f"{len(sel)} exact" for c in conds] if col == 0 else [], fontsize=8.5)
            ax.set_ylim(len(conds) - 0.5, -0.6)
        axes[i, 0].set_xlabel("springs' median angle error (degrees)")
        axes[i, 0].set_title(f"{level_name(runs, q).capitalize()} level: what one run teaches", fontsize=10)
        axes[i, 2].axvline(1.0, color=C["actual"], lw=0.8, ls=":")
        axes[i, 2].set_xlabel("least-seen direction's variance (noise variances)")
        axes[i, 2].set_title("Least-seen direction (dotted: noise alone)", fontsize=10)
        ax = axes[i, 1]
        b = np.array([r["conditions"]["seek"]["angle_deg"] for r in sel])
        others = [c for c in ("random", "resonant") if c in sel[0]["conditions"]]
        vals = {c: np.array([r["conditions"][c]["angle_deg"] for r in sel]) for c in others}
        lo = min([b.min()] + [v.min() for v in vals.values()]) / 1.5
        hi = max([b.max()] + [v.max() for v in vals.values()]) * 1.5
        ax.plot([lo, hi], [lo, hi], color=C["muted"], lw=0.8, ls=":")
        for c in others:
            ax.scatter(vals[c], b, s=20, color=S7D_COLOR[c], alpha=0.8,
                       label=f"against {S7D_CONDITIONS[c].split(':')[0]}: chosen below in {int((b < vals[c]).sum())}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log(ax)
        _plain_log(ax, "y")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("the other pushes: angle error (degrees)")
        ax.set_ylabel("chosen pushes: angle error (degrees)")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.set_title("Run by run (below the diagonal: chosen better)", fontsize=10)
    fig.suptitle("What one run's pushes reveal: white, resonant at random, or chosen for information (same power)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s7d_table(runs):
    """Per level and condition: runs read exactly, and medians of the AUROC, the angle error, the least-seen
    direction's variance, the pushes' mean square and the swing."""
    lines = [("| Level | Condition | Springs read exactly | AUROC | Angle error (°) | Least seen (noise variances) "
              "| Push, mean square | Swing (mean squared tilt) |"), "|---" * 8 + "|"]
    for q in row_levels(runs):
        sel = rows(runs, q)
        for c, name in S7D_CONDITIONS.items():
            if c not in sel[0]["conditions"]:
                continue
            med = lambda k, c=c, sel=sel: float(np.median([r["conditions"][c][k] for r in sel]))
            lines.append(f"| {level_name(runs, q)} | {name} | "
                         f"{sum(bool(r['conditions'][c]['exact']) for r in sel)} of {len(sel)} | "
                         f"{viz.fmt(med('auroc'), 3)} | {viz.fmt(med('angle_deg'), 3)} | {viz.fmt(med('seen_least'), 3)} | "
                         f"{viz.fmt(med('push_power'), 3)} | {viz.fmt(med('swing'), 3)} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S6

S6_ARMS = {"cva": "black box: subspace identification (CVA)", "sensed_only": "the sensed bodies' own graph",
           "scratch": "from scratch: counted, completed, learned through its filter",
           "told": "told the structure, learned through its filter (S2b)"}
S6_COLOR = {"cva": C["out"], "sensed_only": C["off"], "scratch": C["nominal"], "told": C["spring"]}
S6_HCOLOR = {1: C["nominal"], 2: C["out"]}


def s6_pairs(runs, runs_s2b=None, q=None, h=None):
    """(S6's row, S2b's row on the same seed, layout, level and hidden bodies, or None) for each setting."""
    told = {(seed_of(r), row["layout"], float(row["q"]), tuple(row["hidden"])): row
            for r in runs_s2b or [] for row in r["metrics"]["rows"]}
    return [(row, told.get((seed_of(r), row["layout"], float(row["q"]), tuple(row["hidden"]))))
            for r in runs for row in r["metrics"]["rows"]
            if (q is None or float(row["q"]) == float(q)) and (h is None or len(row["hidden"]) == h)]


def s6_excess(row, told, arm):
    """An arm's error on the sensed bodies over the exact partial filter's, minus one; None where it did not run."""
    if arm == "told":
        tf = None if told is None else told["arms"].get("through_filter")
        return None if tf is None else tf["over_exact_partial"] - 1
    a = row["arms"].get(arm)
    return None if not isinstance(a, dict) or "over_exact_partial" not in a else a["over_exact_partial"] - 1


def s6_count(runs):
    """The residual's singular values over the noise's, every setting: what the sensed channels' fit cannot explain.
    One line per setting, coloured by how many bodies were hidden; dotted, the threshold that counts a direction."""
    qs = row_levels(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(6.2 * len(qs), 3.9), squeeze=False)
    factor = float(runs[0]["meta"]["config"]["s6"]["rank_factor"])
    for ax, q in zip(axes[0], qs):
        right = {1: 0, 2: 0}
        total = {1: 0, 2: 0}
        for row, _ in s6_pairs(runs, None, q):
            h = len(row["hidden"])
            sv = np.array(row["arms"]["count"]["singular_over_median"])
            ax.plot(np.arange(1, len(sv) + 1), sv, color=S6_HCOLOR[h], lw=1.0, alpha=0.6, marker="o", ms=2.5)
            right[h] += bool(row["arms"]["count"]["right"])
            total[h] += 1
        ax.axhline(factor, color=C["actual"], lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel("singular value of the residual, largest first")
        ax.set_ylabel("over the noise's (median of the smaller half)")
        ax.set_title(f"{level_name(runs, q).capitalize()} level: count right for one hidden in {right[1]} of "
                     f"{total[1]}, for two in {right[2]} of {total[2]}", fontsize=10)
        for h in (1, 2):
            ax.plot([], [], color=S6_HCOLOR[h], label=f"{h} hidden {'body' if h == 1 else 'bodies'}")
        ax.legend(fontsize=8.5, frameon=False)
    fig.suptitle("Counting what it cannot see: the sensed channels' unexplained pull", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def s6_arms(runs, runs_s2b=None):
    """Each predictor's error on the sensed bodies over the exact filter given the same readings, each layout: a panel
    per number hidden (rows) and level (columns); bars are medians."""
    qs = row_levels(runs)
    hs = sorted({len(r["hidden"]) for r in rows(runs)})
    arms = list(S6_ARMS)
    fig, axes = plt.subplots(len(hs), len(qs), figsize=(6.6 * len(qs), 1.0 * len(arms) * len(hs) + 2.2), sharey=True,
                             squeeze=False)
    for i, h in enumerate(hs):
        for j, q in enumerate(qs):
            ax = axes[i, j]
            pairs = s6_pairs(runs, runs_s2b, q, h)
            for y, arm in enumerate(arms):
                v = [s6_excess(row, told, arm) for row, told in pairs]
                v = 100 * np.array([x for x in v if x is not None])
                if not len(v):
                    ax.text(0.02, y, "not run", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center",
                            color=C["muted"])
                    continue
                ax.scatter(v, np.full(len(v), y) + np.linspace(-0.2, 0.2, len(v)), s=18, color=S6_COLOR[arm],
                           alpha=0.85)
                med = float(np.median(v))
                ax.plot([med] * 2, [y - 0.35, y + 0.35], color=S6_COLOR[arm], lw=2.4)
                ax.text(1.01, y, viz.fmt(med, 3) + "%", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center")
            ax.set_xscale("symlog", linthresh=1.0)
            ax.axvline(0, color=C["actual"], lw=0.8)
            ax.set_title(f"{h} hidden · {level_name(runs, q)} level", fontsize=10)
            ax.set_yticks(range(len(arms)))
            ax.set_yticklabels([S6_ARMS[a] for a in arms], fontsize=8.5)
            ax.set_ylim(len(arms) - 0.5, -0.6)
            if i == len(hs) - 1:
                ax.set_xlabel("sensed bodies: excess over the exact filter, same readings (%)")
    fig.suptitle("Predicting through a narrow band, from scratch", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s6_table(runs, runs_s2b=None):
    """Per level and number hidden: the count, the structure read (one hidden), and each predictor's median excess."""
    lines = [("| Level | Hidden | Count right | Directions, bodies, springs right | "
              + " | ".join(S6_ARMS.values()) + " | Scratch ÷ told (excess, median) |"), "|---" * (5 + len(S6_ARMS)) + "|"]
    for q in row_levels(runs):
        for h in sorted({len(r["hidden"]) for r in rows(runs)}):
            pairs = s6_pairs(runs, runs_s2b, q, h)
            n = len(pairs)
            count = sum(bool(row["arms"]["count"]["right"]) for row, _ in pairs)
            sc = [row["arms"].get("scratch") or row["arms"].get("scratch_structure") for row, _ in pairs]
            sc = [x for x in sc if x]
            struct = (f"{sum(x['directions_right'] for x in sc)}, {sum(x['bodies_right'] for x in sc)}, "
                      f"{sum(x['exact_graph'] for x in sc)} of {n}") if sc else "—"
            cells = []
            for arm in S6_ARMS:
                v = [s6_excess(row, told, arm) for row, told in pairs]
                v = [x for x in v if x is not None]
                cells.append(f"{viz.fmt(100 * float(np.median(v)), 3)}%" if v else "—")
            ratio = [s6_excess(row, told, "scratch") / s6_excess(row, told, "told") for row, told in pairs
                     if s6_excess(row, told, "scratch") is not None and s6_excess(row, told, "told")]
            lines.append(f"| {level_name(runs, q)} | {h} | {count} of {n} | {struct} | " + " | ".join(cells)
                         + f" | {viz.fmt(float(np.median(ratio)), 3) if ratio else '—'} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S7a

S7A_ONE = {"part1": "Part 1's best readout", "graph": "the graph (G4's design, S0's learner)",
           "vertices": "its vertices alone"}
S7A_FREE = {"true_model": "the true model", "part1": "Part 1's best readout", "graph_sense": "the graph, noise at the senses",
            "graph_reservoir": "the graph, noise in its reservoirs", "vertices_sense": "its vertices alone"}
S7A_COLOR = {"true_model": C["actual"], "part1": C["spring"], "graph": C["nominal"], "graph_sense": C["nominal"],
             "graph_reservoir": C["in"], "vertices": C["off"], "vertices_sense": C["off"]}
G2_EXCESS = {"main": 0.005, "quietest": 0.009}        # G2's graph, excess NLL per tilt over the exact filter's


def _plain_log(ax, axis="x"):
    """A log axis labelled in plain numbers."""
    from matplotlib.ticker import FuncFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_formatter(FuncFormatter(lambda v, _: viz.fmt(v, 2)))
    a.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def _strip(ax, values, y, color, fmt=3, suffix="", colors=None):
    """Values as dots along y with their median as a bar; `colors`, one per value, overrides `color` for the dots."""
    v = np.asarray(values, float)
    ax.scatter(v, np.full(len(v), y) + np.linspace(-0.2, 0.2, len(v)), s=18, color=colors or color, alpha=0.85)
    med = float(np.median(v))
    ax.plot([med] * 2, [y - 0.35, y + 0.35], color=color, lw=2.4)
    ax.text(1.01, y, viz.fmt(med, fmt) + suffix, transform=ax.get_yaxis_transform(), fontsize=8.5, va="center")
    return med


def s7a_samplers(runs):
    """Left, per level: one step ahead, each predictor's excess negative log-likelihood per tilt over the exact
    filter's (dotted: G2's graph). Right: running free, how far each sampler's spectrum sits from the real runs'
    (dotted: the true model's own, the sampling noise)."""
    qs = levels(runs)
    fig, axes = plt.subplots(len(qs), 2, figsize=(14, 2.9 * len(qs) + 0.8), squeeze=False)
    for i, q in enumerate(qs):
        sel = rows(runs, q)
        ax = axes[i, 0]
        for y, (m, name) in enumerate(S7A_ONE.items()):
            _strip(ax, [r["one_step"][m]["excess_nll"] for r in sel], y, S7A_COLOR[m], 2)
        ax.axvline(G2_EXCESS[level_name(runs, q)], color=C["actual"], lw=0.8, ls=":")
        ax.set_xscale("log")
        _plain_log(ax)
        ax.set_yticks(range(len(S7A_ONE)))
        ax.set_yticklabels(list(S7A_ONE.values()), fontsize=8.5)
        ax.set_ylim(len(S7A_ONE) - 0.5, -0.6)
        ax.set_title(f"{level_name(runs, q).capitalize()} level: one step ahead (dotted: G2's graph)", fontsize=10)
        ax.set_xlabel("excess negative log-likelihood over the exact filter's (nats per tilt)")
        ax = axes[i, 1]
        for y, (m, name) in enumerate(S7A_FREE.items()):
            _strip(ax, [r["free_run"][m]["spectrum_distance"] for r in sel], y, S7A_COLOR[m], 2)
        ax.axvline(float(np.median([r["free_run"]["true_model"]["spectrum_distance"] for r in sel])), color=C["actual"],
                   lw=0.8, ls=":")
        ax.set_xscale("log")
        _plain_log(ax)
        ax.set_yticks(range(len(S7A_FREE)))
        ax.set_yticklabels(list(S7A_FREE.values()), fontsize=8.5)
        ax.set_ylim(len(S7A_FREE) - 0.5, -0.6)
        ax.set_title("Running free: spectrum against the real runs' (dotted: the true model's)", fontsize=10)
        ax.set_xlabel("RMS gap between log spectra (decades)")
    fig.suptitle("Does the model run like the world?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s7a_table(runs):
    """Medians per level: one step (excess NLL, 90% coverage) and running free (variance ratio, spectrum, coupling)."""
    lines = ["| Level | Predictor | Excess NLL (nats per tilt) | In the central 90% |", "|---|---|---|---|"]
    for q in levels(runs):
        sel = rows(runs, q)
        for m, name in {"exact": "exact filter", **S7A_ONE}.items():
            lines.append(f"| {level_name(runs, q)} | {name} | "
                         f"{viz.fmt(float(np.median([r['one_step'][m]['excess_nll'] for r in sel])), 3)} | "
                         f"{viz.fmt(100 * float(np.median([r['one_step'][m]['coverage'] for r in sel])), 3)}% |")
    lines += ["", "| Level | Sampler | Variance ÷ real | Spectrum gap (decades) | Spring coupling error |",
              "|---|---|---|---|---|"]
    for q in levels(runs):
        sel = rows(runs, q)
        for m, name in S7A_FREE.items():
            med = lambda k, m=m, sel=sel: float(np.median([r["free_run"][m][k] for r in sel]))
            lines.append(f"| {level_name(runs, q)} | {name} | {viz.fmt(med('var_ratio'), 3)} | "
                         f"{viz.fmt(med('spectrum_distance'), 3)} | {viz.fmt(med('coupling_error'), 3)} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S7b

def s7b_horizons(runs):
    """(a) Per level: the error h ticks ahead over the exact filter's, rolled forward and read directly; thin lines
    are layouts, thick the medians."""
    qs = levels(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(6.4 * len(qs), 4.0), squeeze=False, sharey=True)
    top = max(r["horizons"][h][m] for r in rows(runs) for h in r["horizons"] for m in ("rolled", "direct"))
    for ax, q in zip(axes[0], qs):
        sel = rows(runs, q)
        hs = sorted(int(h) for h in sel[0]["horizons"])
        for m, col, name in (("rolled", C["nominal"], "rolled forward"), ("direct", C["out"], "direct readout")):
            V = np.array([[r["horizons"][str(h)][m] for h in hs] for r in sel])
            for v in V:
                ax.plot(hs, v, color=col, lw=0.7, alpha=0.45)
            ax.plot(hs, np.median(V, 0), color=col, lw=2.4, marker="o", label=name)
        ax.axhline(1.0, color=C["actual"], lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        _plain_log(ax, "y")
        ax.set_yticks([t for t in (1, 1.5, 2, 3, 5, 8) if t <= 1.05 * top])   # the range spans less than a decade
        ax.set_xticks(hs)
        ax.set_xticklabels([str(h) for h in hs])
        ax.set_xlabel("ticks ahead")
        ax.set_title(f"{level_name(runs, q).capitalize()} level", fontsize=10)
        ax.legend(fontsize=8.5, frameon=False)
    axes[0, 0].set_ylabel("error variance ÷ the exact filter's")
    fig.suptitle("How far ahead the model holds: rolled forward, or read directly", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def s7b_swings(runs):
    """(b) Per swing: the default readout's error over the linear readout's h ticks ahead; thin lines are layouts,
    thick the medians; dotted, N1's trained networks 16 steps ahead."""
    sw = [row for r in runs for row in r["metrics"]["swings"]]
    amps = sorted({row["swing"] for row in sw})
    fig, axes = plt.subplots(1, len(amps), figsize=(4.6 * len(amps), 3.8), squeeze=False, sharey=True)
    for ax, amp in zip(axes[0], amps):
        sel = [row for row in sw if row["swing"] == amp]
        hs = sorted(int(h) for h in sel[0]["horizons"])
        V = np.array([[row["horizons"][str(h)]["default_over_linear"] for h in hs] for row in sel])
        for v in V:
            ax.plot(hs, v, color=C["nominal"], lw=0.7, alpha=0.45)
        ax.plot(hs, np.median(V, 0), color=C["nominal"], lw=2.4, marker="o")
        ax.axhspan(0.60, 0.72, xmin=0, xmax=1, color=C["muted"], alpha=0.12)
        ax.axhline(1.0, color=C["actual"], lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks(hs)
        ax.set_xticklabels([str(h) for h in hs])
        ax.set_xlabel("ticks ahead")
        ax.set_title(f"swing {viz.fmt(amp, 2)} rod lengths", fontsize=10)
    axes[0, 0].set_ylabel("default readout's error ÷ linear readout's")
    fig.suptitle("Where the world bends: the default readout further ahead (band: N1's networks, 16 steps)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s7b_table(runs):
    """Medians: (a) per level and horizon, rolled and direct over the exact filter; (b) per swing and horizon."""
    qs = levels(runs)
    hs = sorted(int(h) for h in rows(runs)[0]["horizons"])
    lines = ["| Level | " + " | ".join(f"{h} ahead: rolled · direct" for h in hs) + " |", "|---" * (len(hs) + 1) + "|"]
    for q in qs:
        sel = rows(runs, q)
        med = lambda h, m, sel=sel: viz.fmt(float(np.median([r["horizons"][str(h)][m] for r in sel])), 3)
        lines.append(f"| {level_name(runs, q)} | " + " | ".join(f"{med(h, 'rolled')} · {med(h, 'direct')}" for h in hs)
                     + " |")
    sw = [row for r in runs for row in r["metrics"]["swings"]]
    hs2 = sorted(int(h) for h in sw[0]["horizons"])
    lines += ["", "| Swing | " + " | ".join(f"{h} ahead" for h in hs2) + " |", "|---" * (len(hs2) + 1) + "|"]
    for amp in sorted({row["swing"] for row in sw}):
        sel = [row for row in sw if row["swing"] == amp]
        lines.append(f"| {viz.fmt(amp, 2)} | " + " | ".join(
            viz.fmt(float(np.median([row["horizons"][str(h)]["default_over_linear"] for row in sel])), 3) for h in hs2)
            + " |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S5

def s5_margins(runs):
    """How clearly each reading was made, every layout (filled: main level; open: quietest). Left: the directions,
    the best split's residual against the runner-up's. Middle: the bodies, the best pairing's score against the next.
    Right: the learned graph's excess over the graph told the bodies and springs."""
    qs = levels(runs)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for qi, q in enumerate(qs):
        sel = rows(runs, q)
        for r in sel:
            ok = r["directions"]["right"]
            axes[0].scatter(r["directions"]["residual"], r["directions"]["runner_up"], s=24,
                            color=C["nominal"] if ok else C["out"], facecolors=None if qi == 0 else "none",
                            edgecolors=C["nominal"] if ok else C["out"])
            sc = r["pairing"]["scores"]
            if len(sc) > 1:
                ok = r["pairing"]["right"]
                axes[1].scatter(sc[0], sc[1], s=24, color=C["nominal"] if ok else C["out"],
                                facecolors=None if qi == 0 else "none", edgecolors=C["nominal"] if ok else C["out"])
        v = [r["ratio_to_known"] for r in sel]
        _strip(axes[2], v, qi, C["nominal"], 3)
        allv = [r["ratio_to_known"] for r in rows(runs)]
        axes[2].set_xlim(min(0.95, min(allv) * 0.98), max(1.15, max(allv) * 1.05))
    for ax, what in ((axes[0], "split's residual"), (axes[1], "pairing's score")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        lo, hi = ax.get_xlim()[0], max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color=C["muted"], lw=0.8, ls=":")
        ax.set_xlabel(f"best {what}")
    axes[0].set_ylabel("runner-up split's residual")
    axes[1].set_ylabel("next pairing's score")
    axes[0].set_title("The two directions (blue: read right)", fontsize=10)
    axes[1].set_title("The bodies (blue: paired right)", fontsize=10)
    axes[2].axvline(1.0, color=C["actual"], lw=0.8, ls=":")
    axes[2].set_yticks(range(len(qs)))
    axes[2].set_yticklabels([f"{level_name(runs, q)} level" for q in qs])
    axes[2].set_ylim(len(qs) - 0.5, -0.6)
    axes[2].set_xlabel("learned graph's excess ÷ the graph told everything")
    axes[2].set_title("What not being told costs", fontsize=10)
    fig.suptitle("From scratch: how clearly the fit read the world (far above the diagonal = clear)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s5_table(runs):
    """Per level: the readings right, the springs kept, and the excess against the graph told everything."""
    lines = [("| Level | Directions right | Bodies paired right | Exactly the springs kept | Springs kept, true + false "
              "(median) | Excess ÷ told everything (median) | Told everything: excess (median) |"), "|---" * 7 + "|"]
    for q in levels(runs):
        sel = rows(runs, q)
        n = len(sel)
        tk = float(np.median([r["springs_found"]["true_kept"] for r in sel]))
        fk = float(np.median([r["springs_found"]["false_kept"] for r in sel]))
        lines.append(f"| {level_name(runs, q)} | {sum(r['directions']['right'] for r in sel)} of {n} | "
                     f"{sum(r['pairing']['right'] for r in sel)} of {n} | "
                     f"{sum(r['springs_found']['exact_graph'] for r in sel)} of {n} | {viz.fmt(tk, 2)} + {viz.fmt(fk, 2)} | "
                     f"{viz.fmt(float(np.median([r['ratio_to_known'] for r in sel])), 3)} | "
                     f"{viz.fmt(100 * (float(np.median([r['known_over_exact'] for r in sel])) - 1), 3)}% |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S8

S8_PARTS = {"directions": "directions_right", "bodies": "bodies_right", "springs": "exact_graph",
            "actuators": "actuators_right"}                     # what the reading finds, and the row's mark for each


def s8_rows(runs):
    """Every layout's row with its seed."""
    return [(seed_of(r), row) for r in runs for row in r["metrics"]["rows"]]


def s8_misread(row):
    """The parts of the structure a layout's reading got wrong (empty when all right, or when it read nothing)."""
    st = row.get("structure", {})
    return [name for name, key in S8_PARTS.items() if st and not st.get(key)]


def s8_transfers(runs):
    return [(seed_of(r), t) for r in runs for t in r["metrics"]["transfers"]]


def s8_criteria(runs):
    """The registered test's thresholds, from the run's own table (S8's, or S9c's: S8 in the damped world)."""
    return runs[0]["meta"]["config"][runs[0]["dir"].parent.name]["criteria"]


s8_need = runs_need       # S4a's rule, shared

def s8_test(runs):
    """The sentinel's test, layout by layout. Left: (1) the scratch graph's excess over the exact filter given the
    same band, against the graph told the structure. Middle: (2) each goal's cost over LQG's, and the share of LQG's
    gain kept. Right: (3) the excess as the layout's runs grow, from scratch and with a readout carried over."""
    crit = s8_criteria(runs)
    reach = float(runs[0]["meta"]["config"][runs[0]["dir"].parent.name]["reach"])
    rs_ = [(sd, r) for sd, r in s8_rows(runs) if "scratch" in r]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    wrong = False
    for sd, r in rs_:
        if "told" not in r:
            continue
        x, y = 100 * (r["told"]["over_exact_partial"] - 1), 100 * (r["scratch"]["over_exact_partial"] - 1)
        bad = s8_misread(r)
        wrong |= bool(bad)
        ax.scatter(x, y, s=30, marker=SEED_MARKERS[sd % len(SEED_MARKERS)], color=C["out"] if bad else C["nominal"])
        # the layout only: misread layouts cluster, and the table below names what each one misread
        ax.annotate(f"{sd}·{r['layout']}", (x, y), fontsize=7.5, xytext=(3, 3), textcoords="offset points",
                    color=C["out"] if bad else "black")
    # log axes: a misread layout's excess is a hundred times the others'
    ax.set_xscale("log")
    ax.set_yscale("log")
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    xs = np.geomspace(lo, hi, 50)
    ax.plot(xs, xs, color=C["muted"], lw=0.8, ls=":")
    ax.plot(xs, crit["prediction"] * xs, color=C["out"], lw=0.9, ls="--", label=f"{crit['prediction']} × told")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    _plain_log(ax, "x")
    _plain_log(ax, "y")
    if wrong:
        ax.scatter([], [], s=30, color=C["out"], label="a part of the structure misread (the table names it)")
    ax.set_xlabel("told the structure: excess over the exact filter (%)")
    ax.set_ylabel("from scratch: excess (%)")
    ax.set_title("(1) Prediction through the narrow band", fontsize=10)
    ax.legend(fontsize=8.5, frameon=False)
    ax = axes[1]
    for y, goal in enumerate(("still", "hold")):
        v = [r["goals"][goal]["over_lqg"] for _, r in rs_ if "goals" in r]
        sh = [100 * r["goals"][goal]["share_of_gain"] for _, r in rs_ if "goals" in r]
        if not sh:
            continue
        _strip(ax, sh, y, C["nominal"], 3, "%",
               colors=[C["out"] if s8_misread(r) else C["nominal"] for _, r in rs_ if "goals" in r])
        ax.text(0.99, y + 0.47, f"costs {float(np.median(v)):.4f} × LQG's (median)",
                transform=ax.get_yaxis_transform(), fontsize=8, ha="right", va="center")
    ax.axvline(100 * crit["goals_share"], color=C["out"], lw=0.9, ls="--")
    ax.axvline(100.0, color=C["actual"], lw=0.8, ls=":")
    ax.axvline(0.0, color=C["off"], lw=0.8, ls=":")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["still", "hold"])
    ax.set_ylim(1.75, -0.55)
    ax.set_xlabel("share of LQG's gain over doing nothing (%): 0 no pushes, 100 LQG; dashed: the criterion")
    ax.set_title("(2) Goals, its own model and filter", fontsize=10)
    ax = axes[2]
    for sd, t in s8_transfers(runs):
        full = 100 * (t["full_scratch"] - 1)
        for arm, col in (("scratch", C["off"]), ("carried", C["nominal"])):
            pts = [(c["runs"], 100 * (c[arm]["over_exact_partial"] - 1)) for c in t["curve"] if arm in c]
            if pts:
                ax.plot(*zip(*pts), color=col, lw=1.0, marker="o", ms=3, alpha=0.8)
        ax.scatter([20], [full], color=C["off"], marker="s", s=14)
        ax.plot([1, 20], [reach * full] * 2, color=C["muted"], lw=0.6, ls=":", alpha=0.6)
    from matplotlib.ticker import LogLocator
    ax.set_xscale("log", base=2)
    runs_ticks = sorted({c["runs"] for _, t in s8_transfers(runs) for c in t["curve"]} | {20})
    ax.set_xticks(runs_ticks)
    ax.set_xticklabels([str(m) for m in runs_ticks])
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    _plain_log(ax, "y")
    ax.set_xlabel("the layout's training runs")
    ax.set_ylabel("excess over the exact filter (%)")
    ax.plot([], [], color=C["off"], marker="o", label="from scratch (square: all 20)")
    ax.plot([], [], color=C["nominal"], marker="o", label="readout carried over")
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_title(f"(3) A new layout (dotted: within {reach} × scratch on all its runs)", fontsize=10)
    fig.suptitle("The sentinel's test, in a world no stage has seen", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s8_table(runs):
    """Layout by layout: what was read, and the three criteria."""
    total = int(runs[0]["meta"]["config"][runs[0]["dir"].parent.name]["train_runs"])
    tr = {(sd, t["layout"]): t for sd, t in s8_transfers(runs)}
    m0 = min((c["runs"] for _, t in s8_transfers(runs) for c in t["curve"]), default=2)
    lines = [("| Seed · layout | Count | Directions, bodies, springs, actuators read | Scratch excess | Told excess | "
              f"(1) ratio | (2) still ÷ LQG (share) | (2) hold ÷ LQG (share) | (3) scratch's runs to match carried's "
              f"first {m0} | (3, as registered) runs needed: scratch · carried |"), "|---" * 10 + "|"]
    for sd, r in s8_rows(runs):
        st = r.get("structure", {})
        read = " ".join("✓" if st.get(key) else "✗" for key in S8_PARTS.values()) if st else "—"
        ex = lambda arm, r=r: f"{viz.fmt(100 * (r[arm]['over_exact_partial'] - 1), 3)}%" if arm in r else "—"
        gl = lambda g, r=r: (f"{r['goals'][g]['over_lqg']:.4f} ({100 * r['goals'][g]['share_of_gain']:.1f}%)"
                             if "goals" in r else "—")
        t = tr.get((sd, r["layout"]))
        need, worth = "—", "—"
        if t:
            parts = []
            for arm in ("scratch", "carried"):
                m, exact = s8_need(t, arm, total)
                parts.append("never" if m is None else (f"{m}" if exact else f"> {m}"))
            need = " · ".join(parts)
            v, exact = match_runs(t, "carried", m0, key="over_exact_partial", total=total)
            worth = "not measured" if v is None else (viz.fmt(v, 3) if exact else f"> {v}")
        ratio = f"{r['criterion_prediction']:.3f}" if "criterion_prediction" in r else "—"
        lines.append(f"| {sd} · {r['layout']} | {r['count']['bodies']} | {read} | {ex('scratch')} | {ex('told')} | "
                     f"{ratio} | {gl('still')} | {gl('hold')} | {worth} | {need} |")
    return Markdown("\n".join(lines))


def s8_verdicts(runs):
    """The sentinel's three criteria as S8's report grades them: (1) the median ratio of excesses; (2) the share of
    LQG's gain, the lower of the two goals' medians, passing when both pass; (3) as adjusted on 6 Dec, the runs scratch
    needs to match what the carried readout reaches at the curve's first count (no carried readout there counts as 0,
    scratch never matching it as infinite). Each: {"median", "passes"}. S9c's report compares its own with S8's."""
    crit = s8_criteria(runs)
    total = int(runs[0]["meta"]["config"][runs[0]["dir"].parent.name]["train_runs"])
    rows_ = [r for _, r in s8_rows(runs)]
    n = len(rows_)
    pr = [r["criterion_prediction"] for r in rows_ if "criterion_prediction" in r]
    m1 = float(np.median(pr)) if pr else float("nan")
    out = {"prediction": {"median": m1, "passes": bool(pr) and len(pr) == n and m1 <= crit["prediction"]}}
    goals = []
    for goal in ("still", "hold"):
        sh = [r["goals"][goal]["share_of_gain"] for r in rows_ if "goals" in r]
        s2 = float(np.median(sh)) if sh else float("nan")
        goals.append((s2, bool(sh) and len(sh) == n and s2 >= crit["goals_share"]))
    out["goals"] = {"median": min(s for s, _ in goals), "passes": all(ok for _, ok in goals)}
    tr = s8_transfers(runs)
    m0 = min(c["runs"] for _, t in tr for c in t["curve"])
    worth = []
    for _, t in tr:
        v, exact = match_runs(t, "carried", m0, key="over_exact_partial", total=total)
        worth.append(0.0 if v is None else (v if exact else float("inf")))
    mw = float(np.median(worth)) if worth else float("nan")
    out["transfer"] = {"median": mw, "passes": len(worth) == n and mw >= round(m0 / crit["transfer"], 1)}
    return out


def s9c_read_exactly(rows_):
    """Layouts whose count, bodies, springs and actuators were all read exactly (S9c's expectation 1, as registered)."""
    return sum(r["count"]["bodies"] == 1 and all(r.get("structure", {}).get(S8_PARTS[p])
                                                 for p in ("bodies", "springs", "actuators")) for r in rows_)


def s9c_weaker(row):
    """The hidden body's weaker residual direction, in multiples of the noise: the second singular value over the
    noise's, as the count records it."""
    return float(row["count"]["singular_over_noise"][1])


def s9c_table(runs, runs_s8):
    """Layout by layout, S8 (no friction) → S9c (0.1/s): what was read, the hidden body's weaker residual direction,
    and the three criteria."""
    base = {(sd, r["layout"]): r for sd, r in s8_rows(runs_s8)}
    read = lambda r: (" ".join("✓" if r.get("structure", {}).get(key) else "✗" for key in S8_PARTS.values())
                      if r.get("structure") else "—")
    ratio = lambda r: f"{r['criterion_prediction']:.3f}" if "criterion_prediction" in r else "—"
    share = lambda r, g: f"{100 * r['goals'][g]['share_of_gain']:.1f}%" if "goals" in r else "—"
    lines = [("| Seed · layout | Directions, bodies, springs, actuators read | Weaker residual direction ÷ noise | "
              "(1) ratio | (2) still: share of LQG's gain | (2) hold |"), "|---" * 6 + "|"]
    for sd, r in s8_rows(runs):
        b = base.get((sd, r["layout"]))
        pair = lambda f, b=b, r=r: f"{f(b) if b else '—'} → {f(r)}"
        lines.append(f"| {sd} · {r['layout']} | {pair(read)} | {pair(lambda x: f'{s9c_weaker(x):.2f}')} | "
                     f"{pair(ratio)} | {pair(lambda x: share(x, 'still'))} | {pair(lambda x: share(x, 'hold'))} |")
    return Markdown("\n".join(lines))


S9C_PARTS = (("directions", "dir."), ("bodies", "bodies"), ("actuators", "act."))


def s9c_right(r):
    """A reading from `s9c_reading_check`: one hidden body counted, and its directions, bodies and actuators right."""
    return r["count"] == 1 and all(r[key] for key, _ in S9C_PARTS)


def s9c_reading(res, labels, note=None):
    """The reading check (`experiments/s9c_reading_check.py`, and S8r's `s8r_reading_check.py`): each layout (across)
    read each way (down), one thing changed at a time from the run's reading. Green where the directions, the bodies and the actuators all come out right,
    red naming what does not; grey, the pairing's margin (the true pairing's score over the best other's)."""
    ways = list(res)
    cols = [f"{r['seed']}·{r['layout']}" for r in res[ways[0]]]
    fig, ax = plt.subplots(figsize=(14, 0.62 * len(ways) + 1.4))
    for i, way in enumerate(ways):
        for j, r in enumerate(res[way]):
            ok = s9c_right(r)
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.43), 0.94, 0.86, color=C["in"] if ok else C["out"],
                                       alpha=0.2 if ok else 0.25, lw=0))
            if r["count"] != 1:
                top = f"counts {r['count']}"
            else:
                wrong = [name for key, name in S9C_PARTS if not r[key]]
                top = "right" if ok else ("all three" if len(wrong) == 3 else ", ".join(wrong))
            ax.text(j, i - 0.12, top, ha="center", va="center", fontsize=7.5, color=C["actual"])
            if r.get("margin") is not None:
                ax.text(j, i + 0.2, f"{r['margin']:.2f}", ha="center", va="center", fontsize=7.5, color=C["muted"])
        n_ok = sum(s9c_right(r) for r in res[way])
        ax.text(len(cols) - 0.35, i, f"{n_ok} of {len(cols)}", ha="left", va="center", fontsize=9.5,
                fontweight="bold")
    split = sum(not _with_friction(w) for w in ways)
    if 0 < split < len(ways):
        ax.axhline(split - 0.5, color=C["actual"], lw=0.8)
    ax.set_xlim(-0.55, len(cols) + 0.55)
    ax.set_ylim(len(ways) - 0.5, -0.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ways)))
    ax.set_yticklabels([labels[w] for w in ways])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    key = ("Green: the directions, the bodies and the actuators all read right. Red: what was read wrong (dir. the "
           "directions, act. the actuators). Grey: the pairing's margin,\nthe true pairing's score ÷ the best other's "
           "(below 1 the true one wins; none where no pairing tried is the true one).")
    ax.set_title(key + (" Above the line, S8's world; below, S9c's." if note is None else f" {note}"), fontsize=8.5,
                 loc="left", pad=24, color=C["muted"])
    fig.suptitle("Reading the structure, one thing changed at a time", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def _with_friction(way):
    """Whether a way of the reading check reads S9c's world (with friction)."""
    return not way.startswith("none")


def s9c_signal(res, ways=(("none", "no friction (S8)"), ("friction", "friction (S9c)"),
                           ("stretch_told", "friction, the fit told it"), ("stretch_more", "friction, four times the runs"))):
    """The hidden body's two residual directions over the noise, layout by layout, as the reading check found them
    (the count comes before the directions, so these do not depend on how the directions are read)."""
    lines = ["| Seed · layout | " + " | ".join(name for _, name in ways) + " |", "|---" * (len(ways) + 1) + "|"]
    for j, r0 in enumerate(res[ways[0][0]]):
        cells = [f"{res[w][j]['sv'][0]:.2f} · {res[w][j]['sv'][1]:.2f}" for w, _ in ways]
        lines.append(f"| {r0['seed']} · {r0['layout']} | " + " | ".join(cells) + " |")
    med = [f"{np.median([r['sv'][0] for r in res[w]]):.2f} · {np.median([r['sv'][1] for r in res[w]]):.2f}"
           for w, _ in ways]
    lines.append("| **median** | " + " | ".join(f"**{m}**" for m in med) + " |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S9a

S9A_FITS = {"time_symmetric": "time-symmetric (assumes no friction)", "damped": "damped time-symmetric (one more number)",
            "two_time": "two-time (any linear world of second order)"}
S9A_COLOR = {"time_symmetric": C["out"], "damped": C["near"], "two_time": C["nominal"]}
S9A_FRICTIONS = {"none": "no friction", "0.1": "0.1/s, every body", "0.3": "0.3/s, every body",
                 "per_body": "each body its own, 0–0.2/s"}


def s9a_rows(runs, q, friction):
    return [row for row in rows(runs, q) if row["friction"] == friction]


def s9a_angles(runs):
    """At all twenty runs, each fit's median spring-angle error per layout, under each friction, at each level."""
    qs = row_levels(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(13.5, 4.6), sharey=True, squeeze=False)
    for ax, q in zip(axes[0], qs):
        for y, fr in enumerate(S9A_FRICTIONS):
            last = [row["curve"][-1] for row in s9a_rows(runs, q, fr)]
            for j, f in enumerate(S9A_FITS):
                v = np.array([c[f]["angle_deg"] for c in last])
                yy = y + (j - 1) * 0.26
                ax.scatter(v, np.full(len(v), yy), s=14, color=S9A_COLOR[f], alpha=0.7)
                med = float(np.median(v))
                ax.plot([med] * 2, [yy - 0.11, yy + 0.11], color=S9A_COLOR[f], lw=2.4)
                ax.text(1.01, yy, viz.fmt(med, 2) + "°", transform=ax.get_yaxis_transform(), fontsize=7.5,
                        va="center", color=S9A_COLOR[f])
        ax.set_xscale("log")
        _plain_log(ax)
        ax.set_yticks(range(len(S9A_FRICTIONS)))
        ax.set_yticklabels(list(S9A_FRICTIONS.values()), fontsize=9)
        ax.set_ylim(len(S9A_FRICTIONS) - 0.45, -0.55)
        ax.set_title(f"{level_name(runs, q)} level · q = {q:.0e}", fontsize=10)
        ax.set_xlabel("springs' median angle error at 20 runs (°, log; one dot per layout)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=S9A_COLOR[f]) for f in S9A_FITS]
    fig.legend(handles, list(S9A_FITS.values()), loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("Friction bends the time-symmetric fit; the fits that allow for it do not", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def s9a_curves(runs):
    """Each fit's median spring-angle error over the nine layouts against the runs it reads, under each friction
    (solid: main level; dashed: quietest); a hollow marker where it does not keep exactly the springs in 8 of 9."""
    qs = row_levels(runs)
    fig, axes = plt.subplots(1, len(S9A_FRICTIONS), figsize=(14, 3.9), sharey=True, squeeze=False)
    for ax, (fr, title) in zip(axes[0], S9A_FRICTIONS.items()):
        for q, ls in zip(qs, ("-", "--")):
            sel = s9a_rows(runs, q, fr)
            counts = [c["runs"] for c in sel[0]["curve"]]
            for f in S9A_FITS:
                med = [float(np.median([r["curve"][j][f]["angle_deg"] for r in sel])) for j in range(len(counts))]
                exact = [sum(bool(r["curve"][j][f]["exact"]) for r in sel) for j in range(len(counts))]
                ax.plot(counts, med, ls=ls, color=S9A_COLOR[f], lw=1.5)
                for m, a, e in zip(counts, med, exact):
                    ax.scatter([m], [a], s=22, color=S9A_COLOR[f] if e >= 8 else "none", edgecolor=S9A_COLOR[f],
                               zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log(ax)
        _plain_log(ax, "y")
        ax.set_xticks(counts)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("runs read")
    axes[0, 0].set_ylabel("springs' median angle error (°, log)")
    handles = [plt.Line2D([], [], color=S9A_COLOR[f], lw=1.5) for f in S9A_FITS]
    handles += [plt.Line2D([], [], color=C["actual"], ls="-"), plt.Line2D([], [], color=C["actual"], ls="--"),
                plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=C["actual"])]
    labels = [n.split(" (")[0] for n in S9A_FITS.values()] + ["main level", "quietest", "springs not exact in 8 of 9"]
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8.5, frameon=False)
    fig.suptitle("What each fit needs: runs read against the springs' angle error", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def s9a_table(runs):
    """At twenty runs: per level, friction and fit, the springs read exactly, the median AUROC and angle error, and
    the friction read (median)."""
    lines = [("| Level | Friction | Swing kept over a run | Fit | Springs exactly | AUROC | Angle error (°) | "
              "Friction read (1/s) |"), "|---" * 8 + "|"]
    for q in row_levels(runs):
        for fr, title in S9A_FRICTIONS.items():
            sel = s9a_rows(runs, q, fr)
            last = [r["curve"][-1] for r in sel]
            kept = viz.fmt(float(np.median([r["swing_kept"] for r in sel])), 2)
            truth = float(np.mean([np.mean(r["gammas"]) for r in sel]))
            for f, name in S9A_FITS.items():
                g = ("—" if "gamma" not in last[0][f] else
                     f"{viz.fmt(float(np.median([c[f]['gamma'] for c in last])), 3)} (true {viz.fmt(truth, 3)})")
                lines.append(f"| {level_name(runs, q)} | {title} | {kept} | {name.split(' (')[0]} | "
                             f"{sum(bool(c[f]['exact']) for c in last)} of {len(last)} | "
                             f"{viz.fmt(float(np.median([c[f]['auroc'] for c in last])), 4)} | "
                             f"{viz.fmt(float(np.median([c[f]['angle_deg'] for c in last])), 3)} | {g} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- S9b

S9B_ARMS = {"part1": "Part 1's tank readout (given the sheaf)", "true": "the graph, true axes",
            "crossfit": "the graph, learned (S0's learner)"}
S9B_COLOR = {"part1": C["spring"], "true": C["in"], "crossfit": C["nominal"]}


def s9b_rows(runs, runs_s0, q, friction):
    """S9b's rows at one friction and level; friction 0 is S0's own rows (the undamped baseline)."""
    if friction == 0:
        return rows(runs_s0, q)
    return [row for row in rows(runs, q) if float(row["friction"]) == float(friction)]


def s9b_frictions(runs):
    return [0.0] + sorted({float(row["friction"]) for row in rows(runs)})


def s9b_excess(runs, runs_s0):
    """Each arm's excess over the exact filter of its own world, per layout, at each friction (0: S0) and level."""
    qs, frs = row_levels(runs), s9b_frictions(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(13.5, 1.15 * len(frs) * len(S9B_ARMS) / 2 + 2.2), sharey=True,
                             squeeze=False)
    for ax, q in zip(axes[0], qs):
        for y, g in enumerate(frs):
            sel = s9b_rows(runs, runs_s0, q, g)
            for j, arm in enumerate(S9B_ARMS):
                v = 100 * np.array([s0_value(row, arm) for row in sel])
                yy = y + (j - 1) * 0.26
                ax.scatter(v, np.full(len(v), yy), s=14, color=S9B_COLOR[arm], alpha=0.7)
                med = float(np.median(v))
                ax.plot([med] * 2, [yy - 0.11, yy + 0.11], color=S9B_COLOR[arm], lw=2.4)
                ax.text(1.01, yy, viz.fmt(med, 2) + "%", transform=ax.get_yaxis_transform(), fontsize=7.5,
                        va="center", color=S9B_COLOR[arm])
        ax.set_xscale("log")
        _plain_log(ax)
        x0, x1 = ax.get_xlim()
        if x1 / x0 < 20:                            # less than a decade or so: label the 2s, 3s and 5s too
            ticks = [t * 10.0**e for e in range(-3, 4) for t in (1, 2, 3, 5) if x0 <= t * 10.0**e <= x1]
            ax.set_xticks(ticks)
            ax.set_xticklabels([viz.fmt(t, 2) for t in ticks])
        ax.set_yticks(range(len(frs)))
        ax.set_yticklabels(["no friction (S0)" if g == 0 else f"{g:g}/s, every body" for g in frs], fontsize=9)
        ax.set_ylim(len(frs) - 0.45, -0.55)
        ax.set_title(f"{level_name(runs, q)} level · q = {q:.0e}", fontsize=10)
        ax.set_xlabel("excess over the exact filter of its own world (%, log; one dot per layout)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=S9B_COLOR[a]) for a in S9B_ARMS]
    fig.legend(handles, list(S9B_ARMS.values()), loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("The graph's own prediction in a world with friction", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def s9b_table(runs, runs_s0):
    """Per level and friction (0: S0), medians over the layouts: each arm's excess, learned over true axes, and the
    learned edges' median angle error."""
    lines = [("| Level | Friction | Part 1 (sheaf given) | True axes | Learned | Learned ÷ true | "
              "Learned edges' angle error (°) |"), "|---" * 7 + "|"]
    for q in row_levels(runs):
        for g in s9b_frictions(runs):
            sel = s9b_rows(runs, runs_s0, q, g)
            med = lambda arm, sel=sel: viz.fmt(100 * float(np.median([s0_value(r, arm) for r in sel])), 3) + "%"
            ratio = float(np.median([s0_value(r, "crossfit") / s0_value(r, "true") for r in sel]))
            ang = float(np.median([r["arms"]["crossfit"]["median_angle_deg"] for r in sel]))
            lines.append(f"| {level_name(runs, q)} | {'none (S0)' if g == 0 else f'{g:g}/s'} | {med('part1')} | "
                         f"{med('true')} | {med('crossfit')} | {viz.fmt(ratio, 3)} | {viz.fmt(ang, 3)} |")
    return Markdown("\n".join(lines))


def s9b_starts(runs, runs_s0, start, cfg):
    """Every setting's closed-form start rebuilt (`start`: experiments/s9b_start_check.py's), beside the angles its
    run learned from it: one record per setting, friction 0 from S0's runs."""
    out = []
    for g, src in [(0.0, runs_s0)] + [(f, runs) for f in s9b_frictions(runs)[1:]]:
        for run in src:
            for row in run["metrics"]["rows"]:
                if g and float(row["friction"]) != g:
                    continue
                off, ratio, _ = start(cfg, seed_of(run), row["layout"], float(row["q"]), g)
                out.append({"seed": seed_of(run), "layout": row["layout"], "q": float(row["q"]), "friction": g,
                            "start": np.asarray(off), "learned": np.asarray(row["arms"]["crossfit"]["angle_deg"]),
                            "ratio": np.asarray(ratio), "excess": s0_value(row, "crossfit"),
                            "true": s0_value(row, "true")})
    return out


def _turn(a, b):
    """Degrees between two edge directions, folded as edges are (an edge and its negative are the same)."""
    return np.abs((np.asarray(a) - np.asarray(b) + 90.0) % 180.0 - 90.0)


def s9b_start(starts, runs):
    """Where each edge started and where its 60 Adam steps left it, every spring of every layout, per level, coloured
    by friction. The diagonal is an edge that did not move; the dashed curve, the furthest any edge turned."""
    qs = sorted({s["q"] for s in starts}, reverse=True)
    reach = max(float(_turn(s["learned"], s["start"]).max()) for s in starts)
    col = {0.0: C["muted"], 0.1: C["nominal"], 0.3: C["out"]}
    fig, axes = plt.subplots(1, len(qs), figsize=(13.5, 5.4), sharey=True, squeeze=False)
    lo, hi = 1e-4, 120.0
    for ax, q in zip(axes[0], qs):
        for g in sorted({s["friction"] for s in starts}):
            sel = [s for s in starts if s["q"] == q and s["friction"] == g]
            x = np.concatenate([np.abs(s["start"]) for s in sel])
            y = np.concatenate([np.abs(s["learned"]) for s in sel])
            ax.scatter(np.clip(x, lo, hi), np.clip(y, lo, hi), s=13, color=col.get(g, C["actual"]), alpha=0.75,
                       label="no friction (S0)" if g == 0 else f"{g:g}/s")
        xx = np.geomspace(lo, hi, 400)
        ax.plot(xx, xx, color=C["actual"], lw=0.8, ls="-", alpha=0.5)
        far = xx[xx > reach * 1.02]
        ax.plot(far, far - reach, color=C["actual"], lw=1.0, ls="--", alpha=0.7)
        ax.axvline(reach, color=C["muted"], lw=0.8, ls=":")
        ax.text(reach * 0.88, lo * 1.6, f"{viz.fmt(reach, 2)}°: the furthest any edge turned", rotation=90, fontsize=7.5,
                ha="right", va="bottom", color=C["actual"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo * 0.7, hi * 1.4)
        ax.set_ylim(lo * 0.7, hi * 1.4)
        _plain_log(ax)
        _plain_log(ax, "y")
        ax.set_title(f"{level_name(runs, q)} level · q = {q:.0e}", fontsize=10)
        ax.set_xlabel("the start's angle error (°, log; one dot per spring)")
    axes[0][0].set_ylabel("after 60 Adam steps (°, log)")
    axes[0][0].legend(loc="upper left", fontsize=8.5, frameon=False, title="friction", title_fontsize=8.5)
    fig.suptitle("Where each edge started, and where the learner left it", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def s9b_start_table(starts, runs):
    """Per level and friction, over the layouts: the start's median angle error (median and worst layout), the springs
    that started further off than any edge turned, how clearly the blocks name one direction, and the learned graph's
    excess (median and worst)."""
    reach = max(float(_turn(s["learned"], s["start"]).max()) for s in starts)
    head = (f"| Level | Friction | Start: median angle error (°), median layout · worst | Springs starting more than "
            f"{viz.fmt(reach, 2)}° off (of 8), per layout | Blocks' second ÷ first singular value (median) | "
            "Learned: excess, median · worst |")
    lines = [head, "|---" * 6 + "|"]
    for q in sorted({s["q"] for s in starts}, reverse=True):
        for g in sorted({s["friction"] for s in starts}):
            sel = [s for s in starts if s["q"] == q and s["friction"] == g]
            med = [float(np.median(np.abs(s["start"]))) for s in sel]
            far = sorted(int((np.abs(s["start"]) > reach).sum()) for s in sel)
            ex = [100 * s["excess"] for s in sel]
            lines.append(f"| {level_name(runs, q)} | {'none (S0)' if g == 0 else f'{g:g}/s'} | "
                         f"{viz.fmt(float(np.median(med)), 2)} · {viz.fmt(max(med), 2)} | {', '.join(map(str, far))} | "
                         f"{viz.fmt(float(np.median([np.median(s['ratio']) for s in sel])), 2)} | "
                         f"{viz.fmt(float(np.median(ex)), 3)}% · {viz.fmt(max(ex), 3)}% |")
    return Markdown("\n".join(lines))
