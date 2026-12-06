"""Figures for the G series (Part 2: the predictive graph). Notebooks call these; the machinery stays in `nsp`.

Vocabulary as elsewhere: *actual* = the generated world, *nominal* = a model's prediction.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from IPython.display import Markdown

from nsp import pgraph as pg
from nsp import reservoir as rs
from nsp import study, viz

STUDY = Path(__file__).resolve().parent
C = viz.COLORS
DESCRIBE = {
    "world.omega0": "a lone pendulum's frequency (rad/s)", "world.kappa": "spring stiffness ÷ inertia (1/s²)",
    "world.dt": "sampling step (s)", "world.d": "position coordinates per body (2 = spherical: two tilts)",
    "run.seeds": "seeds run (kept low on purpose)", "n": "bodies per layout", "chords": "extra springs across the ring",
    "box": "pivots are drawn in a box of this side (rod lengths)", "min_sep": "closest two pivots may be (rod lengths)",
    "layouts": "random layouts per seed (R1's first ones)", "amplitude": "tilt scale (rod lengths)",
    "noise": "sense noise on the tilts, fraction of the swing",
    "r1_levels": "R1's rate-jolt levels: their positions name the random streams",
    "levels": "rate-jolt levels run here: the quietest and the main one", "main_q": "the main rate-jolt level",
    "burn": "steps discarded while the reservoirs fill", "steps": "steps per run", "train_runs": "training runs per layout",
    "val_runs": "training runs held out: the edges learn from the vertices' error on these",
    "test_runs": "test runs per layout",
    "variants": "graphs compared (see the table under *The question*)",
    "reservoir": "every reservoir a copy of R1w's designed tank, unless a variant says otherwise",
    "share": "one readout for all vertices and one for all edges (copies of one column)",
    "leaky_vertex_units": "free_leaky: units per vertex reservoir (plus two input taps)",
    "leaky_edge_units": "free_leaky: units per edge reservoir (plus two input taps)",
    "leak": "free_leaky: each unit keeps 1 − leak of its state per tick",
    "r": "linear channels per edge", "rb": "product channels per bilinear edge",
    "adam_steps": "gradient steps on the edges after their closed-form start", "learning_rate": "Adam's step size",
    "stride": "while training, readouts solved on every n-th row (all rows at the end)",
    "traces": "the tank's decays, at 1, 2, 4, … ticks", "ring_decay": "the tank's ringing modes: decay time (ticks)",
    "ring_scale": "ringing periods: the training data's band times this",
    "g1_variants": "G1's variants, in order (their positions name G1's random streams)",
    "samplers": "G1's models rebuilt and used as samplers", "coverage": "central interval checked for calibration",
    "band": "spectra compared up to this frequency (cycles per tick)", "segment": "Welch segments (ticks)",
    "calibration_scale": "reservoir noise used once to measure its effect, then rescaled",
    "angles": "degrees each edge is turned off its spring's axis (a random direction per edge)",
    "split": "each vertex as two copies of one column, one per tilt direction, one readout for all of them",
    "workers": "settings (layout, level) run at once, sharing the cores",
    "variant": "the graph diagnosed: edges_sent_hops (G3's best)",
    "fine_ridges": "every predictor's ridge is chosen on the held-out runs from these (× the features' mean power)",
    "fixed_ridge": "the ridge G1s's and G3's perfect edges used, kept to reproduce their numbers",
    "references": "perfect edges, form/hops: whole = G1's vertices, split = G1b's, _linear = without ReLU pairs, "
                  "late = the second hop a tick late",
    "readouts": "relu: G3's readout; linear: its linear block alone; default: linear by default (its own ridge on "
                "the rest)",
    "learned": "graphs learned: edges_sent_hops_readout",
    "swing_layouts": "layouts per swing (N1's)", "swing_box": "pivots' box in the swing world (rod lengths)",
    "swing_min_sep": "closest two pivots in the swing world (rod lengths)",
    "swing_amplitudes": "tilt scale of each swing world (rod lengths; 0.5 is about 30°)",
    "swing_world_index": "each swing's place in N1's list of worlds: it names N1's random streams",
    "substeps": "RATTLE substeps per sample in the swing world",
}
S = study.Study(STUDY, {"g1": "g1_memory", "g1s": "g1s_sensitivity", "g1b": "g1b_split", "g3": "g3_closed",
                        "g3s": "g3s_true_axes", "g3d": "g3d_learning", "g4": "g4_readout", "g2": "g2_sampling"},
                DESCRIBE)
cfg, ensure_results, ledger = S.cfg, S.ensure_results, S.ledger
log, spread, say = study.log, study.spread, study.say

NAMES = {"exact": "exact Kalman filter (the yardstick)",
         "tank_shared2": "Part 1: tank, shared readout, 2 hops", "tank_shared1": "Part 1: tank, shared readout, 1 hop",
         "oracle_edges": "perfect edges: the true spring pull",
         "free": "free edges", "pair": "pair edges", "tied": "tied edges (the sheaf)",
         "free_bilinear": "free edges, bilinear", "free_allpairs": "free edges on all pairs",
         "free_leaky": "free edges, leaky random reservoirs", "free_local": "free edges, per-node readouts",
         "vertex": "vertices alone, no edges"}
PART1 = ("tank_shared2", "tank_shared1")
BOUND = ("oracle_edges",)
PART2 = ("free", "pair", "tied", "free_bilinear", "free_allpairs", "free_leaky", "free_local", "vertex")
GROUP_COLOR = {**{m: C["spring"] for m in PART1}, **{m: C["near"] for m in BOUND}, **{m: C["nominal"] for m in PART2}}
EDGE_VARIANTS = ("free", "pair", "tied", "free_bilinear", "free_allpairs", "free_leaky", "free_local")


def setup():
    viz.style()
    plt.rcParams["figure.dpi"] = 100
    warnings.filterwarnings("ignore", message="The figure layout has changed to tight")


def plain_log(ax, axis="x"):
    """A log axis labelled 1, 2, 5, 10, 20, ... in plain numbers, without crowded minor labels."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    a.set_major_locator(LogLocator(base=10, subs=(1.0,) if hi / max(lo, 1e-300) > 300 else (1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def rows(runs, q=None):
    out = [row for r in runs for row in r["metrics"]["rows"]]
    return [row for row in out if q is None or float(row["q"]) == float(q)]


def levels(runs):
    """The noise levels run, the main (louder) one first (summary keys that are not levels, such as G4's swings, are
    skipped)."""
    keys = runs[0]["metrics"]["summary"]
    return sorted((float(q) for q in keys if q.replace(".", "", 1).replace("e-", "", 1).isdigit()), reverse=True)


def level_name(runs, q):
    return "main" if float(q) == float(runs[0]["meta"]["config"][runs[0]["dir"].parent.name]["main_q"]) else "quietest"


def excess(runs, q, m):
    """Extra error variance over the exact filter, per layout (fractions: 0.05 = 5% more)."""
    return np.array([row["over_exact"][m] - 1 for row in rows(runs, q)])


def median_excess(runs, q, m):
    return float(np.median(excess(runs, q, m)))


# --------------------------------------------------------------------------------------------------- G1

def g1_gap(runs):
    """Every method's extra error variance over the exact filter, per layout (dots) and median (bar)."""
    methods = [m for m in PART1 + BOUND + PART2 if m in runs[0]["metrics"]["rows"][0]["over_exact"]]
    qs = levels(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.42 * len(methods) + 1.6), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, m in enumerate(methods):
            v = 100 * np.clip(excess(runs, q, m), 1e-3, None)
            ax.scatter(v, np.full(len(v), y), s=22, color=GROUP_COLOR[m], alpha=0.75, zorder=3)
            med = np.median(v)
            ax.plot([med, med], [y - 0.32, y + 0.32], color=GROUP_COLOR[m], lw=2.6, zorder=4)
            ax.text(med * 1.15, y + 0.33, viz.fmt(med, 2) + "%", fontsize=8.5, color=C["actual"], va="bottom")
        ax.set_xscale("log")
        plain_log(ax, "x")
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
        for edge in (len(PART1) - 0.5, len(PART1) + len(BOUND) - 0.5):
            ax.axhline(edge, color=C["off"], lw=1)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(methods)))
    ax0.set_yticklabels([NAMES[m] for m in methods])
    ax0.invert_yaxis()
    fig.suptitle("One step ahead, on R1's layouts and runs: Part 1's tanks (grey), perfect edges (orange), "
                 "the predictive graph (blue)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g1_learning(runs):
    """What each stage of edge learning gives: the closed-form start, then gradient refinement (per layout)."""
    qs = levels(runs)
    methods = [m for m in EDGE_VARIANTS if m in runs[0]["metrics"]["rows"][0]["variants"]]
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 3.9), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for x, m in enumerate(methods):
            start = np.array([row["variants"][m]["start_over_exact"] - 1 for row in rows(runs, q)])
            end = excess(runs, q, m)
            for s0, e0 in zip(start, end):
                ax.plot([x - 0.15, x + 0.15], [100 * s0, 100 * e0], color=C["muted"], lw=1, zorder=2)
            ax.scatter(np.full(len(start), x - 0.15), 100 * start, s=22, color=C["near"], zorder=3,
                       label="closed-form start" if x == 0 else None)
            ax.scatter(np.full(len(end), x + 0.15), 100 * end, s=22, color=C["nominal"], zorder=3,
                       label="after gradient refinement" if x == 0 else None)
        ax.axhline(100 * median_excess(runs, q, "oracle_edges"), color=C["near"], ls="--", lw=1.2,
                   label="perfect edges (median)")
        ax.axhline(100 * median_excess(runs, q, "tank_shared1"), color=C["spring"], ls=":", lw=1.4,
                   label="Part 1, 1 hop (median)")
        ax.set_yscale("log")
        plain_log(ax, "y")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=9)
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
    np.atleast_1d(axes)[0].set_ylabel("extra error variance (%, log)")
    np.atleast_1d(axes)[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Learning the edges: a closed-form start from the conditional covariance, then the gradient of the "
                 "vertices' error", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g1_axes(runs):
    """How far each learned edge's maps sit from its spring's axis (degrees), at the start and after refinement."""
    qs = levels(runs)
    methods = [m for m in EDGE_VARIANTS if m in runs[0]["metrics"]["rows"][0]["variants"]]
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 3.6), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for x, m in enumerate(methods):
            for key, dx, col, lab in (("start_axis_error_deg", -0.15, C["near"], "start"),
                                      ("axis_error_deg", 0.15, C["nominal"], "refined")):
                v = np.array([row["variants"][m][key]["Pa"]["median"] for row in rows(runs, q)])
                vmax = np.array([row["variants"][m][key]["Pa"]["max"] for row in rows(runs, q)])
                ax.scatter(np.full(len(v), x + dx), v, s=24, color=col, zorder=3,
                           label=f"{lab}: median over edges" if x == 0 else None)
                ax.scatter(np.full(len(vmax), x + dx), vmax, s=24, marker="^", facecolor="none", edgecolor=col,
                           zorder=3, label=f"{lab}: worst edge" if x == 0 else None)
        ax.set_yscale("log")
        plain_log(ax, "y")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([m.replace("_", "\n") for m in methods], fontsize=9)
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
    np.atleast_1d(axes)[0].set_ylabel("source projection off the spring axis (°, log)")
    np.atleast_1d(axes)[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Where the edges point: the projection of each edge's source, against its spring's true axis",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g1_graph(runs):
    """All pairs: each pair's worth (rise in the vertices' held-out error when its edges are cut), springs vs not."""
    qs = levels(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 3.4), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for x, row in enumerate(rows(runs, q)):
            info = row["variants"]["free_allpairs"]
            top = max(info["importance_springs"] + info["importance_others"])
            sp = np.array(info["importance_springs"]) / top
            ot = np.array(info["importance_others"]) / top
            jit = lambda k: x + np.linspace(-0.18, 0.18, k)
            ax.scatter(jit(len(sp)) - 0.05, np.clip(sp, 1e-4, None), s=26, color=C["nominal"],
                       label="springs" if x == 0 else None, zorder=3)
            ax.scatter(jit(len(ot)) + 0.05, np.clip(ot, 1e-4, None), s=26, marker="x", color=C["out"],
                       label="no spring" if x == 0 else None, zorder=3)
            ax.text(x, 1.6, f"AUROC {info['auroc']:.2f}", ha="center", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylim(5e-3, 4)
        ax.set_xticks(range(len(rows(runs, q))))
        ax.set_xticklabels([f"layout {row['layout']}" for row in rows(runs, q)])
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
    np.atleast_1d(axes)[0].set_ylabel("worth of the pair ÷ the largest (log)")
    np.atleast_1d(axes)[0].legend(fontsize=9, loc="lower left")
    fig.suptitle("Wiring every pair: does cutting a spring's edges cost more than cutting a non-spring's?",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g1_curves(runs):
    """The vertices' held-out error while the edges learn (layout 0, both levels), relative to its first value."""
    arr = runs[0]["arrays"]
    qs = levels(runs)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 3.3), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for j, m in enumerate(EDGE_VARIANTS):
            key = f"curve/0/{q}/{m}"
            if key not in arr:
                key = f"curve/0/{q:g}/{m}"
            if key in arr and len(arr[key]):
                c = arr[key]
                ax.plot(c / c[0], color=viz.SERIES[j % len(viz.SERIES)], lw=1.6, label=m)
        ax.set_xlabel("gradient step")
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)}), layout 0")
    np.atleast_1d(axes)[0].set_ylabel("held-out error ÷ its start")
    np.atleast_1d(axes)[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Gradient refinement: the vertices' error on the held-out training runs", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def g1_example(runs, sigma):
    """One test run, one body, one tilt: each predictor's error against the clean next tilt, in units of the noise."""
    arr = runs[0]["arrays"]
    clean = arr["example/clean"]
    t = np.arange(len(clean))
    fig, ax = plt.subplots(figsize=(13, 3.3))
    for m, col in (("vertex", C["out"]), ("free", C["nominal"]), ("tank_shared2", C["spring"]), ("exact", C["actual"])):
        if f"example/{m}" in arr:
            ax.plot(t, (arr[f"example/{m}"] - clean) / sigma, color=col, lw=1.2, label=NAMES[m])
    ax.set_xlabel("step after the burn-in (20 steps = 1 s)")
    ax.set_ylabel("prediction − clean next tilt (÷ σ)")
    ax.legend(fontsize=9, ncol=4)
    ax.set_title("Layout 0, main level, test run 0, body 0, first tilt", loc="left")
    fig.tight_layout()
    return fig


def architecture_counts(runs, m):
    """A G1 graph's numbers, counted from the architecture: learned by gradient, and solved in closed form (readouts).
    Rebuilt here because the run's own counts read a tank's Fourier kernel shape as its size and miscounted its readouts."""
    p = runs[0]["meta"]["config"]["g1"]
    n, springs = p["n"], [tuple(e) for e in rows(runs)[0]["springs"]]
    if m == "vertex":
        spec = None
    else:
        pairs = [(u, v) for u in range(n) for v in range(u + 1, n)] if m == "free_allpairs" else springs
        spec = pg.Spec.build(n, pairs, {"pair": "pair", "tied": "tied"}.get(m, "free"), 2, p["r"],
                             p["rb"] if m == "free_bilinear" else 0)
    mus = rs.Tank.with_ringing(p["traces"], [40.0, 50.0, 60.0], p["ring_decay"]).mus + (0j,)   # sizes only
    g = pg.Graph.make(spec, n, 2, 8, np.random.default_rng(0), "leaky" if m == "free_leaky" else p["reservoir"], mus,
                      p["leaky_vertex_units"], p["leaky_edge_units"], p["leak"], p["share"] and m != "free_local")
    return pg.count_parameters(g)


def g1_table(runs):
    """Medians over layouts, with what each method learns and how long it took."""
    qs = levels(runs)
    methods = [m for m in PART1 + BOUND + PART2 if m in runs[0]["metrics"]["rows"][0]["over_exact"]]
    head = "| Method | " + " | ".join(f"{level_name(runs, q)} (q = {q:.0e})" for q in qs) + \
           " | numbers learned by gradient | readout numbers | seconds |"
    lines = [head, "| --- " * (len(qs) + 4) + "|"]
    for m in methods:
        cells = [viz.fmt(100 * median_excess(runs, q, m), 2) + "%" for q in qs]
        if m in rows(runs)[0]["variants"]:
            par = architecture_counts(runs, m)
            secs = np.median([row["variants"][m]["seconds"] for row in rows(runs)])
            extra = [str(par["gradient"]), str(par["readouts"]), f"{secs:.0f}"]
        elif m in PART1:
            extra = ["—", "28" if m == "tank_shared1" else "42", "—"]
        elif m == "oracle_edges":
            extra = ["—", str(architecture_counts(runs, "free")["readouts"] - 57), "—"]
        else:
            extra = ["—", "closed form" if m != "exact" else "—", "—"]
        lines.append(f"| {NAMES[m]} | " + " | ".join(cells + extra) + " |")
    return Markdown("\n".join(lines))


def g1s_sensitivity(sruns):
    """Edges set along the true axes, then turned: the extra error variance against the angle (per layout)."""
    rr = [row for r in sruns for row in r["metrics"]["rows"]]
    qs = sorted({float(row["q"]) for row in rr}, reverse=True)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 3.5), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        sel = [row for row in rr if float(row["q"]) == q]
        for key, col, lab in (("turn_P", C["nominal"], "projections turned"), ("turn_E", C["near"], "embeddings turned")):
            for j, row in enumerate(sel):
                a = np.array(row["angles"], float)
                ax.plot(a[1:], 100 * np.array(row[key])[1:], "o-", color=col, lw=1.2, ms=4, alpha=0.8,
                        label=lab if j == 0 else None)
            ax.axhline(100 * np.median([row[key][0] for row in sel]), color=C["muted"], ls="--", lw=1,
                       label="true axes (median)" if key == "turn_P" else None)
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log(ax, "x")
        plain_log(ax, "y")
        ax.set_xlabel("angle each edge is turned (°, log)")
        ax.set_title(f"q = {q:.0e} ({'main' if q == max(qs) else 'quietest'})")
    np.atleast_1d(axes)[0].set_ylabel("extra error variance (%, log)")
    np.atleast_1d(axes)[0].legend(fontsize=9)
    fig.suptitle("How precisely the edges must point: free edges along the true axes, then turned",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


REACH = {"whole/1": "1 hop", "whole/2": "2 hops", "whole/2late": "2 hops, the 2nd a tick late", "whole/3": "3 hops",
         "split/1": "1 hop", "split/2": "2 hops", "split_linear/1": "1 hop", "split_linear/2": "2 hops"}
FORMS = {"whole": "G1's readout: each vertex whole, ReLU pairs",
         "split": "split vertices: one column per direction, ReLU pairs (G1b)",
         "whole_linear": "each vertex whole, no ReLU pairs",
         "split_linear": "split, no ReLU pairs: Part 1's form"}


def perfect(sruns, q, key):
    """Perfect edges' extra error variance per layout, from G1s (fractions)."""
    return np.array([row["reach"][key] for r in sruns for row in r["metrics"]["rows"] if float(row["q"]) == float(q)])


def g1_reach(runs, sruns):
    """Reach and readout form: Part 1 through one and two hops of the given sheaf; perfect edges through one to three
    hops, read out three ways; the learned free edges (G1). Per layout (dots) and median (bar)."""
    qs = levels(runs)
    groups = [("Part 1, the sheaf given", C["spring"], [("tank_shared1", "1 hop"), ("tank_shared2", "2 hops")]),
              ("perfect edges, G1's readout", C["near"], [(k, REACH[k]) for k in ("whole/1", "whole/2", "whole/2late",
                                                                               "whole/3")]),
              ("perfect edges, split vertices", C["test"], [(k, REACH[k]) for k in ("split/1", "split/2")]),
              ("perfect edges, Part 1's readout form", C["train"], [(k, REACH[k]) for k in ("split_linear/1",
                                                                                          "split_linear/2")]),
              ("learned free edges (G1)", C["nominal"], [("free", "1 hop")])]
    series = [(key, col, f"{g}: {lab}") for g, col, items in groups for key, lab in items]
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.42 * len(series) + 1.7), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, (key, col, _) in enumerate(series):
            v = perfect(sruns, q, key) if "/" in key else excess(runs, q, key)
            v = 100 * np.clip(v, 1e-3, None)
            ax.scatter(v, np.full(len(v), y), s=22, color=col, alpha=0.75, zorder=3)
            med = np.median(v)
            ax.plot([med, med], [y - 0.32, y + 0.32], color=col, lw=2.6, zorder=4)
            ax.text(med * 1.15, y + 0.33, viz.fmt(med, 2) + "%", fontsize=8.5, color=C["actual"], va="bottom")
        ax.set_xscale("log")
        plain_log(ax, "x")
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
        edge = -0.5
        for _, _, items in groups[:-1]:
            edge += len(items)
            ax.axhline(edge, color=C["off"], lw=1)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(series)))
    ax0.set_yticklabels([label for _, _, label in series], fontsize=9)
    ax0.invert_yaxis()
    fig.suptitle("How far a vertex hears, and how big its readout is: Part 1, perfect edges three ways, and G1's "
                 "learned edges", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g1_forms_table(runs, sruns):
    """Perfect edges, by readout form and reach: medians over layouts, with each readout's size."""
    qs = levels(runs)
    rows0 = sruns[0]["metrics"]["rows"][0]
    head = "| Readout | numbers (1 hop · 2 hops) | " + " | ".join(
        f"{level_name(runs, q)}: 1 hop · 2 hops" for q in qs) + " |"
    lines = [head, "| --- " * (2 + len(qs)) + "|"]
    for form, label in FORMS.items():
        size = f"{rows0['readout_numbers'][form + '/1']} · {rows0['readout_numbers'][form + '/2']}"
        cells = [" · ".join(viz.fmt(100 * np.median(perfect(sruns, q, f"{form}/{h}")), 2) + "%" for h in (1, 2))
                 for q in qs]
        lines.append(f"| {label} | {size} | " + " | ".join(cells) + " |")
    cells = [" · ".join(viz.fmt(100 * median_excess(runs, q, m), 2) + "%" for m in ("tank_shared1", "tank_shared2"))
             for q in qs]
    lines.append("| Part 1 itself: its tank, the given sheaf in each body's frame | 28 · 42 | " + " | ".join(cells) + " |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- G1b

G1B_PAIRS = (("oracle_edges", "oracle_split", "perfect edges"), ("free", "free_split", "free"),
             ("tied", "tied_split", "tied"), ("pair", "pair_split", "pair"), ("vertex", "vertex_split", "vertices alone"))


def paired(runs, bruns, q, whole, split):
    """G1's and G1b's extra error variance for one graph, matched by layout (fractions)."""
    a = {row["layout"]: row["over_exact"][whole] - 1 for row in rows(runs, q)}
    b = {row["layout"]: row["over_exact"][split] - 1 for row in rows(bruns, q)}
    keys = sorted(set(a) & set(b))
    return np.array([a[k] for k in keys]), np.array([b[k] for k in keys])


def g1b_pairs(runs, bruns):
    """Each graph with whole vertices (G1) and split ones (G1b), layout by layout, against Part 1."""
    qs = levels(bruns)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 4.0), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for x, (whole, split, label) in enumerate(G1B_PAIRS):
            a, b = paired(runs, bruns, q, whole, split)
            for a0, b0 in zip(a, b):
                ax.plot([x - 0.15, x + 0.15], [100 * a0, 100 * b0], color=C["muted"], lw=1, zorder=2)
            ax.scatter(np.full(len(a), x - 0.15), 100 * a, s=24, color=C["near"], zorder=3,
                       label="whole vertices (G1)" if x == 0 else None)
            ax.scatter(np.full(len(b), x + 0.15), 100 * b, s=24, color=C["nominal"], zorder=3,
                       label="split vertices (G1b)" if x == 0 else None)
        for m, ls in (("tank_shared1", ":"), ("tank_shared2", "--")):
            ax.axhline(100 * median_excess(bruns, q, m), color=C["spring"], ls=ls, lw=1.3,
                       label=NAMES[m] + " (median)")
        ax.set_yscale("log")
        plain_log(ax, "y")
        ax.set_xticks(range(len(G1B_PAIRS)))
        ax.set_xticklabels([label for _, _, label in G1B_PAIRS], fontsize=9.5)
        ax.set_title(f"q = {q:.0e} ({level_name(bruns, q)})")
    np.atleast_1d(axes)[0].set_ylabel("extra error variance over the exact filter (%, log)")
    np.atleast_1d(axes)[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Split vertices: the same graphs, edges and data, one readout column per direction",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g1b_table(runs, bruns):
    """Medians over layouts: G1 against G1b for each graph, with the readouts' sizes."""
    qs = levels(bruns)
    head = "| Graph | " + " | ".join(f"{level_name(bruns, q)}: G1 → G1b" for q in qs) + " | readout numbers: G1 → G1b |"
    lines = [head, "| --- " * (2 + len(qs)) + "|"]
    for whole, split, label in G1B_PAIRS:
        cells = []
        for q in qs:
            a, b = paired(runs, bruns, q, whole, split)
            cells.append(f"{viz.fmt(100 * np.median(a), 2)}% → {viz.fmt(100 * np.median(b), 2)}%")
        if whole == "oracle_edges":
            size = "450 → 113 (the vertex readout)"
        else:
            g1b = rows(bruns)[0]["variants"][split]["parameters"]["readouts"]
            size = f"{architecture_counts(runs, whole)['readouts']} → {g1b}"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {size} |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- G3

G3_NAMES = {"tank_shared1": "Part 1: the sheaf given, 1 hop", "tank_shared2": "Part 1: the sheaf given, 2 hops",
            "perfect_1": "perfect edges, split vertices, 1 hop",
            "perfect_2late": "perfect edges, split vertices, 2 hops (the 2nd a tick late)",
            "tied_both_2": "tied, state + prediction, 2 hops (G3)", "free_both_2": "free, state + prediction, 2 hops",
            "tied_now_2": "tied, state only, 2 hops", "tied_both_1": "tied, state + prediction, 1 hop"}
G3_GROUPS = (("Part 1", C["spring"], ("tank_shared1", "tank_shared2")),
             ("perfect edges", C["near"], ("perfect_1", "perfect_2late")),
             ("learned", C["nominal"], ("tied_both_2", "free_both_2", "tied_now_2", "tied_both_1")))


def g3_gap(runs):
    """G3's learned graphs against perfect edges in the same design and Part 1, per layout (dots) and median (bar)."""
    qs = levels(runs)
    have = runs[0]["metrics"]["rows"][0]["over_exact"]
    series = [(m, col) for _, col, ms in G3_GROUPS for m in ms if m in have]
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.42 * len(series) + 1.7), sharey=True)
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, (m, col) in enumerate(series):
            v = 100 * np.clip(excess(runs, q, m), 1e-3, None)
            ax.scatter(v, np.full(len(v), y), s=22, color=col, alpha=0.75, zorder=3)
            med = np.median(v)
            ax.plot([med, med], [y - 0.32, y + 0.32], color=col, lw=2.6, zorder=4)
            ax.text(med * 1.15, y + 0.33, viz.fmt(med, 2) + "%", fontsize=8.5, color=C["actual"], va="bottom")
        mark = 2 * median_excess(runs, q, "tank_shared2") * 100
        ax.axvline(mark, color=C["out"], ls="--", lw=1.1)
        ax.text(mark * 1.04, len(series) - 0.45, "pass mark: twice\nPart 1's two hops", color=C["out"], fontsize=8,
                va="bottom", ha="left")
        ax.set_xscale("log")
        plain_log(ax, "x")
        ax.set_title(f"q = {q:.0e} ({level_name(runs, q)})")
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
        edge = -0.5
        for _, _, ms in G3_GROUPS[:-1]:
            edge += len([m for m in ms if m in have])
            ax.axhline(edge, color=C["off"], lw=1)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(series)))
    ax0.set_yticklabels([G3_NAMES[m] for m, _ in series], fontsize=9.5)
    ax0.invert_yaxis()
    fig.suptitle("The fixes together: split vertices, current states, two hops; against perfect edges and Part 1",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g3_table(runs):
    """Medians over layouts, what each graph learns and how long it took."""
    qs = levels(runs)
    have = runs[0]["metrics"]["rows"][0]["over_exact"]
    head = "| Graph | " + " | ".join(f"{level_name(runs, q)} (q = {q:.0e})" for q in qs) + \
           " | numbers learned by gradient | readout numbers | seconds |"
    lines = [head, "| --- " * (len(qs) + 4) + "|"]
    for _, _, ms in G3_GROUPS:
        for m in ms:
            if m not in have:
                continue
            cells = [viz.fmt(100 * median_excess(runs, q, m), 2) + "%" for q in qs]
            info = rows(runs)[0]["variants"].get(m)
            if info:
                secs = np.median([row["variants"][m]["seconds"] for row in rows(runs)])
                extra = [str(info["parameters"]["gradient"]), str(info["parameters"]["readouts"]), f"{secs:.0f}"]
            elif m in PART1:
                extra = ["—", "28" if m == "tank_shared1" else "42", "—"]
            else:
                extra = ["—", "113" if m == "perfect_1" else "169", "—"]
            lines.append(f"| {G3_NAMES[m]} | " + " | ".join(cells + extra) + " |")
    return Markdown("\n".join(lines))


def g3_true_table(runs, sruns):
    """Learned edges (G3) against the same graphs with their edges along the true axes (G3s), and perfect edges."""
    qs = levels(runs)
    srows = [row for r in sruns for row in r["metrics"]["rows"]]
    true = lambda q, m: 100 * float(np.median([row["true_axes"][m] for row in srows if float(row["q"]) == float(q)]))
    head = "| Graph | " + " | ".join(f"{level_name(runs, q)}: learned · true axes" for q in qs) + " |"
    lines = [head, "| --- " * (1 + len(qs)) + "|"]
    for m in G3_GROUPS[-1][2]:
        cells = [f"{viz.fmt(100 * median_excess(runs, q, m), 2)}% · {viz.fmt(true(q, m), 2)}%" for q in qs]
        lines.append(f"| {G3_NAMES[m]} | " + " | ".join(cells) + " |")
    cells = [f"— · {viz.fmt(100 * median_excess(runs, q, 'perfect_2late'), 2)}%" for q in qs]
    lines.append("| perfect edges, split vertices, 2 hops (the true pulls) | " + " | ".join(cells) + " |")
    return Markdown("\n".join(lines))

# --------------------------------------------------------------------------------------------------- G3d

G3D_REFS = {"whole/1": "G1's readout, 1 hop", "whole/2": "G1's readout, 2 hops",
            "split/1": "split vertices, 1 hop", "split/2": "split vertices, 2 hops",
            "split/2late": "split vertices, 2 hops, the 2nd a tick late (G3's design)",
            "split_linear/2": "Part 1's readout form (linear), 2 hops",
            "split_linear/2late": "Part 1's readout form, 2 hops, the 2nd a tick late"}
PUT_BACK = {"learned": "learned (G3's graph)", "learned+common": "common angle put back",
            "learned+relative": "relative angle put back", "learned+ratio": "length ratio put back",
            "learned+common+relative": "both angles put back", "learned+common+ratio": "common angle and ratio put back",
            "learned+relative+ratio": "relative angle and ratio put back",
            "learned+common+relative+ratio": "all put back: the true axes"}


def _room(axes, values):
    """Log x limits that leave space for the labels right of the marks."""
    lo, hi = min(values), max(values)
    for ax in np.atleast_1d(axes):
        ax.set_xlim(lo * 0.6, hi * 3.2)
        plain_log(ax, "x")


def g3d_refs(druns):
    """Every perfect-edge reference with the fixed ridge G1s and G3 used (open) and with its ridge chosen on the
    held-out runs as the graphs' is (filled): medians over layouts, per level, with Part 1 for scale."""
    qs = levels(druns)
    names = list(G3D_REFS)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.5 * len(names) + 1.9), sharey=True)
    seen = []
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, m in enumerate(names):
            fixed = 100 * median_excess(druns, q, f"perfect[{m}]_fixed")
            chosen = 100 * median_excess(druns, q, f"perfect[{m}]")
            seen += [fixed, chosen]
            ax.plot([fixed, chosen], [y, y], color=C["off"], lw=1.5, zorder=2)
            ax.scatter([fixed], [y], s=42, facecolor="white", edgecolor=C["nominal"], lw=1.5, zorder=3)
            ax.scatter([chosen], [y], s=42, color=C["nominal"], zorder=4)
            ax.text(max(fixed, chosen) * 1.15, y, f"{viz.fmt(fixed, 2)}% → {viz.fmt(chosen, 2)}%", fontsize=8.5,
                    va="center", color=C["actual"])
        p1 = 100 * median_excess(druns, q, "part1")
        seen.append(p1)
        ax.axvline(p1, color=C["spring"], ls="--", lw=1.1)
        ax.text(p1 * 0.97, -0.75, "Part 1", color=C["spring"], fontsize=8.5, va="bottom", ha="right")
        ax.set_xscale("log")
        ax.set_title(f"q = {q:.0e} ({level_name(druns, q)})", pad=16)
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
    _room(axes, seen)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(names)))
    ax0.set_yticklabels([G3D_REFS[m] for m in names], fontsize=9.5)
    ax0.set_ylim(len(names) - 0.5, -1.0)
    fig.suptitle("Perfect edges: the fixed ridge (open) and a ridge chosen like the graphs' (filled)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g3d_refs_table(druns):
    """The references' medians with both ridges, and the ridge each chose (median over layouts)."""
    qs = levels(druns)
    lines = ["| Perfect edges | " + " | ".join(f"{level_name(druns, q)}: fixed → chosen" for q in qs) +
             " | ridge chosen (main, quietest) |", "| --- " * (2 + len(qs)) + "|"]
    for m in G3D_REFS:
        cells = [f"{viz.fmt(100 * median_excess(druns, q, f'perfect[{m}]_fixed'), 2)}% → "
                 f"{viz.fmt(100 * median_excess(druns, q, f'perfect[{m}]'), 2)}%" for q in qs]
        lam = [float(np.median([row["ridges"][f"perfect[{m}]"] for row in rows(druns, q)])) for q in qs]
        lines.append(f"| {G3D_REFS[m]} | " + " | ".join(cells) + " | " + ", ".join(f"{v:.0e}" for v in lam) + " |")
    cells = [f"{viz.fmt(100 * median_excess(druns, q, 'part1'), 2)}%" for q in qs]
    lines.append("| Part 1: the sheaf given, 2 hops (least squares, no ridge) | " + " | ".join(cells) + " | — |")
    return Markdown("\n".join(lines))


def g3d_putback(druns):
    """G3's learned graph with the true value of its edges' parts put back, alone and together: per layout (dots) and
    median (bar), against perfect edges in the same design and Part 1."""
    qs = levels(druns)
    names = list(PUT_BACK)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.5 * len(names) + 1.9), sharey=True)
    seen = []
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, m in enumerate(names):
            v = 100 * np.clip(excess(druns, q, m), 1e-3, None)
            seen += list(v)
            ax.scatter(v, np.full(len(v), y), s=22, color=C["nominal"], alpha=0.75, zorder=3)
            med = np.median(v)
            ax.plot([med, med], [y - 0.32, y + 0.32], color=C["nominal"], lw=2.6, zorder=4)
            ax.text(max(v) * 1.12, y, viz.fmt(med, 2) + "%", fontsize=8.5, color=C["actual"], va="center")
        for m, col, label, side in (("perfect[split/2late]", C["near"], "perfect edges", "left"),
                                    ("part1", C["spring"], "Part 1", "right")):
            v = 100 * median_excess(druns, q, m)
            seen.append(v)
            ax.axvline(v, color=col, ls="--", lw=1.1)
            ax.text(v * (1.03 if side == "left" else 0.97), -0.75, label, color=col, fontsize=8.5, va="bottom", ha=side)
        ax.set_xscale("log")
        ax.set_title(f"q = {q:.0e} ({level_name(druns, q)})", pad=16)
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
    _room(axes, seen)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(names)))
    ax0.set_yticklabels([PUT_BACK[m] for m in names], fontsize=9.5)
    ax0.set_ylim(len(names) - 0.5, -1.0)
    fig.suptitle("What learning costs: G3's learned edges with their true parts put back", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def g3d_putback_table(druns):
    """Medians over layouts of the put-back graphs, and how far the learned arms sit from the true ones."""
    qs = levels(druns)
    lines = ["| Graph | " + " | ".join(f"{level_name(druns, q)}" for q in qs) + " |", "| --- " * (1 + len(qs)) + "|"]
    for m, label in PUT_BACK.items():
        lines.append(f"| {label} | " + " | ".join(viz.fmt(100 * median_excess(druns, q, m), 2) + "%" for q in qs) + " |")
    arm = lambda q, key: float(np.median([row["arms_learned"][key]["median"] for row in rows(druns, q)]))
    start = lambda q, key: float(np.median([row["arms_start"][key]["median"] for row in rows(druns, q)]))
    lines += ["", "| The learned arms (median over edges, then layouts) | " +
              " | ".join(f"{level_name(druns, q)}: start → learned" for q in qs) + " |", "| --- " * (1 + len(qs)) + "|"]
    for key, label, unit in (("common_deg", "common angle off the axis", "°"),
                             ("relative_deg", "angle between the two arms", "°"),
                             ("ratio_pct", "length mismatch, |a/b − 1|", "%")):
        lines.append(f"| {label} | " + " | ".join(f"{start(q, key):.3f}{unit} → {arm(q, key):.3f}{unit}" for q in qs)
                     + " |")
    return Markdown("\n".join(lines))


# --------------------------------------------------------------------------------------------------- G4

READOUT_NAMES = {"relu": "G3's readout (ReLU pairs)", "linear": "linear", "default": "linear by default"}
READOUT_COLOR = {"relu": C["out"], "linear": C["spring"], "default": C["nominal"]}
G4_EDGES = {"perfect": "perfect edges (G3's design)", "true": "tied edges along the true axes",
            "g3edges": "G3's learned tied edges"}
G4_LEARNED = {"tied_now_2_relu": "tied edges, G3's readout", "tied_now_2_default": "tied edges, linear by default",
              "diff_now_2_relu": "difference edges, G3's readout",
              "diff_now_2_default": "difference edges, linear by default"}


def _dots(ax, y, v, col, label=True):
    v = 100 * np.clip(v, 1e-3, None)
    ax.scatter(v, np.full(len(v), y), s=22, color=col, alpha=0.75, zorder=3)
    med = np.median(v)
    ax.plot([med, med], [y - 0.32, y + 0.32], color=col, lw=2.6, zorder=4)
    if label:
        ax.text(max(v) * 1.12, y, viz.fmt(med, 2) + "%", fontsize=8.5, color=C["actual"], va="center")
    return list(v)


def g4_readouts(gruns):
    """Fixed edges read three ways: per layout (dots) and median (bar), with Part 1 for scale."""
    qs = levels(gruns)
    series = [(f"{e}_{r}", f"{G4_EDGES[e]}: {READOUT_NAMES[r]}", READOUT_COLOR[r]) for e in G4_EDGES
              for r in READOUT_NAMES]
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.42 * len(series) + 1.9), sharey=True)
    seen = []
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, (m, _, col) in enumerate(series):
            seen += _dots(ax, y, excess(gruns, q, m), col)
        p1 = 100 * median_excess(gruns, q, "part1")
        seen.append(p1)
        ax.axvline(p1, color=C["spring"], ls="--", lw=1.1)
        ax.text(p1 * 0.97, -0.75, "Part 1", color=C["spring"], fontsize=8.5, va="bottom", ha="right")
        for edge in (2.5, 5.5):
            ax.axhline(edge, color=C["off"], lw=1)
        ax.set_xscale("log")
        ax.set_title(f"q = {q:.0e} ({level_name(gruns, q)})", pad=16)
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
    _room(axes, seen)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(series)))
    ax0.set_yticklabels([label for _, label, _ in series], fontsize=9.5)
    ax0.set_ylim(len(series) - 0.5, -1.0)
    fig.suptitle("The same edges, read three ways", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g4_learned(gruns):
    """The four learned graphs, with the true-axis graph read linearly by default, perfect edges and Part 1."""
    qs = levels(gruns)
    series = [(m, label, C["nominal"] if m.endswith("default") else C["out"]) for m, label in G4_LEARNED.items()]
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.5 * len(series) + 2.0), sharey=True)
    seen = []
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, (m, _, col) in enumerate(series):
            seen += _dots(ax, y, excess(gruns, q, m), col)
        refs = [("part1", C["spring"], "Part 1"), ("true_default", C["near"], "true axes,\nlinear by default")]
        refs.sort(key=lambda r: median_excess(gruns, q, r[0]))          # the lower one labelled on its left
        for (m, col, label), side in zip(refs, ("right", "left")):
            v = 100 * median_excess(gruns, q, m)
            seen.append(v)
            ax.axvline(v, color=col, ls="--", lw=1.1)
            ax.text(v * (1.03 if side == "left" else 0.97), -0.75, label, color=col, fontsize=8.5, va="bottom", ha=side)
        mark = 2 * median_excess(gruns, q, "part1") * 100
        seen.append(mark)
        ax.axvline(mark, color=C["out"], ls=":", lw=1.1)
        ax.text(mark * 1.03, len(series) - 0.05, "twice Part 1", color=C["out"], fontsize=8.5, va="bottom")
        ax.set_xscale("log")
        ax.set_title(f"q = {q:.0e} ({level_name(gruns, q)})", pad=26)
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
    _room(axes, seen)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(series)))
    ax0.set_yticklabels([label for _, label, _ in series], fontsize=9.5)
    ax0.set_ylim(len(series) + 0.05, -1.0)
    fig.suptitle("Learned graphs: tied or difference edges, G3's readout or one linear by default", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def stays_linear(mu) -> bool:
    """Whether a chosen nonlinear ridge is infinite (stored as inf, 'inf' or 'Infinity')."""
    return mu is not None and (str(mu).lower() in ("inf", "infinity") or (isinstance(mu, float) and np.isinf(mu)))


def g4_table(gruns):
    """Medians over layouts of everything G4 compares, and how often the default readout stayed linear."""
    qs = levels(gruns)
    head = "| Predictor | " + " | ".join(f"{level_name(gruns, q)} (q = {q:.0e})" for q in qs) + \
           " | default readout: settings kept linear |"
    lines = [head, "| --- " * (2 + len(qs)) + "|", "| Part 1: the sheaf given, 2 hops | " +
             " | ".join(viz.fmt(100 * median_excess(gruns, q, "part1"), 2) + "%" for q in qs) + " | — |"]
    every = rows(gruns)
    for edge, label in G4_EDGES.items():
        for r, rname in READOUT_NAMES.items():
            m = f"{edge}_{r}"
            kept = f"{sum(stays_linear(row['ridges'][m][1]) for row in every)} of {len(every)}" if r == "default" else "—"
            lines.append(f"| {label}: {rname} | " +
                         " | ".join(viz.fmt(100 * median_excess(gruns, q, m), 2) + "%" for q in qs) + f" | {kept} |")
    for m, label in G4_LEARNED.items():
        kept = f"{sum(stays_linear(row['ridges'][m][1]) for row in every)} of {len(every)}" if m.endswith("default") else "—"
        lines.append(f"| learned: {label} | " +
                     " | ".join(viz.fmt(100 * median_excess(gruns, q, m), 2) + "%" for q in qs) + f" | {kept} |")
    return Markdown("\n".join(lines))


G4_SEED_SERIES = {"part1": "Part 1: the sheaf given", "perfect_linear": "perfect edges, linear readout",
                  "true_default": "true axes, linear by default", "tied_now_2_relu": "tied edges, G3's readout (G3)",
                  "tied_now_2_default": "tied edges, linear by default",
                  "diff_now_2_relu": "difference edges, G3's readout",
                  "diff_now_2_default": "difference edges, linear by default"}
SEED_MARKERS = ("o", "s", "^", "D", "v")


def seed_of(run) -> int:
    return int(Path(run["dir"]).name.split("-")[1])


def by_seed(runs, seed):
    return [r for r in runs if seed_of(r) == seed]


def g4_seeds(gruns):
    """Each seed's median over its three layouts (markers) and the median over every layout of every seed (bar)."""
    qs = levels(gruns)
    seeds = sorted({seed_of(r) for r in gruns})
    names = list(G4_SEED_SERIES)
    fig, axes = plt.subplots(1, len(qs), figsize=(13, 0.55 * len(names) + 2.2), sharey=True)
    seen = []
    for ax, q in zip(np.atleast_1d(axes), qs):
        for y, m in enumerate(names):
            col = C["spring"] if m == "part1" else (C["out"] if m.endswith("relu") else C["nominal"])
            for i, sd in enumerate(seeds):
                v = 100 * float(np.median(excess(by_seed(gruns, sd), q, m)))
                seen.append(v)
                ax.scatter([v], [y + (i - (len(seeds) - 1) / 2) * 0.2], marker=SEED_MARKERS[i % len(SEED_MARKERS)],
                           s=30, color=col, alpha=0.85, zorder=3, label=f"seed {sd}" if (y == 0 and ax is np.atleast_1d(axes)[0]) else None)
            pooled = 100 * float(np.median(excess(gruns, q, m)))
            ax.plot([pooled, pooled], [y - 0.38, y + 0.38], color=col, lw=2.6, zorder=4)
            ax.text(max(seen[-len(seeds):] + [pooled]) * 1.12, y, viz.fmt(pooled, 2) + "%", fontsize=8.5,
                    color=C["actual"], va="center")
        ax.set_xscale("log")
        ax.set_title(f"q = {q:.0e} ({level_name(gruns, q)})")
        ax.set_xlabel("extra error variance over the exact filter (%, log)")
    _room(axes, seen)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(names)))
    ax0.set_yticklabels([G4_SEED_SERIES[m] for m in names], fontsize=9.5)
    ax0.set_ylim(len(names) - 0.5, -0.6)
    ax0.legend(loc="lower right", fontsize=8.5, frameon=False, title="each seed's median; bar: all layouts",
               title_fontsize=8.5)
    fig.suptitle("Three seeds: each seed's median and the median over every layout", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


def g4_seeds_table(gruns):
    """Each seed's medians and the median over every layout, main and quietest level."""
    qs = levels(gruns)
    seeds = sorted({seed_of(r) for r in gruns})
    cell = lambda runs, m: " · ".join(viz.fmt(100 * float(np.median(excess(runs, q, m))), 2) + "%" for q in qs)
    lines = ["| Predictor (main · quietest) | " + " | ".join(f"seed {sd}" for sd in seeds) + " | every layout |",
             "| --- " * (2 + len(seeds)) + "|"]
    for m, label in G4_SEED_SERIES.items():
        lines.append(f"| {label} | " + " | ".join(cell(by_seed(gruns, sd), m) for sd in seeds) +
                     f" | {cell(gruns, m)} |")
    return Markdown("\n".join(lines))


def swing_rows(gruns, amp=None):
    out = [row for r in gruns for row in r["metrics"]["swings"]]
    return [row for row in out if amp is None or float(row["swing"]) == float(amp)]


def g4_swing(gruns):
    """N1's world of large swings: each readout's clean one-step error over the linear readout's, per layout (dots)
    and median (bar), with the nonlinear ridge the default readout chose."""
    amps = sorted({float(row["swing"]) for row in swing_rows(gruns)})
    series = (("perfect_relu", READOUT_NAMES["relu"], READOUT_COLOR["relu"]),
              ("perfect_default", READOUT_NAMES["default"], READOUT_COLOR["default"]),
              ("part1", "Part 1: the sheaf given, 2 hops", C["spring"]))
    fig, axes = plt.subplots(1, len(amps), figsize=(13, 3.4), sharey=True)
    for ax, amp in zip(np.atleast_1d(axes), amps):
        sel = swing_rows(gruns, amp)
        for y, (m, _, col) in enumerate(series):
            v = np.array([row["over_linear"][m] for row in sel])
            ax.scatter(v, np.full(len(v), y), s=26, color=col, alpha=0.8, zorder=3)
            med = np.median(v)
            ax.plot([med, med], [y - 0.32, y + 0.32], color=col, lw=2.6, zorder=4)
            ax.text(med, y - 0.38, f"{med:.3f}", fontsize=8.5, color=C["actual"], ha="center", va="bottom")
        ax.axvline(1.0, color=C["off"], lw=1.2)
        chosen = [row["ridges"]["perfect_default"][1] for row in sel]
        ax.set_title(f"swing {amp:g} rod lengths\nnonlinear ridge chosen: " + ", ".join("∞" if stays_linear(c) else f"{float(c):g}" for c in chosen),
                     fontsize=10)
        ax.set_xlabel("clean one-step error ÷ the linear readout's")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(series)))
    ax0.set_yticklabels([label for _, label, _ in series], fontsize=9.5)
    ax0.set_ylim(len(series) - 0.5, -0.8)
    fig.suptitle("A world that bends: perfect edges read three ways (below 1: better than linear)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------------------- G2

G2_NAMES = {"exact": "exact Kalman filter", "tank_shared2": "Part 1: tank, 2 hops", "free": "free edges",
            "vertex": "vertices alone", "true_model": "the world's own dynamics (best possible)",
            "free_sense": "free edges, noise at the senses", "free_reservoir": "free edges, noise in the reservoirs",
            "vertex_sense": "vertices alone, noise at the senses", "tank_shared2_sense": "Part 1: tank, 2 hops"}
G2_COLOR = {"true_model": C["actual"], "tank_shared2": C["spring"], "free_sense": C["nominal"],
            "free_reservoir": C["test"], "vertex_sense": C["out"], "exact": C["actual"], "free": C["nominal"],
            "vertex": C["out"]}


def g2_one_step(runs):
    """One step ahead as a distribution: extra negative log-likelihood over the exact filter's, and coverage."""
    qs = levels(runs)
    methods = ["tank_shared2", "free", "vertex"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    for x, q in enumerate(qs):
        rr = rows(runs, q)
        for j, m in enumerate(methods):
            v = [row["one_step"][m]["excess_nll"] for row in rr]
            cov = [row["one_step"][m]["coverage"] for row in rr]
            pos = x * (len(methods) + 1) + j
            axes[0].scatter(np.full(len(v), pos), v, s=26, color=G2_COLOR[m], label=G2_NAMES[m] if x == 0 else None)
            axes[1].scatter(np.full(len(cov), pos), cov, s=26, color=G2_COLOR[m])
        cov = [row["one_step"]["exact"]["coverage"] for row in rr]
        axes[1].scatter(np.full(len(cov), x * (len(methods) + 1) + len(methods) - 0.0 + 0.0), cov, s=26,
                        marker="D", color=C["actual"], label="exact filter" if x == 0 else None)
    ticks = [x * (len(methods) + 1) + (len(methods) - 1) / 2 for x in range(len(qs))]
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"q = {q:.0e} ({level_name(runs, q)})" for q in qs])
    axes[0].axhline(0, color=C["actual"], lw=1)
    axes[0].set_ylabel("extra nats per tilt over the exact filter")
    axes[1].axhline(0.9, color=C["actual"], lw=1, ls="--")
    axes[1].set_ylabel("share of readings inside the 90% interval")
    axes[0].legend(fontsize=9)
    axes[1].legend(fontsize=9)
    fig.suptitle("The next reading as a distribution: how much less likely each model finds it than the best filter, "
                 "and whether its intervals hold 90%", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g2_free_run(runs):
    """Running on their own: how far each sampler's runs sit from the real ones (variance, spectrum, coupling)."""
    qs = levels(runs)
    methods = ["true_model", "tank_shared2", "free_sense", "free_reservoir", "vertex_sense"]
    stats = [("var_ratio", "variance ÷ the real runs'", False), ("spectrum_distance", "spectrum distance (log10, RMS)",
                                                                   True),
             ("coupling_error", "spring ends' correlation: error", True)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (key, label, logy) in zip(axes, stats):
        for x, q in enumerate(qs):
            rr = rows(runs, q)
            for j, m in enumerate(methods):
                v = [row["free_run"][m][key] for row in rr]
                pos = x * (len(methods) + 1) + j
                ax.scatter(np.full(len(v), pos), v, s=24, color=G2_COLOR[m], label=G2_NAMES[m] if x == 0 else None)
        ax.set_xticks([x * (len(methods) + 1) + (len(methods) - 1) / 2 for x in range(len(qs))])
        ax.set_xticklabels([f"{level_name(runs, q)}" for q in qs])
        ax.set_title(label, fontsize=11)
        if logy:
            ax.set_yscale("log")
            plain_log(ax, "y")
        if key == "var_ratio":
            ax.axhline(1, color=C["actual"], lw=1, ls="--")
    axes[0].legend(fontsize=8)
    fig.suptitle("Free running from the end of the burn-in: each sampler's runs against the real test runs",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def g2_example(runs, dt):
    """One generated run per sampler beside the real one (layout 0, main level), and the mean spectra."""
    arr = runs[0]["arrays"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    t = np.arange(len(arr["example/real"])) * dt
    axes[0].plot(t, arr["example/real"], color=C["actual"], lw=2, label="real test run")
    for m in ("true_model", "free_sense", "free_reservoir", "tank_shared2"):
        if f"example/{m}" in arr:
            axes[0].plot(t, arr[f"example/{m}"], color=G2_COLOR[m], lw=1.2, label=G2_NAMES[m])
    axes[0].set_xlabel("seconds after the burn-in")
    axes[0].set_ylabel("tilt (rod lengths)")
    axes[0].legend(fontsize=8, ncol=2)
    f = arr["psd/freqs"]
    axes[1].plot(f, arr["psd/real"], color=C["actual"], lw=2.2, label="real")
    for m in ("true_model", "free_sense", "free_reservoir", "tank_shared2", "vertex_sense"):
        if f"psd/{m}" in arr:
            axes[1].plot(f, arr[f"psd/{m}"], color=G2_COLOR[m], lw=1.2, label=G2_NAMES[m])
    axes[1].set_yscale("log")
    axes[1].set_xlabel("cycles per tick")
    axes[1].set_ylabel("power (mean over tilts)")
    fig.suptitle("Layout 0, main level: generated runs (body 0, first tilt) and spectra", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return fig
