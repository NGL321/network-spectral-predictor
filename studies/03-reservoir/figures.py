"""Figures for the R series (reservoirs as tanks). Notebooks call these; the machinery stays in `nsp`.

Vocabulary as elsewhere: *actual* = the generated world, *nominal* = a model's prediction.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nsp import study, viz

STUDY = Path(__file__).resolve().parent
C = viz.COLORS
DESCRIBE = {
    "world.omega0": "a lone pendulum's frequency (rad/s)", "world.kappa": "spring stiffness ÷ inertia (1/s²)",
    "world.dt": "sampling step (s)", "world.d": "position coordinates per body (2 = spherical: two tilts)",
    "run.seeds": "seeds run (kept low on purpose)", "n": "bodies per layout", "chords": "extra springs across the ring",
    "box": "pivots are drawn in a box of this side (rod lengths)", "min_sep": "closest two pivots may be (rod lengths)",
    "layouts": "random layouts per seed", "amplitude": "tilt scale (rod lengths)",
    "noise": "sense noise on the tilts, fraction of the swing", "q": "rate jolts per step, (rod lengths/s)²: the main level",
    "q_levels": "rate-jolt levels compared", "tank": "kind of tank", "traces": "decays per tank, at 1, 2, 4, … ticks",
    "burn": "steps discarded while the tanks fill", "steps": "steps per run", "train_runs": "training runs per layout",
    "test_runs": "test runs per layout", "dense_radii": "dense reservoir's spectral radii (best one kept per layout)",
    "curve": "training steps for the learning curves",
    "mixed_fast": "mixed tanks: decays kept (ticks)", "mixed_ring_timescales": "mixed tanks: ringing modes' decay times (ticks)",
    "mixed_offset_periods": "mixed tank, off the band: ringing periods (ticks)",
    "mixed_aligned_periods": "mixed tank, near the pendulum's period: ringing periods (ticks)",
    "half_octave_traces": "denser tank: decays at 1, 1.4, 2, 2.8, … ticks",
    "ring_decay": "ringing modes added to R1's tank: their decay time (ticks)",
    "ring_scales": "ringing periods: the training data's band times this (band, 2× and ½×)",
    "horizons": "steps ahead predicted (20 steps = 1 s)", "reaches": "powers of the lens the readout may use (hops)",
    "lens_scale": "the lens is divided by this, the same in every layout (conditioning only)",
    "val_runs": "training runs held out to stop the trained networks early", "reach": "hops through the lens the readouts see",
    "linear_box": "linear world: pivot box (rod lengths)", "linear_min_sep": "linear world: closest two pivots",
    "linear_amplitude": "linear world: tilt scale", "linear_q": "linear world: rate jolts per step",
    "swing_box": "large swings: pivot box (rod lengths)", "swing_min_sep": "large swings: closest two pivots",
    "swing_amplitudes": "large swings: tilt scales (rod lengths)", "substeps": "RATTLE substeps per sample",
    "random_units": "fixed random hinges", "hidden_units": "trained network's hidden units",
    "leaky_slope": "leaky ReLU's slope below zero", "epochs": "most passes over the training rows",
    "batch": "rows per gradient step", "patience": "epochs without improvement before stopping",
    "learning_rate": "Adam's step size",
}
S = study.Study(STUDY, {"r1": "r1_tanks", "r1w": "r1w_waves", "r2": "r2_horizons", "n1": "n1_relu"}, DESCRIBE)
cfg, ensure_results, ledger = S.cfg, S.ensure_results, S.ledger
log, spread, say = study.log, study.spread, study.say

NAMES = {"exact": "oracle: exact Kalman filter", "kalman": "steady-state Kalman from zero (as registered)",
         "shared1": "tanks, shared readout (1 hop)", "shared2": "tanks, shared readout (2 hops)",
         "local": "tanks, per-body readout (neighbours)", "all": "tanks, per-body readout (all tanks)",
         "dense": "dense reservoir, same size", "physics": "physics-shaped, 3 numbers"}
CURVE_LABEL = {"physics": "physics-shaped", "shared1": "tanks, shared readout", "local": "tanks, per-body (neighbours)",
               "all": "tanks, per-body (all tanks)", "dense": "dense reservoir"}
COL = {"exact": C["actual"], "kalman": C["spring"], "shared1": C["nominal"], "shared2": C["test"], "local": C["train"],
       "all": C["near"], "dense": C["out"], "physics": C["muted"]}
LEVEL = {0: "few jolts", 1: "main", 2: "many jolts"}


def setup():
    viz.style()
    plt.rcParams["figure.dpi"] = 100


def per_layout(runs, fn):
    """Values from every layout of every seed."""
    return np.array([fn(row) for r in runs for row in r["metrics"]["per_layout"]])


def exp_cfg(runs) -> dict:
    exp = runs[0]["dir"].parent.name
    return runs[0]["meta"]["config"][exp]


def main_q(runs) -> str:
    """The main rate-jolt level, as the key the metrics use."""
    return str(exp_cfg(runs)["q"])


# --------------------------------------------------------------------------------------------------- R1

def tank_kernels(run, dt):
    """What each trace remembers: its weight on the reading j steps ago."""
    K = run["arrays"]["kernels"]
    lags = np.arange(K.shape[1])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for k in range(1, K.shape[0]):
        w = K[k].copy()
        w[0] = np.nan
        ax.plot(lags[1:], w[1:], color=plt.cm.viridis(k / K.shape[0]), lw=1.8, label=f"trace {k}")
    ax.set_xscale("log")
    ax.set_xlabel("steps ago (log scale)")
    ax.set_ylabel("weight on that reading")
    ax.set_title("A diffusive tank: seven fading traces, each remembering about twice as far back as the last")
    ax.legend(ncol=4, fontsize=9)
    top = ax.secondary_xaxis("top", functions=(lambda j: j * dt, lambda s: s / dt))
    top.set_xlabel("seconds ago")
    return fig


def r1_oracle(runs):
    """Both Kalman filters step by step against the clean next tilt (mean over layouts), and where scoring starts."""
    steps = np.concatenate([r["arrays"]["oracle_steps"] for r in runs])        # (layouts, levels, 3, T - 1)
    qs = list(runs[0]["metrics"]["summary"]["clean"])
    burn = exp_cfg(runs)["burn"]
    t = np.arange(steps.shape[-1])
    smooth = lambda v, k=9: np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    fig, axes = plt.subplots(1, len(qs), figsize=(12, 3.7))
    for i, (ax, q) in enumerate(zip(axes, qs)):
        m = steps[:, i].mean(0)
        ax.axvspan(burn, t[-1], color=C["off"], alpha=0.35, lw=0)
        ax.plot(t, smooth(m[0]), color=COL["kalman"], lw=1.6, label="steady-state filter, from zero")
        ax.plot(t, smooth(m[1]), color=COL["exact"], lw=1.6, label="exact filter, true prior")
        ax.plot(t, m[2], color=C["near"], lw=1.2, ls="--", label="exact filter, expected")
        ax.set_yscale("log")
        ax.set_ylim(0.7 * m[2][burn:].min(), 40 * m[2][-1])
        ax.set_title(f"q = {float(q):.0e} ({LEVEL.get(i, '')})")
        ax.set_xlabel("step (scored in the shaded part)")
    axes[0].set_ylabel("error variance, clean next tilt ÷ σ²")
    axes[0].legend(fontsize=8, loc="upper right")
    return fig


def r1_errors(runs, models=("kalman", "shared1", "shared2", "local", "all", "dense", "physics")):
    """Error variance on the clean next tilt over the exact oracle's, every layout of every seed, at each level."""
    qs = list(runs[0]["metrics"]["summary"]["clean"])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    marks = ["o", "s", "^"]
    for j, q in enumerate(qs):
        for i, m in enumerate(models):
            v = per_layout(runs, lambda row: row["clean"][q][m] / row["clean"][q]["exact"])
            ax.scatter(v, np.full(len(v), i + (j - 1) * 0.22), s=22, color=COL[m], marker=marks[j], alpha=0.75,
                       label=f"q = {float(q):.0e} ({LEVEL.get(j, '')})" if i == 0 else None)
    ax.axvline(1.0, color=C["actual"], lw=1.2, ls="--")
    ax.text(1.0, len(models) - 0.45, "  exact oracle", color=C["actual"], fontsize=9, va="bottom")
    ax.set_xscale("log")
    ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("error variance on the clean next tilt ÷ the exact oracle's (log scale; 1 = the best possible)")
    ax.set_title("Prediction one step ahead, scored on the part a predictor controls")
    leg = ax.legend(loc="upper right", fontsize=9)
    for h in leg.legend_handles:
        h.set_color(C["muted"])
    return fig


def r1_curves(runs):
    """Error variance on the clean next tilt against training data, over the oracle's; median over layouts."""
    m0 = runs[0]["metrics"]
    sizes = np.array(m0["curve_sizes"])
    q = main_q(runs)
    rel = (np.concatenate([r["arrays"]["curves_clean"] for r in runs])
           / per_layout(runs, lambda row: row["clean"][q]["exact"])[:, None, None])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, m in enumerate(m0["curve_models"]):
        ax.plot(sizes, np.clip(np.median(rel[:, i], 0), None, 1e3), "o-", color=COL[m],
                label=f"{CURVE_LABEL[m]} · {m0['learned_numbers_layout0'][m]:,} numbers learned")
    ax.axhline(1.0, color=C["actual"], ls="--", lw=1.2, label="exact oracle (nothing learned)")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_ylim(0.9, 1e3)
    ax.set_xlabel("training data (steps; 20 steps = 1 s)")
    ax.set_ylabel("error variance ÷ the oracle's")
    ax.set_title("How much data each readout needs (main level; capped at 1000×)")
    ax.legend(fontsize=9, loc="upper right")
    return fig


def r1_state(runs):
    """How well the hidden state comes back, against the exact oracle's estimate."""
    names = (("tanks_own", "each body's\nown tank"), ("tanks_shared", "all tanks,\nshared weights"),
             ("tanks_all", "all tanks,\nfull weights"), ("dense", "dense\nreservoir"))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(names))
    for j, (part, col) in enumerate((("positions", C["nominal"]), ("rates", C["near"]))):
        vals = [per_layout(runs, lambda row: row["state_vs_oracle"][k][part]) for k, _ in names]
        ax.bar(x + (j - 0.5) * 0.36, [v.mean() for v in vals], width=0.34, color=col, label=part)
        for i, v in enumerate(vals):
            ax.scatter(np.full(len(v), x[i] + (j - 0.5) * 0.36), v, s=10, color=C["actual"], zorder=3)
    ax.axhline(1.0, color=C["actual"], ls="--", lw=1.2)
    ax.set_yscale("log")
    ax.set_xticks(x, [n for _, n in names])
    ax.set_ylabel("error variance ÷ oracle's (log)")
    ax.set_title("Recovering the hidden state (bars: mean; dots: layouts)")
    ax.legend()
    return fig


def r1_te(runs, layout=0):
    """Transfer entropy between tanks: one layout drawn, then every pair of every layout, pairwise and conditional."""
    a = runs[0]["arrays"]
    P, edges = a["P"][layout], a["edges"][layout]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
    ax = axes[0]
    for u, v in edges:
        ax.plot(*np.array([P[u], P[v]]).T, color=C["spring"], lw=1.6)
    ax.scatter(*P.T, s=40, facecolor="white", edgecolor=C["actual"], zorder=3)
    for i, p in enumerate(P):
        ax.annotate(str(i), p, textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    ax.set_title("A layout (springs)")
    for ax, key, title in ((axes[1], "te_pair", "pairwise (own tank only)"),
                           (axes[2], "te_cond", "conditioned on every other tank")):
        spring, other = [], []
        for r in runs:
            T, A = r["arrays"][key], r["arrays"]["adjacency"]
            off = ~np.eye(T.shape[1], dtype=bool)
            for Tk, Ak in zip(T, A):
                spring += list(Tk[off][Ak[off] == 1])
                other += list(Tk[off][Ak[off] == 0])
        rng = np.random.default_rng(0)
        for i, (vals, col, name) in enumerate(((other, C["muted"], "no spring"), (spring, C["nominal"], "spring"))):
            ax.scatter(np.array(vals) * 1e3, i + rng.uniform(-0.18, 0.18, len(vals)), s=10, color=col, alpha=0.7)
        ax.set_yticks([0, 1], ["no spring", "spring"])
        ax.axvline(0, color=C["actual"], lw=0.8)
        ax.set_xlabel("transfer entropy (millinats)")
        ax.set_title(title)
    return fig


def r1_example(run, dt):
    """One body for 10 s: its reading, and each model's one-step error."""
    a = run["arrays"]
    y, true = a["example_y"][:, 0], a["example_true"][:, 0]
    t = np.arange(len(y)) * dt
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    axes[0].plot(t, true, color=C["actual"], lw=1.6, label="actual tilt (x)")
    axes[0].plot(t, y, ".", color=C["muted"], ms=3, label="measured")
    axes[0].set_ylabel("tilt (rod lengths)")
    axes[0].legend(ncol=2, fontsize=9)
    axes[0].set_title("Body 0 of one layout, one test run")
    for m in ("physics", "dense", "shared1", "exact"):
        axes[1].plot(t, (a[f"example_{m}"][:, 0] - y) * 1e3, color=COL[m], lw=1.2 if m != "exact" else 1.6,
                     label=NAMES[m], alpha=0.9)
    axes[1].set_ylabel("one-step error (×10⁻³)")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(ncol=2, fontsize=9)
    return fig


# --------------------------------------------------------------------------------------------------- R1w

VNAMES = {"diffusive": "R1's octave decays (8)", "mixed_offset": "fast decays + ringing off the band (8)",
          "mixed_aligned": "fast decays + ringing near the pendulum (8)", "half_octave": "half-octave decays (14)",
          "ring_band": "R1's + 3 ringing in the data's band (14)", "ring_slow": "R1's + 3 ringing at 2× the band (14)",
          "ring_fast": "R1's + 3 ringing at ½× the band (14)"}
VCOL = {"diffusive": C["nominal"], "mixed_offset": C["test"], "mixed_aligned": C["train"], "half_octave": C["muted"],
        "ring_band": C["band"], "ring_slow": C["near"], "ring_fast": C["out"]}


def variants(runs):
    return list(runs[0]["metrics"]["variants"])


def per_variant_layout(runs, variant, fn):
    """Values from every layout of every seed, for one tank: fn(errors, clean, state) per layout."""
    m = [r["metrics"]["variants"][variant] for r in runs]
    return np.array([fn(e, c, s) for x in m for e, c, s in zip(x["errors"], x["clean"], x["state_vs_oracle"])])


def gap(runs, variant, q, model="shared2"):
    """Extra error variance on the clean next tilt over the exact oracle (fraction), per layout."""
    return per_variant_layout(runs, variant, lambda e, c, s: c[q][model] / c[q]["exact"] - 1)


def r1w_kernels(run):
    """Each tank's memory: every feature's weight on the reading j steps ago (linear lag axis, so ringing shows)."""
    names = list(run["metrics"]["variants"])
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 1.25 * len(names) + 0.7), sharex=True)
    for ax, v in zip(axes, names):
        K = run["arrays"][f"kernels_{v}"]
        lags = np.arange(K.shape[1])
        for k in range(1, K.shape[0]):
            ax.plot(lags[1:], K[k, 1:] / np.abs(K[k, 1:]).max(), lw=1.3, color=plt.cm.viridis(k / K.shape[0]))
        ax.axhline(0, color=C["muted"], lw=0.6)
        ax.set_title(VNAMES[v], fontsize=10, loc="left")
        ax.set_yticks([])
    axes[-1].set_xlabel("steps ago (20 steps = 1 s)")
    fig.suptitle("What each tank remembers: every feature, scaled to its own peak (numbers per direction in brackets)",
                 x=0.01, ha="left", fontweight="bold")
    return fig


def r1w_gap(runs):
    """The shared readout's gap to the exact oracle at each rate-jolt level: one hop and two."""
    names = variants(runs)
    qs = list(runs[0]["metrics"]["variants"][names[0]]["summary"]["clean"])
    x = np.arange(len(qs))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, model, title in ((axes[0], "shared1", "one hop"), (axes[1], "shared2", "two hops")):
        for k, v in enumerate(names):
            vals = np.array([gap(runs, v, q, model) for q in qs]) * 100            # (levels, layouts)
            off = (k - (len(names) - 1) / 2) * 0.045
            small = runs[0]["metrics"]["variants"][v]["features"] <= 8
            ax.plot(x + off, np.clip(np.median(vals, 1), 0.03, None), "--" if small else "-", marker="o", ms=4.5,
                    color=VCOL[v], lw=2.6 if v == "ring_band" else 1.4, label=VNAMES[v])
            ax.vlines(x + off, np.clip(vals.min(1), 0.03, None), np.clip(vals.max(1), 0.03, None), color=VCOL[v],
                      lw=1.0, alpha=0.7)
        ax.set_yscale("log")
        ax.set_xticks(x, [f"q = {float(q):.0e}\n{LEVEL.get(i, '')}" for i, q in enumerate(qs)])
        ax.set_title(f"Shared readout, {title}")
    axes[0].set_ylabel("extra error variance over the exact oracle\n(clean next tilt; %, log; median and range)")
    axes[1].legend(fontsize=8, loc="upper right")
    return fig


def r1w_state(runs):
    """Hidden state from all tanks read with shared weights (two hops), over the exact oracle's error variance."""
    names = variants(runs)
    fig, ax = plt.subplots(figsize=(10, 3.9))
    y = np.arange(len(names))
    for j, (part, col) in enumerate((("positions", C["nominal"]), ("rates", C["near"]))):
        vals = [per_variant_layout(runs, v, lambda e, c, s: s["tanks_shared"][part]) for v in names]
        ax.barh(y + (j - 0.5) * 0.36, [v.mean() - 1 for v in vals], left=1.0, height=0.34, color=col, label=part)
        for i, v in enumerate(vals):
            ax.scatter(v, np.full(len(v), y[i] + (j - 0.5) * 0.36), s=8, color=C["actual"], zorder=3)
    ax.axvline(1.0, color=C["actual"], ls="--", lw=1.2)
    ax.set_yticks(y, [VNAMES[v] for v in names])
    ax.invert_yaxis()
    ax.set_xlabel("state error variance ÷ the exact oracle's (all tanks, shared weights, two hops)")
    ax.set_title("Recovering the hidden state")
    ax.legend(loc="lower right")
    return fig


# --------------------------------------------------------------------------------------------------- R2

TCOL = {"octave": C["nominal"], "ringing": C["band"]}
TNAME = {"octave": "R1's octave tank (8)", "ringing": "octave + 3 ringing in the band (14)"}


def r2_rows(runs):
    return [row for r in runs for row in r["metrics"]["rows"]]


def r2_gap(row, mode, h, r):
    """Extra error variance on the clean tilts h steps ahead over the exact Kalman filter's (fraction)."""
    return row[mode][f"{h}/{r}"] / row["oracle"][str(h)] - 1


def r2_best(row, mode, h, reaches):
    return min(r2_gap(row, mode, h, r) for r in reaches)


def r2_horizon(runs):
    """How predictable the world is h steps ahead (the oracle), and the tanks' gap at their best reach."""
    m0, rows = runs[0]["metrics"], r2_rows(runs)
    H, reaches, levels = m0["horizons"], m0["reaches"], m0["q_levels"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    marks = {levels[0]: "o", levels[-1]: "s"}
    for q in levels:
        sel = [r for r in rows if r["q"] == q and r["tank"] == "octave"]
        axes[0].plot(H, [np.mean([r["oracle"][str(h)] for r in sel]) for h in H], marker=marks[q], color=C["actual"],
                     ls="-" if q == levels[-1] else "--", label=f"q = {float(q):.0e} ({'main' if q == levels[-1] else 'few jolts'})")
        for tank in m0["tanks"]:
            sel = [r for r in rows if r["q"] == q and r["tank"] == tank]
            v = np.array([[r2_best(r, "home", h, reaches) for h in H] for r in sel]) * 100
            axes[1].plot(H, np.median(v, 0), marker=marks[q], color=TCOL[tank], ls="-" if q == levels[-1] else "--",
                         label=f"{TNAME[tank]}, q = {float(q):.0e}")
            axes[1].fill_between(H, v.min(0), v.max(0), color=TCOL[tank], alpha=0.08, lw=0)
    for ax in axes:
        ax.set_xscale("log", base=2), ax.set_yscale("log")
        ax.set_xticks(H, [str(h) for h in H])
        ax.set_xlabel("steps ahead (20 steps = 1 s)")
    axes[0].set_ylabel("oracle's error variance ÷ σ²")
    axes[0].set_title("The best possible: the exact Kalman filter")
    axes[1].set_ylabel("extra error variance over the oracle (%)")
    axes[1].set_title("The tanks, at their best reach (median and range)")
    axes[0].legend(fontsize=9)
    axes[1].legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    return fig


def r2_reach(runs):
    """The light cone: the gap against the readout's reach, one line per horizon (home fits, median over layouts)."""
    m0, rows = runs[0]["metrics"], r2_rows(runs)
    H, reaches, levels = m0["horizons"], m0["reaches"], m0["q_levels"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True)
    hcol = {h: plt.cm.viridis(0.85 - 0.8 * i / (len(H) - 1)) for i, h in enumerate(H)}
    for i, tank in enumerate(m0["tanks"]):
        for j, q in enumerate(levels):
            ax = axes[i, j]
            sel = [r for r in rows if r["q"] == q and r["tank"] == tank]
            for h in H:
                v = np.array([[r2_gap(r, "home", h, rr) for rr in reaches] for r in sel]) * 100
                ax.plot(reaches, np.median(v, 0), "o-", color=hcol[h], lw=1.8, label=f"{h} step{'s' if h > 1 else ''} ahead")
            ax.set_yscale("log")
            ax.set_title(f"{TNAME[tank]} · q = {float(q):.0e}", fontsize=10.5, loc="left")
            ax.set_xticks(reaches)
    for ax in axes[-1]:
        ax.set_xlabel("reach: powers of the lens the readout uses (hops through the graph)")
    for ax in axes[:, 0]:
        ax.set_ylabel("extra error variance (%, log)")
    axes[0, 1].legend(fontsize=9)
    fig.suptitle("The light cone: the further ahead, the further through the graph the readout has to look",
                 x=0.01, ha="left", fontweight="bold")
    return fig


def r2_transfer(runs):
    """A readout fitted on other layouts and applied unchanged, over one fitted on the layout itself (reach 5)."""
    m0, rows = runs[0]["metrics"], r2_rows(runs)
    H, levels, rmax = m0["horizons"], m0["q_levels"], max(m0["reaches"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, q in zip(axes, levels):
        for k, tank in enumerate(m0["tanks"]):
            sel = [r for r in rows if r["q"] == q and r["tank"] == tank]
            for mode, filled in (("transfer_equal", True), ("transfer", False)):
                v = np.array([[r[mode][f"{h}/{rmax}"] / r["home"][f"{h}/{rmax}"] for h in H] for r in sel])
                x = np.log2(H) + (k - 0.5) * 0.18 + (0.06 if not filled else -0.06)
                for c in range(len(H)):
                    ax.scatter(np.full(len(v), x[c]) + rng.uniform(-0.02, 0.02, len(v)), v[:, c], s=12,
                               color=TCOL[tank] if filled else "none", edgecolor=TCOL[tank], alpha=0.8, lw=1,
                               label=(f"{TNAME[tank]}: " + ("same data as home" if filled else "3× the data"))
                               if c == 0 else None)
        ax.axhline(1.0, color=C["actual"], lw=1.2, ls="--")
        ax.axhspan(1.0, 1.2, color=C["in"], alpha=0.08, lw=0)
        ax.set_xticks(np.log2(H), [str(h) for h in H])
        ax.set_xlabel("steps ahead")
        ax.set_title(f"q = {float(q):.0e} ({'main' if q == levels[-1] else 'few jolts'})")
    axes[0].set_ylabel("error variance on an unseen layout\n÷ a fit on that layout (reach 5)")
    axes[1].legend(fontsize=8, loc="upper right")
    return fig


# --------------------------------------------------------------------------------------------------- N1

NMOD = {"lin_shared": "linear, shared scalars (42)", "lin_full": "linear, full (170)",
        "relu_fixed": "fixed ReLU hinges (2,218)", "leaky_fixed": "fixed leaky hinges (2,218)",
        "relu_trained": "trained ReLU network (11k)", "leaky_trained": "trained leaky network (11k)"}
NCOL = {"lin_shared": C["muted"], "lin_full": C["actual"], "relu_fixed": C["test"], "leaky_fixed": C["train"],
        "relu_trained": C["out"], "leaky_trained": C["near"]}
WNAME = {"linear": "linear world\n(R1's)", "swing_0.1": "swing 0.1\n(≈6°)", "swing_0.3": "swing 0.3\n(≈17°)",
         "swing_0.5": "swing 0.5\n(≈30°)"}


def n1_rows(runs):
    return [row for r in runs for row in r["metrics"]["rows"]]


def n1_ratio(rows, world, h, model):
    """Error variance on the clean tilts h steps ahead, over the full linear readout's, per layout."""
    return np.array([r["clean"][model] / r["clean"]["lin_full"] for r in rows if r["world"] == world and r["h"] == h])


def n1_gain(runs, top=3.0, bottom=0.4):
    """Each readout's error variance over the full linear readout's, by world, one and sixteen steps ahead.
    Ranges beyond the axis are clipped and marked with a triangle at its edge."""
    m0, rows = runs[0]["metrics"], n1_rows(runs)
    worlds, H = m0["worlds"], m0["horizons"]
    models = ("lin_shared", "relu_fixed", "leaky_fixed", "relu_trained", "leaky_trained")
    fig, axes = plt.subplots(1, len(H), figsize=(12, 5.0), sharey=True, layout="none")
    x = np.arange(len(worlds))
    for ax, h in zip(axes, H):
        for k, m in enumerate(models):
            off = (k - (len(models) - 1) / 2) * 0.13
            v = [n1_ratio(rows, wd, h, m) for wd in worlds]
            lo, hi = np.array([a.min() for a in v]), np.array([a.max() for a in v])
            ax.vlines(x + off, np.clip(lo, bottom, top), np.clip(hi, bottom, top), color=NCOL[m], lw=1.2, alpha=0.7)
            over = hi > top
            ax.plot((x + off)[over], np.full(over.sum(), top), "^", color=NCOL[m], ms=6, clip_on=False)
            ax.plot(x + off, [np.median(a) for a in v], "o", color=NCOL[m], ms=6, label=NMOD[m])
        orc = np.median([r["oracle"] / r["clean"]["lin_full"] for r in rows if r["world"] == "linear" and r["h"] == h])
        ax.plot([-0.33, 0.33], [orc] * 2, color=C["actual"], lw=2.2, label="exact Kalman filter (linear world)")
        ax.axhline(1.0, color=C["actual"], lw=1.0, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(bottom, top)
        ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 3], ["0.5", "0.7", "1", "1.5", "2", "3"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xticks(x, [WNAME.get(wd, wd) for wd in worlds])
        ax.set_title(f"{h} step{'s' if h > 1 else ''} ahead")
    axes[0].set_ylabel("error variance ÷ the full linear readout's\n(clean tilts; median and range, log)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, ncol=3, loc="lower center", frameon=False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.22, wspace=0.06)
    return fig


def n1_dead(runs):
    """Hidden units whose input is negative on every test row: dead for ReLU, only leaking for leaky ReLU."""
    m0, rows = runs[0]["metrics"], n1_rows(runs)
    worlds = m0["worlds"]
    models = ("relu_fixed", "leaky_fixed", "relu_trained", "leaky_trained")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(worlds))
    for k, m in enumerate(models):
        v = [np.array([r["never_active"][m] for r in rows if r["world"] == wd]) * 100 for wd in worlds]
        off = (k - 1.5) * 0.19
        ax.bar(x + off, [a.mean() for a in v], width=0.17, color=NCOL[m], label=NMOD[m])
        for i, a in enumerate(v):
            ax.scatter(np.full(len(a), x[i] + off), a, s=9, color=C["actual"], zorder=3)
    ax.set_xticks(x, [WNAME.get(wd, wd) for wd in worlds])
    ax.set_ylabel("units never switched on (%)")
    ax.set_title("Dead hinges (bars: mean over layouts and horizons; dots: each fit)")
    ax.legend(fontsize=8, ncol=2)
    return fig


def n1_example(run, dt, world="swing_0.5"):
    """One body at the largest swing, 16 steps ahead: the clean tilt, and the linear and trained-ReLU predictions."""
    a = run["arrays"]
    true = a[f"example_{world}_true"]
    t = np.arange(len(true)) * dt
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    axes[0].plot(t, true, color=C["actual"], lw=1.8, label="actual tilt, 16 steps later (body 0, along its springs)")
    for m in ("lin_full", "relu_trained"):
        axes[0].plot(t, a[f"example_{world}_{m}"], color=NCOL[m], lw=1.2, ls="--", label=f"{NMOD[m]}: prediction")
        axes[1].plot(t, a[f"example_{world}_{m}"] - true, color=NCOL[m], lw=1.3, label=NMOD[m])
    axes[1].axhline(0, color=C["muted"], lw=0.8)
    axes[0].set_ylabel("tilt (rod lengths)")
    axes[1].set_ylabel("prediction − actual")
    axes[1].set_xlabel("time (s)")
    axes[0].legend(fontsize=8.5, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    fig.suptitle("The largest swing, predicted 16 steps (0.8 s) ahead", x=0.01, ha="left", fontweight="bold")
    return fig
