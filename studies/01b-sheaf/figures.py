"""Figures for stage 1.5, part A (spherical pendulums on oriented springs: a sheaf). Notebooks call these; the
machinery stays in `nsp`.

Vocabulary, as in metrology but inverted: *actual* = the generated world, *nominal* = the model's prediction.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from nsp import graphs, sheaf, study, viz

STUDY = Path(__file__).resolve().parent
C = viz.COLORS
DESCRIBE = {
    "world.omega0": "a lone pendulum's frequency (rad/s)", "world.kappa": "spring stiffness ÷ inertia (1/s²)",
    "world.dt": "sampling step (s)", "world.d": "position coordinates per body (2 = spherical: two tilts)",
    "run.seeds": "seeds run (kept low on purpose)", "n": "number of bodies", "test_n": "bodies in each test layout",
    "amplitude": "tilt scale (rod lengths)", "amplitudes": "tilt scales compared (rod lengths)",
    "steps": "steps per rollout", "horizons": "horizons reported (steps; 20 = 1 s)",
    "trajectories": "test trajectories", "test_trajectories": "test trajectories per layout",
    "train_sizes": "body counts the maps are learned on", "train_graphs": "graphs step 1's maps are learned on",
    "planar_graphs": "graphs step 1's planar maps are learned on", "train_chords": "chords added to each training ring",
    "train_layouts": "random training layouts per size", "train_trajectories": "trajectories per training layout",
    "train_steps": "steps per training trajectory", "train_min_sep": "closest two training pivots may be (rod lengths)",
    "data_cost": "(steps, trajectories) of ring-8 data", "noise_levels": "measurement noise, fraction of the swing",
    "noise": "measurement noise, fraction of the swing", "box": "pivots are drawn in a box of this side (rod lengths)",
    "test_chords": "chords in each test layout", "test_layouts": "random test layouts",
    "test_min_sep": "closest two test pivots may be (rod lengths)", "min_sep": "closest two pivots may be (rod lengths)",
    "own_trajectories": "runs on each test layout for the reference fitted on it", "layouts": "random layouts per seed",
    "chords": "chords added to the ring", "windows": "data windows (steps)",
    "floppy_leak": "a floppy start's leak of random motion", "substeps": "RATTLE substeps per sample",
    "precession": "lone-pendulum starts: tilt a, sideways rate b × omega0", "precession_steps": "steps of each precession run",
    "lone_amplitudes": "lone-pendulum swing sizes", "lone_train": "lone runs per lift fit", "lone_test": "lone test runs",
    "example_amplitude": "the swing whose run is kept for the player", "floor_noise": "the chaos floor's start error",
    "radius": "circle radius (rod lengths)", "switch_every": "steps between rewirings",
    "total_steps": "steps per run", "kinds": "how the wiring changes", "trials": "runs per seed and kind",
    "horizon": "how far ahead the nominal world predicts (steps)", "calibration_steps": "calibration run (steps)",
    "runs": "independent runs per data window",
}
S = study.Study(STUDY, {"a1": "a1_isotropic", "a2": "a2_oriented", "a3": "a3_rigidity", "a4": "a4_large_swings",
                        "a5": "a5_capstone", "a6": "a6_learn_axes"}, DESCRIBE)
cfg, ensure_results, ledger = S.cfg, S.ensure_results, S.ledger
log, spread, say = study.log, study.spread, study.say


def setup():
    viz.style()
    plt.rcParams["figure.dpi"] = 100


def gmean(xs):
    xs = np.asarray(xs, float)
    return float(np.exp(np.log(xs).mean()))


def draw_layout(ax, P, edges, gates=None, color=None, lw=1.6, pivots=True):
    """Pivots and springs seen from above."""
    g = np.ones(len(edges)) if gates is None else np.asarray(gates)
    for (u, v), on in zip(edges, g):
        ax.plot(*np.array([P[u], P[v]]).T, color=color or (C["spring"] if on else C["off"]), lw=lw if on else 1.0,
                ls="-" if on else "--", zorder=1)
    if pivots:
        ax.scatter(*P.T, s=36, facecolor="white", edgecolor=C["actual"], lw=1.2, zorder=3)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)


# --------------------------------------------------------------------------------------------------- A1

def a1_curves(runs, dt):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    t = np.arange(len(runs[0]["arrays"]["curve_transfer"])) * dt
    for key, col, ls, label in (("curve_planar", C["muted"], ":", "step 1's maps on planar data"),
                                ("curve_transfer", C["nominal"], "-", "step 1's maps, once per tilt, on 3-D data"),
                                ("curve_scratch", C["out"], "--", "a 3-D model fitted from scratch (4×4 maps)")):
        ax.semilogy(t[1:], np.median([r["arrays"][key] for r in runs], 0)[1:], color=col, ls=ls, label=label)
    ax.set(xlabel="time ahead (s)", ylabel="relative deviation", title="Ring of 8, isotropic springs: 3-D is the plane twice")
    ax.legend(loc="lower right")
    return fig


def a1_data_cost(runs):
    rows = runs[0]["metrics"]["data_cost"]
    labels = [f"{r['steps']} steps × {r['trajectories']}\nnoise {100 * r['noise']:g}%" for r in rows]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(rows))
    for j, (key, col, label) in enumerate((("kronecker", C["nominal"], "Kronecker: K₂ ⊗ I₂, M₂ ⊗ I₂ (8 numbers)"),
                                           ("unconstrained", C["near"], "unconstrained 4×4 K and M (32)"),
                                           ("global", C["out"], "one global linear map (1024)"))):
        v = [gmean([min(r["metrics"]["data_cost"][i][key], 1e3) for r in runs]) for i in range(len(rows))]
        ax.bar(x + (j - 1) * 0.27, v, 0.27, color=col, label=label)
    ax.set_yscale("log")
    ax.axhline(1.0, color=C["muted"], lw=1, ls=":")
    ax.set_xticks(x, labels, fontsize=9)
    ax.set(ylabel="deviation at 10 s (capped at 10³)", title="What the Kronecker constraint buys when data is scarce")
    ax.legend(loc="upper right", fontsize=9)
    return fig


# --------------------------------------------------------------------------------------------------- A2

def restriction_map():
    """One spring seen from above: it feels the relative motion along its axis and nothing across it."""
    fig, ax = plt.subplots(figsize=(10, 3.3))
    pu, pv = np.array([0.0, 0.0]), np.array([2.4, 0.9])
    n = (pv - pu) / np.linalg.norm(pv - pu)
    perp = np.array([-n[1], n[0]])
    ax.plot(*np.array([pu, pv]).T, color=C["spring"], lw=2.2)
    for p, lab in ((pu, "body u"), (pv, "body v")):
        ax.scatter(*p, s=160, color=C["actual"], zorder=3)
        ax.annotate(lab, p, xytext=(0, -20), textcoords="offset points", ha="center", fontsize=10)
    d = 0.9 * n + 0.6 * perp
    for vec, col, lab, off in ((d, C["muted"], "relative displacement $q_v - q_u$", (8, 4)),
                               (np.dot(d, n) * n, C["in"], "along the axis: stretches the spring", (8, -6)),
                               (np.dot(d, perp) * perp, C["out"], "across the axis: not felt (first order)", (-8, 6))):
        ax.add_patch(FancyArrowPatch(pv, pv + vec, arrowstyle="-|>", mutation_scale=14, color=col, lw=2))
        ax.annotate(lab, pv + vec, xytext=off, textcoords="offset points", color=col, fontsize=10, va="center",
                    ha="right" if off[0] < 0 else "left")
    ax.annotate(r"axis $n_e$", pu + 0.45 * (pv - pu), xytext=(-8, 10), textcoords="offset points", color=C["spring"],
                fontsize=10, ha="right")
    ax.text(-0.5, -0.75, r"restriction map: $n_e^{\top}$          spring read: $n_e n_e^{\top}(q_v - q_u)$          "
                         r"edge map: $M \otimes n_e n_e^{\top}$", fontsize=11)
    ax.set_xlim(-0.6, 6.2), ax.set_ylim(-0.95, 1.95)
    ax.set_aspect("equal"), ax.axis("off")
    ax.set_title("A spring at its natural length reads its two bodies through a projector")
    return fig


def a2_curves(runs, dt):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    t = np.arange(runs[0]["arrays"]["curve_own"].shape[1]) * dt
    for key, col, ls, label in (("graph", C["out"], "-", "graph model: one 4×4 spring map for every axis"),
                                ("sheaf", C["nominal"], "-", "sheaf model: one 2×2 map placed along each axis"),
                                ("planar", C["in"], "--", "step 1's planar maps through the axes (no 3-D fit)"),
                                ("own", C["actual"], ":", "the sheaf model fitted on the test layout itself")):
        cv = np.median(np.vstack([r["arrays"][f"curve_{key}"] for r in runs]), 0)
        ax.semilogy(t[1:], cv[1:], color=col, ls=ls, label=label)
    ax.set(xlabel="time ahead (s)", ylabel="relative deviation",
           title="Unseen 8-body layouts: only maps placed by the geometry transfer")
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.58), fontsize=9.5)
    return fig


def a2_layout(run):
    a = run["arrays"]
    P, edges = a["example_P"], [tuple(e) for e in a["example_edges"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    draw_layout(a1, P, edges)
    for (u, v) in edges:
        m = (P[u] + P[v]) / 2
        a1.annotate("", m + 0.12 * (P[v] - P[u]) / np.linalg.norm(P[v] - P[u]), m,
                    arrowprops=dict(arrowstyle="-|>", color=C["nominal"], lw=1.2))
    a1.set_title("A test layout: 8 pivots, 11 springs, each on its own axis", fontsize=11)
    mu = a["example_mu"]
    a2.stem(np.arange(len(mu)), mu, basefmt=" ", linefmt=C["nominal"], markerfmt="o")
    a2.set(xlabel="mode", ylabel=r"$\mu_k$ (eigenvalue of $L_F$)",
           title=r"Sheaf frequencies: $\omega_k = \sqrt{\omega_0^2 + \kappa\,\mu_k}$")
    z = int(np.sum(mu < 1e-9))
    a2.annotate(f"{z} zero modes:\nmotions no spring resists", xy=(z - 1, 0), xytext=(0.5, 0.75 * mu.max()),
                arrowprops=dict(arrowstyle="->", color=C["muted"]), fontsize=10)
    return fig


# --------------------------------------------------------------------------------------------------- A3

def a3_counting(runs):
    by = runs[0]["metrics"]["by_chords"]
    keys = sorted(by, key=int)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
    x = np.arange(len(keys))
    n = int(by[keys[0]]["springs"])
    sp = [np.mean([r["metrics"]["by_chords"][k]["springs"] for r in runs]) for k in keys]
    zm = [np.mean([r["metrics"]["by_chords"][k]["zero_modes"] for r in runs]) for k in keys]
    me = [np.mean([r["metrics"]["by_chords"][k]["mechanisms"] for r in runs]) for k in keys]
    a1.bar(x - 0.2, zm, 0.4, color=C["nominal"], label="zero modes (2n − rank R)")
    a1.bar(x + 0.2, me, 0.4, color=C["out"], label="floppy mechanisms (zero modes − 3)")
    a1.plot(x, [2 * n - s for s in sp], "k_", ms=28, mew=2, label="Maxwell's count 2n − springs")
    a1.set_xticks(x, [f"ring + {k} chords\n({s:.0f} springs)" for k, s in zip(keys, sp)])
    a1.set(ylabel="count", title="Motions no spring resists")
    a1.legend(fontsize=9)
    rng = np.random.default_rng(3)
    P = sheaf.layout(8, rng, 2.0, 0.35)
    ring = sheaf.angular_ring(P)
    Z = sheaf.mechanisms(P, ring)
    draw_layout(a2, P, ring)
    m = Z[:, 0].reshape(-1, 2)
    m *= 0.35 / np.abs(m).max()
    for i in range(len(P)):
        a2.add_patch(FancyArrowPatch(P[i], P[i] + m[i], arrowstyle="-|>", mutation_scale=12, color=C["out"], lw=1.6))
    a2.set_title("One floppy mechanism of a ring of 8:\nevery spring moves sideways, none stretches", fontsize=11)
    return fig


def a3_detection(runs):
    kinds = ("random", "floppy", "rigid")
    labels = {"random": "random start", "floppy": "floppy start\n(+2% leak)", "rigid": "translation only"}
    wins = sorted({int(k.split("_")[1]) for k in runs[0]["metrics"]["detection"]})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.7))
    x = np.arange(len(kinds))
    for j, w in enumerate(wins):
        au = [np.mean([r["metrics"]["detection"][f"{k}_{w}"]["auroc"] for r in runs]) for k in kinds]
        a1.bar(x + (j - 0.5) * 0.36, au, 0.36, color=[C["muted"], C["nominal"]][j], label=f"window {w} steps")
    a1.axhline(0.5, color=C["out"], ls=":", lw=1)
    a1.text(2.45, 0.52, "chance", color=C["out"], fontsize=9, ha="right")
    a1.set_xticks(x, [labels[k] for k in kinds])
    a1.set(ylim=(0.4, 1.02), ylabel="AUROC over all 28 pairs", title="Detection along known axes, 1% noise")
    a1.legend(fontsize=9, loc="upper right")
    lv = np.vstack([r["arrays"]["live_visibility"] for r in runs])
    for k, col in zip(range(3), (C["in"], C["near"], C["out"])):
        sel = lv[:, 0] == k
        a2.scatter(np.clip(lv[sel, 1], 1e-4, None), np.clip(np.abs(lv[sel, 2] - 1), 1e-4, None), s=9, alpha=0.5,
                   color=col, label=labels[kinds[k]].replace("\n", " "))
    a2.set(xscale="log", yscale="log", xlabel="visibility: the spring's load in the window (per swing)",
           ylabel="|estimated gate − 1|", title="Live springs: unseen motion, unseen spring")
    a2.axhline(0.5, color=C["muted"], ls=":", lw=1)
    a2.legend(fontsize=8.5, loc="lower left")
    return fig


# --------------------------------------------------------------------------------------------------- A4

def a4_precession(runs):
    a = runs[0]["arrays"]["example_precession_path"]
    pr = runs[0]["metrics"]["precession"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.2]})
    k, orbit = len(a), int(round(2 * np.pi / 2.0 / 0.05)) + 1  # one period of the ellipse, 2 pi / omega0
    for s, col, lab in ((0, C["muted"], "first orbit"), (k // 2, C["nominal"], "after 100 s"),
                        (k - orbit, C["out"], "after 200 s")):
        a1.plot(a[s:s + orbit, 0], a[s:s + orbit, 1], color=col, lw=1.6, label=lab)
    a1.legend(fontsize=9, loc="upper right")
    a1.set_aspect("equal")
    a1.set(xlabel=r"$q_x$ (rod lengths)", ylabel=r"$q_y$", title="One bob seen from above, 200 s:\nits ellipse turns")
    meas = [r["measured"] for r in pr]
    pred = [r["predicted"] for r in pr]
    a2.plot(pred, meas, "o", color=C["nominal"], ms=8)
    lim = max(pred + meas) * 1.1
    a2.plot([0, lim], [0, lim], color=C["muted"], ls=":", lw=1)
    for r in pr:
        a2.annotate(f"a = {r['a']}, b = {r['b']:g}", (r["predicted"], r["measured"]), xytext=(6, -10),
                    textcoords="offset points", fontsize=9)
    a2.set(xlabel=r"predicted $\frac{3}{8}\,\omega_0\,a\,b$ (rad/s)", ylabel="measured (rad/s)",
           title="Apsidal precession: RATTLE against the formula")
    return fig


def a4_lifts(runs):
    kinds = ("none", "per direction", "equivariant", "every odd cubic", "equivariant quintic")
    amps = [r["amplitude"] for r in runs[0]["metrics"]["lone_lifts"]]
    fig, ax = plt.subplots(figsize=(10, 3.7))
    x = np.arange(len(amps))
    cols = (C["out"], C["near"], C["nominal"], C["muted"], C["in"])
    for j, (k, col) in enumerate(zip(kinds, cols)):
        v = [gmean([r["metrics"]["lone_lifts"][i][k]["200"] for r in runs]) for i in range(len(amps))]
        ax.bar(x + (j - 2) * 0.16, v, 0.16, color=col, label=k)
    ax.set_yscale("log")
    ax.set_xticks(x, [f"tilt scale {a}" for a in amps])
    ax.set(ylabel="deviation at 10 s", title="One spherical pendulum: which lift holds its path")
    ax.legend(fontsize=9, ncol=3, loc="upper left")
    return fig


def a4_networks(runs):
    names = ("linear, fixed axes", "lifted, fixed axes", "linear, moving axes", "cubic lift, moving axes",
             "lifted, moving axes", "floor")
    cols = (C["out"], C["near"], C["muted"], C["test"], C["nominal"], C["actual"])
    labels = {"lifted, fixed axes": "quintic lift, fixed axes", "lifted, moving axes": "quintic lift, moving axes",
              "floor": "chaos floor (world restarted 10⁻³ off)"}
    amps = [r["amplitude"] for r in runs[0]["metrics"]["networks"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    x = np.arange(len(amps))
    for ax, h, title in zip(axes, ("20", "200"), ("1 s ahead", "10 s ahead")):
        for j, (nm, col) in enumerate(zip(names, cols)):
            v = [np.median([r["metrics"]["networks"][i][nm][h] for r in runs]) for i in range(len(amps))]
            ax.bar(x + (j - 2.5) * 0.13, np.clip(v, 1e-5, 3), 0.13, color=col, label=labels.get(nm, nm))
        ax.set_yscale("log")
        ax.set_xticks(x, [f"tilt {a}" for a in amps])
        ax.set_title(title)
    axes[0].set_ylabel("median deviation (per trajectory)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("8-body layouts at large swings: the springs' geometry and the bodies' lift are both needed",
                 fontsize=12, fontweight="bold", x=0.01, ha="left")
    return fig


# --------------------------------------------------------------------------------------------------- A5

def a5_timeline(run, dt, every):
    a = run["arrays"]
    truth, rec, det = a["example_truth"], a["example_recall"], a["example_detect"]
    t = np.arange(len(truth)) * dt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    a1.step(t, truth, where="post", color=C["actual"], lw=2.2, label="actual wiring")
    a1.step(t, rec, where="post", color=C["nominal"], lw=1.3, label="recall (binding vertex)")
    a1.plot(t, det, ".", color=C["near"], ms=2.5, label="detection, 20-step window")
    a1.set(ylabel="wiring (index of 256)")
    a1.legend(fontsize=9, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.suptitle("The 3-D capstone: one run, rewired every 2.5 s", fontsize=12, fontweight="bold", x=0.01, ha="left")
    a2.plot(t, a["example_belief_top"], color=C["nominal"], lw=1.2)
    for s in range(every, len(truth), every):
        a2.axvline(s * dt, color=C["out"], ls=":", lw=0.8)
    a2.set(xlabel="time (s)", ylabel="belief in\nits top wiring", ylim=(0, 1.05))
    return fig


def a5_summary(runs):
    names = ("recall", "detect-20", "detect-50", "stale")
    cols = (C["nominal"], C["near"], C["muted"], C["out"])
    kinds = [k for k in ("pattern", "toggle") if k in runs[0]["metrics"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(kinds))
    for j, (nm, col) in enumerate(zip(names, cols)):
        v = [100 * np.mean([r["metrics"][k]["right_wiring"][nm] for r in runs]) for k in kinds]
        a1.bar(x + (j - 1.5) * 0.2, v, 0.2, color=col, label=nm)
        if nm != "stale":
            rv = [np.mean([r["metrics"][k]["ahead_ratio_to_known"][nm] for r in runs]) for k in kinds]
            a2.bar(x + (j - 1) * 0.25, rv, 0.25, color=col, label=nm)
    a1.axhline(90, color=C["in"], ls="--", lw=1)
    a1.set_xticks(x, ["fresh wiring" if k == "pattern" else "one spring flips" for k in kinds])
    a1.set(ylabel="% of steps", title="Right wiring in force")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.09))
    a2.axhline(1.5, color=C["in"], ls="--", lw=1)
    a2.set_xticks(x, ["fresh wiring" if k == "pattern" else "one spring flips" for k in kinds])
    a2.set(ylabel="÷ known gates", title="Deviation 1 s ahead")
    return fig


# --------------------------------------------------------------------------------------------------- A6

def a6_maps(run):
    a = run["arrays"]
    P, edges, pairs, truth = a["P"], [tuple(e) for e in a["edges"]], [tuple(p) for p in a["pairs"]], a["truth"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    lo, hi = P.min(0) - 0.3, P.max(0) + 0.3
    for ax, tag, title in zip(axes, ("poor", "good"), ("one run of 50 steps, 1% noise", "three runs of 200 steps, 1% noise")):
        draw_layout(ax, P, edges, color="#d0d7de", lw=5)
        ev, evec = np.linalg.eigh(a[f"{tag}_S"])
        for k, (u, v) in enumerate(pairs):
            mid = (P[u] + P[v]) / 2
            l1, l2 = min(abs(ev[k, 1]), 1.5), min(abs(ev[k, 0]), 1.5)
            if l1 < 0.1:
                continue
            col = C["nominal"] if truth[k] > 0.5 else C["out"]
            for lam, vec, lw in ((l1, evec[k][:, 1], 2.4), (l2, evec[k][:, 0], 1.2)):
                half = 0.2 * lam * vec
                ax.plot(*np.array([mid - half, mid + half]).T, color=col, lw=lw, solid_capstyle="round")
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
        ax.set_title(title, fontsize=11)
    fig.text(0.01, -0.02, "Grey: the true springs. At each pair's midpoint, its learned map S_ab: a thick segment along the "
                          "top eigenvector and a thin one along the second, each as long as its eigenvalue. Blue: a sprung "
                          "pair; vermillion: an empty pair.", fontsize=9, color=C["muted"], va="top", wrap=True)
    fig.suptitle("Learned 2×2 maps: a real spring comes out as a line along its axis", fontsize=12, fontweight="bold",
                 x=0.01, ha="left")
    return fig


def a6_summary(runs):
    keys = list(runs[0]["metrics"]["summary"])

    def short(k):
        steps, rest = k.split(" steps x ")
        runs_, noise = rest.split(" runs, noise ")
        return f"{steps}×{runs_}\n{100 * float(noise):g}%"

    lab = [short(k) for k in keys]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(keys))
    for j, (nm, col) in enumerate((("map", C["muted"]), ("map, then axis", C["near"]), ("and select", C["nominal"]))):
        v = [np.mean([r["metrics"]["summary"][k][nm]["auroc"] for r in runs]) for k in keys]
        a1.bar(x + (j - 1) * 0.27, v, 0.27, color=col, label=nm)
    a1.axhline(0.5, color=C["out"], ls=":", lw=1)
    a1.set_xticks(x, lab, fontsize=7.5)
    a1.set(ylim=(0.4, 1.02), ylabel="AUROC over 28 pairs", title="Finding the springs without the geometry",
           xlabel="steps × runs, noise")
    a1.legend(fontsize=8.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.42))
    ax_err = [np.median([r["metrics"]["summary"][k]["axis_error_deg_median"] for r in runs]) for k in keys]
    rk = [np.median([r["metrics"]["summary"][k]["second_over_top_median"] for r in runs]) for k in keys]
    a2.bar(x - 0.2, np.clip(ax_err, 1e-3, None), 0.4, color=C["nominal"], label="axis error (degrees)")
    a2.bar(x + 0.2, np.clip(rk, 1e-5, None), 0.4, color=C["in"], label="second ÷ first eigenvalue")
    a2.set_yscale("log")
    a2.set_xticks(x, lab, fontsize=7.5)
    a2.set(title="Sprung pairs: axis and rank one", xlabel="steps × runs, noise")
    a2.legend(fontsize=8.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.42))
    return fig
