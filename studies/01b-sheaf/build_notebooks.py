"""Build stage 1.5, part A's presentation notebooks (spherical pendulums on oriented springs), then execute and export.

    python build_notebooks.py                     # write the .ipynb files
    python build_notebooks.py --execute --html    # ... run them and export code-free HTML to notebooks/html/

Notebooks only display and trigger: the machinery is in `nsp`, the experiment scripts and `figures.py`.
Every number in a finding is computed from the results when the notebook runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nsp.study import build, code, headers, md, setup_cell

STUDY = Path(__file__).resolve().parent
TAG = ("*Stage 1.5 of network-spectral-predictor · part A: spherical pendulums on oriented springs (a sheaf) · "
       "actual = generated world, nominal = prediction*")
PLAYER_NOTE = ("Press **Play** to watch at real speed, or drag the slider. The world is seen from above: pivots are small "
               "rings, actual bobs are filled, nominal bobs are hollow, and the whisker between them is the deviation, "
               "magnified (pick the factor) and coloured against the tolerance. A faint trail shows where each bob has just "
               "been. The trace underneath is the largest deviation over time.")
NOW = ("Step 1 learned one body map K and one spring map M on planar paths and rings of 3 and 5 bodies, transferred them "
       "to 8, tracked rewiring among all 256 wirings of a ring (E7), and step 2 inferred hidden rates with them frozen (H1). "
       "Every spring so far read its two bodies through the same map M: the easiest kind of sheaf, where every restriction "
       "map is the identity.")
IMPORTS = "from nsp import config, graphs, sheaf, viz, world as W"


def a1():
    return [
        md(f"""# A1 · An isotropic control: is 3-D just the plane twice?
{TAG}

The pendulums now swing in two directions. Before anything changes, a control: if every spring pulls equally in every direction, the spherical world should be exactly two planar worlds side by side."""),
        headers("Stage 1.5, part A, first rung. The bodies are spherical pendulums: each tilts in two directions, so a body's "
                "state has four numbers instead of two.", NOW,
                "Maps that each spring places according to its own geometry (sheaf transfer), on bodies that swing in a "
                "plane of directions, learned on small layouts and carried to new ones.",
                "A control first. With isotropic springs, 3-D should factor exactly into two planar copies: step 1's maps "
                "should transfer once per tilt with no change in accuracy, and the structure that says so (a Kronecker "
                "product) should only pay off when data is scarce."),
        setup_cell("a1", IMPORTS),
        code('F.ledger("a1")'),
        md(r"""## The question

Each body now carries two tilts, $q_v=(q_x,\,q_y)$ = horizontal offset of the bob ÷ rod length, and their rates. Ordered phase first, then direction:

$$x_v=\begin{bmatrix}q_x\\ q_y\\ \dot q_x\\ \dot q_y\end{bmatrix}=\underbrace{\begin{bmatrix}\text{position}\\ \text{rate}\end{bmatrix}}_{\text{phase}}\otimes\underbrace{\begin{bmatrix}x\\ y\end{bmatrix}}_{\text{direction}}$$

If every spring pulls equally in every direction, each piece of the generator is a planar piece times $I_2$:

$$A=\underbrace{I_n\otimes A_0\otimes I_2}_{\text{each body, each direction}}-\kappa\,\underbrace{L\otimes E\otimes I_2}_{\text{each spring, each direction}}=\Big(\underbrace{I_n\otimes A_0-\kappa L\otimes E}_{\text{step 1's planar generator}}\Big)\otimes I_2\quad\Longrightarrow\quad e^{A\Delta t}=e^{A_{\text{planar}}\Delta t}\otimes I_2$$

with $A_0=\left[\begin{smallmatrix}0&1\\-\omega_0^2&0\end{smallmatrix}\right]$ one body's generator, $E=\left[\begin{smallmatrix}0&0\\1&0\end{smallmatrix}\right]$ routing a position into an acceleration, $L$ the graph Laplacian and $\kappa$ the stiffness per unit inertia. So step 1's maps should transfer once per tilt, $K\to K_2\otimes I_2$ and $M\to M_2\otimes I_2$: 8 numbers whatever the dimension, against 32 for unconstrained $4\times4$ maps and $32^2=1024$ for one global map of a ring of 8.

**Prediction.** The identity holds to rounding. Step 1's planar maps, run once per tilt, predict the 3-D ring of 8 exactly as well as they predict the planar one. With plenty of data the Kronecker fit and the unconstrained fit agree; with scarce data the Kronecker fit is better, and the global map fails.
**Pass if** the exact 3-D step equals the planar step $\otimes\,I_2$ to $10^{-12}$; the transferred maps' 10 s deviation is within 1.5× of the same maps on planar data; and with the least data the Kronecker fit beats the unconstrained one.""", slide=True),
        code('runs = F.ensure_results("a1")'),
        md(f"""## Nominal vs actual: the ring of 8 in 3-D

The springs here have no axis (they pull alike in every direction), so the ring is drawn on a circle only for display. The nominal world is step 1's planar maps run once per tilt. {PLAYER_NOTE}""", slide=True),
        code("""a = runs[0]["arrays"]
P8 = sheaf.circle_layout(p["n"], 1.3)
display(viz.player_top(P8, a["example_actual"], a["example_nominal"], graphs.ring(p["n"]), dt=world.dt,
                       tol=0.01 * p["amplitude"], title="Step 1's planar maps, once per tilt, on a spherical ring of 8",
                       subtitle="Isotropic springs; maps learned on planar paths and rings of 3 and 5 bodies. "
                                "Tolerance: 1% of the 0.1 rod-length tilt scale."))"""),
        md("## How far ahead the plane's maps hold", slide=True),
        code("F.a1_curves(runs, world.dt);"),
        code("""mm = [r["metrics"] for r in runs]
tr = lambda key, h: [x["transfer"][key][h] for x in mm]
F.say(f"The exact 3-D step equals the planar step ⊗ I₂ to {viz.fmt(max(x['identity_max_abs'] for x in mm), 2)}. "
      f"Step 1's planar maps, run once per tilt on the 3-D ring of 8, deviate by {F.spread(tr('planar_maps_on_3d', '200'))} "
      f"at 10 s, against {F.spread(tr('planar_maps_on_planar', '200'))} for the same maps on planar data and "
      f"{F.spread(tr('3d_from_scratch', '200'))} for a 3-D model fitted from scratch, whose cross-direction entries come out "
      f"at most {viz.fmt(max(x['scratch_cross_direction_max'] for x in mm), 2)}: it learns the factorisation on its own.")"""),
        md("## What the structure buys: scarce and noisy data", slide=True),
        code("F.a1_data_cost(runs);"),
        code("""dc = lambda i, key: [x["data_cost"][i][key] for x in mm]
first, last = 0, len(mm[0]["data_cost"]) - 1
F.say(f"With 20 steps of one trajectory at 0.1% noise, the 8-number Kronecker fit deviates by {F.spread(dc(first, 'kronecker'))} "
      f"at 10 s, the 32-number unconstrained fit by {F.spread(dc(first, 'unconstrained'))}, and the global map blows up. "
      f"With 200 steps of ten trajectories they agree ({F.spread(dc(last - 1, 'kronecker'))} and "
      f"{F.spread(dc(last - 1, 'unconstrained'))}): the structure is free when data is plentiful and pays when it is not.")"""),
        md("## Inspection report", slide=True),
        code("""mean = lambda xs: float(np.mean(xs))
ratio = mean(tr("planar_maps_on_3d", "200")) / mean(tr("planar_maps_on_planar", "200"))
gain = mean(dc(first, "unconstrained")) / mean(dc(first, "kronecker"))
viz.inspection_report([
    {"characteristic": "max |exact 3-D step − planar step ⊗ I₂|", "nominal": 0.0,
     "actual": max(x["identity_max_abs"] for x in mm), "deviation": max(x["identity_max_abs"] for x in mm), "tolerance": 1e-12},
    {"characteristic": "Transferred maps on 3-D ÷ on planar data, deviation at 10 s", "nominal": 1.0, "actual": ratio,
     "deviation": ratio - 1, "tolerance": 0.5},
    {"characteristic": "Unconstrained ÷ Kronecker, least data (20 steps, 0.1% noise)", "nominal": gain, "tolerance": "> 1×",
     "status": "in" if gain > 1 else "out"},
], title="Isotropic control, means over seeds")"""),
        md("## Log"),
        code("F.log(runs)"),
    ]


def a2():
    return [
        md(f"""# A2 · Oriented springs: step 1's maps, placed by the geometry
{TAG}

A spring at its natural length resists only stretch along its own axis. So each spring reads its two bodies through a projector of its own: the first real sheaf in the project."""),
        headers("Stage 1.5, part A, second rung: springs with axes. Pivots are scattered in a plane, and each spring lies "
                "along the line between its pivots.",
                "A1: with isotropic springs the spherical world is exactly two planar ones, and step 1's maps transfer once "
                "per tilt with no loss.",
                "Maps placed by each spring's own geometry, learned on small layouts and carried, unchanged, to layouts "
                "never seen.",
                "Three models learn on random 3- and 5-body layouts and predict unseen 8-body ones: a graph model that "
                "shares one 4 × 4 spring map across every axis; a sheaf model that places one 2 × 2 map along each axis; "
                "and step 1's planar maps pushed through the axes with no 3-D fitting at all."),
        setup_cell("a2", IMPORTS),
        code('F.ledger("a2")'),
        md("## One spring, seen from above", slide=True),
        code("F.restriction_map();"),
        md(r"""## The question

To first order a spring of natural length feels only the part of the relative displacement along its axis $n_e$ (a unit vector in the plane of the pivots). So spring $e=(u,v)$ reads its bodies through the projector $n_en_e^\top$:

$$\underbrace{x(t+1)}_{4n}=\Big(\underbrace{I_n\otimes K}_{\text{each body}}-\sum_e\underbrace{g_e}_{\text{gate}}\;\underbrace{b_eb_e^\top}_{\text{its two bodies}}\otimes\underbrace{M}_{2\times2\text{ spring map}}\otimes\underbrace{n_en_e^\top}_{\text{its axis}}\Big)\,x(t),\qquad b_e=\underbrace{e_v-e_u}_{\text{incidence vector}}$$

Summed over springs, the geometry is a **sheaf Laplacian**, the Gram matrix of the framework's rigidity matrix $R$ (one row per spring: $-n_e^\top$ at $u$, $+n_e^\top$ at $v$):

$$L_F=\sum_e g_e\,\big(b_e\otimes n_e\big)\big(b_e\otimes n_e\big)^{\!\top}=R^\top\operatorname{diag}(g)\,R\qquad(2n\times2n)$$

and with an isotropic body ($K=K_2\otimes I_2$) step 1's spectrum identity carries over with $L_F$ in place of $L$: the step splits into one $2\times2$ block per eigenvalue $\mu_k$ of $L_F$,

$$\operatorname{spec}\big(\text{step}\big)=\bigcup_k\operatorname{spec}\big(K_2-\mu_k M\big),\qquad\omega_k=\sqrt{\omega_0^2+\kappa\,\mu_k}$$

A **graph model**, one $4\times4$ map shared by every spring, cannot place anything: it sees the same coupling whatever the axis.

**Prediction.** The graph model fails on unseen layouts. The sheaf model, fitted on small layouts, and step 1's planar maps pushed through the axes both predict unseen 8-body layouts about as well as a sheaf model fitted on each layout itself, and the fitted spring map comes out as step 1's $M_0$.
**Pass if** both are within 1.5× of the layout's own fit at 10 s on every test layout.""", slide=True),
        code('runs = F.ensure_results("a2")'),
        md(f"""## Nominal vs actual: an unseen layout

The same run twice: first predicted by the sheaf model, then by the graph model. {PLAYER_NOTE}""", slide=True),
        code("""a = runs[0]["arrays"]
for key, label in (("sheaf", "Sheaf model: one 2×2 map placed along each spring's axis"),
                   ("graph", "Graph model: one 4×4 spring map for every axis")):
    display(viz.player_top(a["example_P"], a["example_actual"], a[f"example_nominal_{key}"], a["example_edges"],
                           dt=world.dt, tol=0.01 * p["amplitude"], title=label,
                           subtitle="An 8-body layout never seen in training (maps learned on 3- and 5-body layouts). "
                                    "Tolerance: 1% of the 0.1 rod-length tilt scale."))"""),
        md("## The layout and its sheaf frequencies", slide=True),
        code("F.a2_layout(runs[0]);"),
        md("## How far ahead each model holds", slide=True),
        code("F.a2_curves(runs, world.dt);"),
        code("""mm = [r["metrics"] for r in runs]
at = lambda key: [row[key]["200"] for x in mm for row in x["per_layout"]]
worst = lambda key: [x["worst_ratio_to_own"][key] for x in mm]
F.say(f"At 10 s the graph model is off by {F.spread(at('graph'))}: it cannot tell one axis from another. The sheaf model is "
      f"off by {F.spread(at('sheaf'))}, step 1's planar maps through the axes by {F.spread(at('planar'))}, and a sheaf "
      f"model fitted on each test layout itself by {F.spread(at('own'))}. Worst ratio to that reference: "
      f"{max(worst('sheaf')):.2f}× for the sheaf model, {max(worst('planar')):.2f}× for the planar maps.")"""),
        code("""fit = lambda key, k: [x["fitted"][key][k] for x in mm]
F.say(f"The fitted maps are step 1's: the sheaf model's body map is within {viz.fmt(max(fit('sheaf', 'K_vs_K0')), 2)} of "
      f"K₀ ⊗ I₂ and its spring map within {viz.fmt(max(fit('sheaf', 'M_vs_M0')), 2)} of M₀ (entries of order 0.05). The "
      f"graph model's body map is off by {viz.fmt(max(fit('graph', 'K_vs_K0')), 2)}: it bends its body map trying to absorb "
      "couplings it cannot place.")"""),
        md("## Inspection report", slide=True),
        code("""viz.inspection_report([
    {"characteristic": "Sheaf model ÷ own fit, deviation at 10 s (worst layout)", "nominal": max(worst("sheaf")), "actual": 1.0,
     "deviation": max(worst("sheaf")) - 1, "tolerance": 0.5},
    {"characteristic": "Planar maps through the axes ÷ own fit (worst layout)", "nominal": max(worst("planar")), "actual": 1.0,
     "deviation": max(worst("planar")) - 1, "tolerance": 0.5},
    {"characteristic": "Graph model ÷ own fit (worst layout; expected to fail)", "nominal": max(worst("graph")), "actual": 1.0,
     "deviation": max(worst("graph")) - 1, "tolerance": 0.5},
], title="Unseen 8-body layouts, 3 seeds × 3 layouts")"""),
        md("## Log"),
        code("F.log(runs)"),
    ]


def a3():
    return [
        md(f"""# A3 · Rigidity and detection: which springs can be seen?
{TAG}

A spring at its natural length feels only motion along its axis. So some motions load no spring at all, and a spring that is never loaded cannot be detected."""),
        headers("Stage 1.5, part A, third rung: what the geometry hides.",
                "A2: step 1's maps, placed along each spring's axis, transfer to unseen layouts within 1.22× of a fit on the "
                "layout itself; a model blind to axes fails by about 1000×.",
                "Know in advance which gates the data can and cannot reveal, so that detection and recall (A5) are judged "
                "against what is observable.",
                "Count the motions no spring resists and check them against the world's spectrum, then detect gates along "
                "known axes from runs that load every spring, runs that load almost none, and runs that load none."),
        setup_cell("a3", IMPORTS),
        code('F.ledger("a3")'),
        md(r"""## The question

The sheaf Laplacian is $L_F=R^\top\operatorname{diag}(g)\,R$, so a motion $z$ of the bobs (positions, $2n$ numbers) loads no spring exactly when $Rz=0$:

$$\underbrace{\#\{\text{motions no spring resists}\}}_{\text{zero modes}}=2n-\operatorname{rank}R\;\geq\;\underbrace{3}_{\substack{\text{2 translations}\\ \text{+ 1 rotation}}}\qquad\text{and, generically,}\qquad 2n-\operatorname{rank}R=\max\big(3,\;2n-\#\text{springs}\big)$$

(Maxwell's count; Asimow & Roth 1978). The rest are **floppy mechanisms**: the bobs move, every spring turns, none stretches. Along a zero mode every pendulum swings at exactly $\omega_0$, as if it were alone: $\omega_k=\sqrt{\omega_0^2+\kappa\cdot 0}$.

Detection along known axes is step 1's non-negative least squares with each spring's projector in place:

$$r_v(t)=x_v(t+1)-Kx_v(t)=-\sum_{(a,b)\ni v}g_{ab}\,\big(M\otimes n_{ab}n_{ab}^\top\big)\big(x_v-x_{\text{other}}\big),\qquad g\geq0$$

A gate's column is the relative motion along its axis, so a spring the run never loads leaves a zero column: its gate cannot be seen, whatever the method. The **visibility** of a spring is that load, $\operatorname{rms}_t\lVert n n^\top(q_b-q_a)\rVert$ per unit swing.

**Prediction.** The zero-mode count matches the number of modes at $\omega_0$ in every layout. Detection is near perfect from random starts; from starts that excite only zero modes it falls toward chance, and the live springs it misses are the ones with low visibility.
**Pass if** the counts match in every layout and the random-start AUROC is at least 0.95 at 1% noise. The floppy and translation starts are reported as findings.""", slide=True),
        code('runs = F.ensure_results("a3")'),
        md("## Motions no spring resists", slide=True),
        code("F.a3_counting(runs);"),
        code("""mm = [r["metrics"] for r in runs]
F.say(f"In {100 * min(x['zero_modes_match_modes_at_omega0'] for x in mm):.0f}% of layouts the count 2n − rank R equals the "
      "number of the world's modes that swing at exactly ω₀. A ring of 8 has "
      f"{np.mean([x['by_chords']['0']['zero_modes'] for x in mm]):.0f} such motions, 5 of them floppy; three chords leave "
      f"{np.mean([x['by_chords']['3']['zero_modes'] for x in mm]):.1f}, and five leave "
      f"{np.mean([x['by_chords']['5']['zero_modes'] for x in mm]):.1f}, just above the 3 rigid motions when a random chord "
      "lands where it braces nothing new.")"""),
        md("## Detection, by how the run starts", slide=True),
        code("F.a3_detection(runs);"),
        code("""d = lambda key, k: [x["detection"][key][k] for x in mm]
lv = np.vstack([r["arrays"]["live_visibility"] for r in runs])
fl = lv[lv[:, 0] == 1]
F.say(f"From random starts, detection along known axes finds every live spring: AUROC {F.spread(d('random_50', 'auroc'))}, "
      f"every pair right in {F.spread([100 * v for v in d('random_50', 'exact')])}% of layouts (50-step windows, 1% noise). "
      f"From floppy starts the AUROC falls to {F.spread(d('floppy_50', 'auroc'))}, and from a translation, which loads no "
      f"spring at all, to {F.spread(d('rigid_50', 'auroc'))}, chance. Of the live springs in floppy starts, "
      f"{100 * np.mean(fl[:, 1] < 0.05):.0f}% have visibility below 0.05, and {100 * np.mean(fl[:, 2] < 0.5):.0f}% are "
      "missed: a gate is invisible exactly when the run never loads its spring.")"""),
        md("## Inspection report", slide=True),
        code("""viz.inspection_report([
    {"characteristic": "Layouts where zero modes = modes at ω₀", "nominal": "100%",
     "actual": f"{100 * min(x['zero_modes_match_modes_at_omega0'] for x in mm):.0f}%",
     "status": "in" if min(x["zero_modes_match_modes_at_omega0"] for x in mm) == 1 else "out"},
    {"characteristic": "AUROC, random starts, 50 steps, 1% noise", "nominal": float(np.mean(d("random_50", "auroc"))),
     "tolerance": "≥ 0.95", "status": "in" if min(d("random_50", "auroc")) >= 0.95 else "out"},
    {"characteristic": "AUROC, floppy starts (finding)", "nominal": float(np.mean(d("floppy_50", "auroc"))), "tolerance": "—",
     "status": None},
    {"characteristic": "AUROC, translation only (finding)", "nominal": float(np.mean(d("rigid_50", "auroc"))), "tolerance": "—",
     "status": None},
], title="Rigidity and detection, 3 seeds × 10 layouts × 3 wirings")"""),
        md("## Log"),
        code("F.log(runs)"),
    ]


def a4():
    return [
        md(f"""# A4 · Large swings: precession, lifts, and springs that turn
{TAG}

At large swings a spherical pendulum's own path bends and precesses, and every spring's axis turns with its bobs. Which of the two the maps have to follow, and how."""),
        headers("Stage 1.5, part A, fourth rung: nonlinearity. The world is now RATTLE: rigid rods and real springs between "
                "the bobs, for swings of any size.",
                "A2 and A3: with small swings, step 1's maps placed along each spring's axis transfer to unseen layouts, "
                "and the geometry decides which gates the data can reveal.",
                "Predictions that hold at swings where the linear picture breaks, with the learned maps still recognisably "
                "step 1's.",
                "One pendulum first (its precession, and which lift follows it), then 8-body layouts at three swing sizes: "
                "a lifted body or not, and springs read along their resting axes or from the current geometry. The chaos "
                "floor says how far ahead anything can predict."),
        setup_cell("a4", "from nsp import config, sheaf, sphere, viz, world as W"),
        code('F.ledger("a4")'),
        md(r"""## The question

**The world.** Bob $b_v\in\mathbb R^3$ hangs on a rigid rod of length $\ell$ from pivot $p_v$; a spring joins bobs $u$ and $v$ with natural length $s_e=\lVert P_v-P_u\rVert$. Per unit mass,

$$\ddot b_v=\underbrace{-g\,\hat z}_{\text{gravity}}\;\underbrace{-\,\kappa\sum_e g_e\big(\lVert b_v-b_u\rVert-s_e\big)\frac{b_v-b_u}{\lVert b_v-b_u\rVert}}_{-\kappa f_v:\ \text{the springs}}\;+\;\underbrace{\lambda_v\,(b_v-p_v)}_{\text{rod tension}}$$

integrated by RATTLE (velocity Verlet with the rod constraint solved exactly, Andersen 1983).

**Two nonlinearities.** A pendulum's own is third order in the tilt, and makes a narrow elliptical swing precess: its apsides turn at $\tfrac38\,\omega_0\,a\,b$ for tilt $a$ and sideways rate $b\,\omega_0$. Rotation-equivariant lifts can follow it, per-direction lifts cannot. A spring's is **second** order: a sideways offset $\delta$ stretches it by about $\delta^2/2s_e$, so its relative size is $\delta/s_e$, and with pivots about a rod length apart the springs' geometry matters before the bobs' own nonlinearity does.

**Reading the springs from the current geometry.** The rod takes the part of the springs' pull along itself, so a tilt moves by the tangential part. With $r_v=\big(q_v,\,-\sqrt{1-\lVert q_v\rVert^2}\big)$ the rod's unit vector,

$$\underbrace{Q_v}_{\substack{\text{what the springs}\\ \text{say to }v}}=\underbrace{f_{v,xy}}_{\text{horizontal pull}}-\underbrace{(r_v\cdot f_v)\,q_v}_{\text{taken by the rod}},\qquad x_v(t+1)=\underbrace{W^\top\psi(x_v)}_{\text{lifted body}}-\underbrace{M}_{2\times2}\begin{bmatrix}Q_v\\ \dot Q_v\end{bmatrix}$$

For small swings $Q_v\to\sum_e n_en_e^\top(q_v-q_u)$, A2's read. The lift $\psi$ is $x_v$ times every rotation invariant up to quintic order ($1,\ \lVert q\rVert^2,\ \lVert\dot q\rVert^2,\ q\cdot\dot q$ and their pairwise products): 28 numbers.

**Prediction.** The precession matches the formula. Per-direction lifts do no better than none; equivariant lifts follow one pendulum closely. For networks, neither fix alone is enough, and with both the error falls toward the chaos floor at small and moderate swings, with $M$ still $M_0$.
**Pass if** the measured precession is within 2% of $\tfrac38\omega_0ab$, and at a tilt scale of 0.1 the lifted, current-geometry model is within 5× of the chaos floor at 10 s. Larger swings are reported as findings.""", slide=True),
        code('runs = F.ensure_results("a4")'),
        md("## One pendulum: its ellipse turns", slide=True),
        code("F.a4_precession(runs);"),
        code("F.a4_lifts(runs);"),
        code("""mm = [r["metrics"] for r in runs]
pr = mm[0]["precession"]
lone = lambda i, k: [x["lone_lifts"][i][k]["200"] for x in mm]
F.say(f"The precession matches the formula to within {100 * max(abs(r['measured'] / r['predicted'] - 1) for r in pr):.1f}%. "
      f"At a swing of 0.3, ten seconds ahead, no lift leaves {F.spread(lone(1, 'none'))} and a per-direction cubic lift "
      f"{F.spread(lone(1, 'per direction'))}: it cannot make a rotation. The equivariant cubic lift gets "
      f"{F.spread(lone(1, 'equivariant'))} and the equivariant quintic {F.spread(lone(1, 'equivariant quintic'))}.")"""),
        md(f"""## Nominal vs actual: eight bodies at a tilt scale of 0.3

The same run twice: first predicted by the linear model of A2, then by a lifted body with the springs read from the current geometry. {PLAYER_NOTE}""", slide=True),
        code("""a = runs[0]["arrays"]
for key, label in (("linear_fixed", "Linear, springs along their resting axes (A2's model)"),
                   ("lifted_moving", "Quintic lift, springs read from the current geometry")):
    display(viz.player_top(a["example_P"], a["example_actual"], a[f"example_nominal_{key}"], a["example_edges"],
                           dt=world.dt, tol=0.01 * p["example_amplitude"], title=label,
                           subtitle="RATTLE world, tilt scale 0.3 rod lengths; maps learned on 3- and 5-body layouts at "
                                    "the same swing. Tolerance: 1% of the tilt scale."))"""),
        md("## Eight bodies at three swing sizes", slide=True),
        code("F.a4_networks(runs);"),
        code("""net = lambda i, k, h: [x["networks"][i][k][h] for x in mm]
F.say(f"At a tilt scale of 0.1, the linear model is off by {F.spread(net(0, 'linear, fixed axes', '200'))} at 10 s. A lifted "
      f"body alone gets {F.spread(net(0, 'lifted, fixed axes', '200'))} and the current geometry alone "
      f"{F.spread(net(0, 'linear, moving axes', '200'))}; together, {F.spread(net(0, 'lifted, moving axes', '200'))}, "
      f"against a chaos floor of {F.spread(net(0, 'floor', '200'))}. At 0.3: {F.spread(net(1, 'lifted, moving axes', '20'))} "
      f"at 1 s and {F.spread(net(1, 'lifted, moving axes', '200'))} at 10 s, against {F.spread(net(1, 'linear, fixed axes', '200'))} "
      "for the linear model.")"""),
        code("""Ms = np.array([x["networks"][i]["M_lifted_moving"] for x in mm for i in range(3)])
close = [x["networks"][2]["closest_bobs_min"] for x in mm]
F.say(f"The learned spring map stays step 1's: across seeds and swing sizes its entries range over "
      f"{np.round(Ms.min(0).ravel(), 5).tolist()} to {np.round(Ms.max(0).ravel(), 5).tolist()}, against M₀ ≈ "
      "[0.00125, 0.00002, 0.0498, 0.00125]. At a tilt scale of 0.5 the bobs come within "
      f"{min(close):.2f} to {max(close):.2f} rod lengths of each other: the springs nearly fold, the edge of this model class.")"""),
        md("## Inspection report", slide=True),
        code("""mean = lambda xs: float(np.mean(xs))
worst_prec = max(abs(r["measured"] / r["predicted"] - 1) for r in pr)
ratio_floor = mean(net(0, "lifted, moving axes", "200")) / mean(net(0, "floor", "200"))
viz.inspection_report([
    {"characteristic": "Precession, measured ÷ (3/8) ω₀ a b, worst start", "nominal": 1.0, "actual": 1 + worst_prec,
     "deviation": worst_prec, "tolerance": 0.02},
    {"characteristic": "Tilt 0.1, lifted + current geometry ÷ chaos floor, 10 s", "nominal": ratio_floor,
     "tolerance": "≤ 5×", "status": "in" if ratio_floor <= 5 else "out"},
    {"characteristic": "Tilt 0.3, lifted + current geometry, 10 s (finding)",
     "nominal": mean(net(1, "lifted, moving axes", "200")), "tolerance": "—", "status": None},
], title="Large swings, means over seeds")"""),
        md("## Log"),
        code("F.log(runs)"),
    ]


def a5():
    return [
        md(f"""# A5 · The capstone in 3-D: rewired every 2.5 s, picked from all 256
{TAG}

E7 again, on oriented springs: eight spherical pendulums on a circle, their ring rewired every 2.5 s, the wiring picked from the complete bank. Every stored wiring's step is now the sheaf model's."""),
        headers("Stage 1.5, part A, fifth rung: everything together, as E7 was for step 1.",
                "A2 to A4: step 1's maps, placed along each spring's axis, transfer to unseen layouts; the geometry decides "
                "which gates can be seen; at large swings the springs are read from the current geometry.",
                "Selection from a bank that works as well on a sheaf as it did on the plane, with maps learned only on small "
                "layouts.",
                "E7's protocol, unchanged except for the world: recall with the binding vertex over all 256 wirings, sliding "
                "detection along known axes, a stale baseline and known gates, under fresh rewiring and single-spring flips."),
        setup_cell("a5", IMPORTS),
        code('F.ledger("a5")'),
        md(r"""## The question

The binding vertex keeps a belief $\pi$ over the bank's 256 stored wirings and filters it step by step, each wiring's evidence coming from how well its step predicts:

$$\alpha(t+1)=\operatorname{diag}\big(\ell(t+1)\big)\,T^\top\alpha(t),\qquad \ell_c(t+1)=\exp\!\Big(-\tfrac12\big\lVert x(t+1)-S_c\,x(t)\big\rVert^2_{\Sigma^{-1}}\Big),\qquad S_c=\underbrace{I_8\otimes K-\sum_e g^{(c)}_e\,b_eb_e^\top\otimes M\otimes n_en_e^\top}_{\text{the sheaf model's step for wiring }c}$$

with $T$ the uniform transition prior at hazard $1/50$. The ring's eight springs lie along the octagon's eight sides, so no two share an axis; with every spring live, a ring of 8 on a circle still has 8 zero modes (A3), so some motions are invisible to every wiring.

**Prediction.** As in E7: recall locks onto the right wiring within a few steps of each switch and keeps it about 90% of the time; detection is held back by its window; one second ahead, recall predicts within 1.5× of known gates.
**Pass if** recall has the right wiring on at least 90% of steps, its median re-lock is at most 5 steps and at least 5× faster than the best detector, and its deviation 1 s ahead is within 1.5× of known gates (fresh rewiring).""", slide=True),
        code('runs = F.ensure_results("a5")'),
        md(f"""## Nominal vs actual: one run, predicted one second ahead with recall

The nominal world at each moment is the prediction made one second earlier, from the measured state, with the wiring recall believed then. Dashed springs are switched off. {PLAYER_NOTE}""", slide=True),
        code("""a = runs[0]["arrays"]
k = p["horizon"]
pats = a["patterns"]
gates = pats[np.r_[a["example_truth"], a["example_truth"][-1]]][k:]
display(viz.player_top(a["example_P"], a["example_actual"][k:], a["example_nominal_recall"], a["example_edges"], gates,
                       dt=world.dt, tol=0.01 * p["amplitude"], t0=k * world.dt,
                       switch_steps=[s - k for s in range(p["switch_every"], len(a["example_truth"]), p["switch_every"])],
                       title="Recall over all 256 wirings: the world as predicted one second earlier",
                       subtitle="8 spherical pendulums on a circle, ring of oriented springs rewired every 2.5 s, 1% "
                                "measurement noise. Time starts 1 s in. Tolerance: 1% of the 0.1 tilt scale."))"""),
        md("## The wiring, step by step", slide=True),
        code('F.a5_timeline(runs[0], world.dt, p["switch_every"]);'),
        md("## Against E7's criteria", slide=True),
        code("F.a5_summary(runs);"),
        code("""mm = [r["metrics"] for r in runs]
g = lambda kind, key, name: [x[kind][key][name] for x in mm]
F.say(f"Under fresh rewiring, recall has the right wiring on {F.spread([100 * v for v in g('pattern', 'right_wiring', 'recall')])}% "
      f"of steps (E7 on the plane: 91.6%) and re-locks in a median of {F.spread(g('pattern', 'relock_median', 'recall'))} steps, "
      f"against {F.spread(g('pattern', 'relock_median', 'detect-20'))} for 20-step detection. One second ahead it is "
      f"{F.spread(g('pattern', 'ahead_ratio_to_known', 'recall'))}× the deviation with known gates. When one spring flips "
      f"at a time, recall holds {F.spread([100 * v for v in g('toggle', 'right_wiring', 'recall')])}% and detection "
      f"{F.spread([100 * v for v in g('toggle', 'right_wiring', 'detect-20')])}%.")"""),
        md("## Inspection report", slide=True),
        code("""mean = lambda xs: float(np.mean(xs))
right = mean(g("pattern", "right_wiring", "recall"))
rl, rd = mean(g("pattern", "relock_median", "recall")), mean(g("pattern", "relock_median", "detect-20"))
ahead = mean(g("pattern", "ahead_ratio_to_known", "recall"))
viz.inspection_report([
    {"characteristic": "Right wiring in force, recall", "nominal": right, "tolerance": "≥ 0.90",
     "status": "in" if right >= 0.9 else "out"},
    {"characteristic": "Median re-lock (steps), recall", "nominal": rl, "tolerance": "≤ 5",
     "status": "in" if rl <= 5 else "out"},
    {"characteristic": "Detection ÷ recall, median re-lock", "nominal": rd / rl, "tolerance": "≥ 5×",
     "status": "in" if rd / rl >= 5 else "out"},
    {"characteristic": "Recall ÷ known gates, deviation 1 s ahead", "nominal": ahead, "actual": 1.0,
     "deviation": ahead - 1, "tolerance": 0.5},
], title="The 3-D capstone, fresh rewiring, 3 seeds × 20 runs")"""),
        md("## Log"),
        code("F.log(runs)"),
    ]


def a6():
    return [
        md(f"""# A6 · Learning the axes: gates that are maps
{TAG}

So far every spring's axis was given by the pivots. Here nothing about the geometry is given: every pair of bodies gets a $2\\times2$ map, learned from motion alone."""),
        headers("Stage 1.5, part A, sixth rung: the restriction maps themselves are learned.",
                "A2 to A5: with each spring's axis given, step 1's maps transfer, detection sees what the motion loads, "
                "and selection from the complete bank works on the sheaf as it did on the plane.",
                "A network that finds its own restriction maps, so that sheaf transfer does not depend on knowing the "
                "geometry in advance.",
                "Replace each scalar gate with a symmetric 2 × 2 map gate, fit all 28 at once by least squares, and check "
                "whether real springs come out as projectors along their axes; then read the axes off, detect the gates "
                "along them, and predict."),
        setup_cell("a6", IMPORTS),
        code('F.ledger("a6")'),
        md(r"""## The question

A scalar gate $g_{ab}$ becomes a **map gate**: a symmetric $2\times2$ matrix $S_{ab}$ (3 numbers) that replaces $g_{ab}\,n_{ab}n_{ab}^\top$. The residual is still linear in it, so one least-squares solve learns every pair's map at once:

$$\underbrace{x_v(t+1)-\big(K_2\otimes I_2\big)x_v(t)}_{\text{residual }r_v}=-\sum_{(a,b)\ni v}\big(M\otimes \underbrace{S_{ab}}_{\begin{bmatrix}s_1&s_2\\ s_2&s_3\end{bmatrix}}\big)\big(x_v-x_{\text{other}}\big)$$

Nothing forces $S_{ab}$ to be a spring. A real spring at its natural length should come out **rank one**, $S_{ab}=g\,nn^\top$: top eigenvalue $\approx1$, top eigenvector along the axis, second eigenvalue $\approx0$. An empty pair should come out $\approx0$. Three estimators:
- **map**: the least-squares $S_{ab}$ as they come out (they can be indefinite: a negative stiffness);
- **map, then axis**: each pair's axis read off its $S_{ab}$, then the gates along those axes by non-negative least squares (A3's detector), so every coupling is $g\,nn^\top$ with $g\geq0$;
- **and select**: the pairs whose gate clears 0.5 kept as springs along their learned axes, the rest dropped.

**Prediction.** With enough motion the maps come out rank one along the true axes and the wiring is found exactly; one short run is not enough, for the same reason as in A3 and E5.
**Pass if**, with three runs of 200 steps at 1% noise, the wiring is exact in every layout, the median axis error is under 1°, and the median second eigenvalue is under 1% of the first.""", slide=True),
        code('runs = F.ensure_results("a6")'),
        md("## The learned maps, drawn on the layout", slide=True),
        code("F.a6_maps(runs[0]);"),
        md("## How much motion it takes", slide=True),
        code("F.a6_summary(runs);"),
        code("""mm = [r["metrics"] for r in runs]
good, poor = "200 steps x 3 runs, noise 0.01", "50 steps x 1 runs, noise 0.01"
def s(key, *path):
    out = []
    for x in mm:
        d = x["summary"][key]
        for k in path:
            d = d[k]
        out.append(d)
    return out
F.say(f"With three runs of 200 steps at 1% noise, the selected wiring is exact in "
      f"{F.spread([100 * v for v in s(good, 'and select', 'exact')])}% of layouts; the learned axes are off by a median "
      f"{F.spread(s(good, 'axis_error_deg_median'))}°, and each sprung pair's second eigenvalue is "
      f"{F.spread([100 * v for v in s(good, 'second_over_top_median')])}% of its first: the maps come out as springs. One run "
      f"of 50 steps finds them at AUROC {F.spread(s(poor, 'map', 'auroc'))}, with axes off by "
      f"{F.spread(s(poor, 'axis_error_deg_median'))}°.")"""),
        code("""F.say(f"Predicting with the selected maps: {F.spread(s(good, 'and select', 'vs_known_20_median'))}× the deviation of the "
      f"known geometry 1 s ahead and {F.spread(s(good, 'and select', 'vs_known_200_median'))}× at 10 s. The known geometry is "
      "exact up to step 1's two-hop error, so small axis errors on eleven springs show up as a few times its tiny "
      "deviation. With clean data the selected maps match the known geometry "
      f"({F.spread(s('200 steps x 3 runs, noise 0.0', 'and select', 'vs_known_200_median'))}× at 10 s).")"""),
        md("## Inspection report", slide=True),
        code("""mean = lambda xs: float(np.mean(xs))
viz.inspection_report([
    {"characteristic": "Exact wiring, 3 runs × 200 steps, 1% noise", "nominal": mean(s(good, "and select", "exact")),
     "tolerance": "= 1", "status": "in" if min(s(good, "and select", "exact")) == 1 else "out"},
    {"characteristic": "Median axis error (degrees)", "nominal": mean(s(good, "axis_error_deg_median")), "tolerance": "< 1°",
     "status": "in" if max(s(good, "axis_error_deg_median")) < 1 else "out"},
    {"characteristic": "Second ÷ first eigenvalue, sprung pairs", "nominal": mean(s(good, "second_over_top_median")),
     "tolerance": "< 0.01", "status": "in" if max(s(good, "second_over_top_median")) < 0.01 else "out"},
    {"characteristic": "AUROC, one run of 50 steps (finding)", "nominal": mean(s(poor, "map", "auroc")), "tolerance": "—",
     "status": None},
], title="Learning the axes, 3 seeds × 10 layouts")"""),
        md(r"""## Next

Part A is complete: spherical pendulums, springs that read their bodies through their own axes, transfer through those maps, the rigidity that decides what can be seen, large swings read from the current geometry, selection from the complete bank, and maps learned rather than given. Part B, a less constrained system, is still being workshopped (collisions in a viscous medium is the current proposal). Step 2's H2 follows stage 1.5."""),
        md("## Log"),
        code("F.log(runs)"),
    ]


NOTEBOOKS = {"a1_isotropic": a1, "a2_oriented": a2, "a3_rigidity": a3, "a4_large_swings": a4, "a5_capstone": a5,
             "a6_learn_axes": a6}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--html", action="store_true")
    args = ap.parse_args()
    build(STUDY, NOTEBOOKS, args.names, args.execute, args.html)
