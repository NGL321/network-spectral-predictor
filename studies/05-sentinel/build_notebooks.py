"""Build the S series' presentation notebooks (Part 3: the road to the sentinel), then execute and export.

    python build_notebooks.py                     # write the .ipynb files
    python build_notebooks.py --execute --html    # ... run them and export code-free HTML to notebooks/html/
    python build_notebooks.py s0 --execute --html # one notebook

Notebooks only display and trigger: the machinery is in `nsp`, the experiment scripts and `figures.py`.
Every number in a finding is computed from the results when the notebook runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nsp.study import build, code, headers, md, setup_cell

STUDY = Path(__file__).resolve().parent
TAG = ("*S series of network-spectral-predictor · Part 3, the road to the sentinel: an active predictive coding "
       "model with a narrow sensory band, a narrow actuator band and one energy · actual = generated world, nominal "
       "= prediction*")
IMPORTS = "from nsp import config, viz"
PART2 = ("Part 2 rebuilt the flat model as a predictive graph: every vertex and edge a tank reservoir predicting its "
         "own next state. Its best design (difference edges along the springs, split vertices, the state alone, two "
         "hops, a readout linear by default) matches Part 1 given the springs' axes, and was reproduced from committed "
         "code. Learned, those axes still cost 1.5 times the true axes' excess at the main noise level (G4, nine "
         "layouts), though each sits within 0.015–0.05° of its spring.")
SENTINEL = ("The sentinel: an active predictive coding model built from this graph, with a narrow sensory band, a "
            "narrow actuator band, and one cost and one predictive function across the graph, able to learn new "
            "environments and action policies at a flat level (`PLAN.md`).")


# --------------------------------------------------------------------------------------------------- S0

S0_QUESTION = r"""## The question

**The graph** is G4's best, unchanged: every body a vertex split into two copies (one per tilt direction) clamped to its reading, every spring a *difference edge* reading the difference across it along one axis, $s_e=\tfrac{1}{\sqrt2}\,n_e^{\top}(y_a-y_b)$, and writing it back along the same axis, two hops (the second a tick late), one tank reservoir per input and one readout per family, linear unless the data pay for more. A difference edge in the plane has **one free number, its angle** $\theta_e$, the direction of $n_e=(\cos\theta_e,\sin\theta_e)$.

**How it learns.** The readouts are solved in closed form; the angles start from a closed-form joint fit and move by gradient of the vertices' prediction energy. In G4 that energy was measured on the last 4 of the 20 training runs, with the readouts solved on the other 16, for 60 Adam steps of size 0.003:

$$\underbrace{\mathcal E_{\text{holdout}}(\theta)=\frac{1}{|\text{rows}|}\sum_{r\in\text{last 4}}\ \sum_{v,t}\big(y_v^{(r)}(t+1)-\hat y_v^{(r)}(t)\big)^2}_{\text{G4: readouts solved on the other 16 runs}}\qquad \underbrace{\mathcal E_{\text{cross}}(\theta)=\frac{1}{|\text{rows}|}\sum_{k=1}^{5}\ \sum_{r\in\text{part }k}\ \sum_{v,t}\big(y_v^{(r)}(t+1)-\hat y_v^{(r,-k)}(t)\big)^2}_{\text{every run held out once, readouts solved on the other 16 each time}}$$

with $y_v(t)$ a body's reading, $\hat y_v(t)$ the graph's prediction of $y_v(t+1)$ made at $t$, and $\hat y^{(r,-k)}$ that prediction with the readouts solved without part $k$. The cross-fitted energy lets all 20 runs teach the angles, five times G4's data, for one pass of features: the parts' normal equations are the whole set's minus their own.

**Two suspects.** *Data*: four runs fix eight angles only so well, so the held-out optimum sits off the true axes by sampling error. *Resolution*: an Adam step of 0.003 moves an angle by about 0.2° a step, more than the errors that matter, so the optimizer may stop short of the optimum it is given.

| Arm | How the angles learn |
| --- | --- |
| adam | G4's learning, reproduced: 60 Adam steps on $\mathcal E_{\text{holdout}}$ |
| adam_refine | then L-BFGS over the 8 angles on the same energy (strong Wolfe line search, up to 40 iterations): resolution, same data |
| crossfit | 60 Adam steps on $\mathcal E_{\text{cross}}$: five times the data |
| crossfit_refine | then L-BFGS on $\mathcal E_{\text{cross}}$ |
| true | the true axes |

Every arm's final readouts are chosen and solved as G4's were, so the arms differ only in their angles.

**Two diagnostics.** Each training objective is measured at the learned angles and at the true axes: below the truth means the edges fit the runs they learned from better than the truth does (sampling error); above means the optimizer stopped short. And **what each spring's error costs**: the test excess as a function of the angles, readouts re-solved at every point (their ridges held at the true axes' choice), expanded spring by spring around the true axes,

$$\Delta(\delta)\;\approx\;\sum_{e}\Big(\underbrace{g_e\,\delta_e}_{\text{slope}}+\underbrace{\tfrac12\,h_e\,\delta_e^{2}}_{\text{curvature}}\Big),\qquad \delta_e=\theta_e^{\text{learned}}-\theta_e^{\text{true}}\ (\text{folded into }[-\tfrac{\pi}{2},\tfrac{\pi}{2})),$$

with $g_e$ and $h_e$ found by central differences of 0.011° in one angle at a time. The slope is not zero at the truth: the readouts are fitted to noisy runs, so the test error's minimum need not sit exactly on the true axes.

**Expectations, registered before the run** (`PLAN.md`), over G4's nine layouts: (1) `adam` reproduces G4's learned graph; (2) at the main level the learned edges fit their own held-out runs better than the true axes do in at least 6 of 9 settings, so the gap is sampling error; (3) refining on the same 4 runs changes the main level's learned/true ratio by less than 10%; (4) cross-fitting brings that ratio from about 1.5 to 1.2 or less, and refining it adds little; (5) the cost predicted spring by spring tracks `adam`'s actual cost across the 18 settings with correlation 0.8 or more."""


def s0():
    return [
        md(f"""# S0 · Closing the gap G4 left
{TAG}

Part 3 opens. Before the graph learns anything new, the one gap Part 2 left open: its learned edges sit within hundredths of a degree of their springs, yet at the main noise level that still costs half again the true axes' excess. Is that the data the edges learn from, or the optimizer's resolution? And which springs' errors cost the most?"""),
        headers("Part 3, rung 0: the flat predictive graph of Part 2, its springs given, on G4's world, layouts and "
                "runs.", PART2, SENTINEL + " Every later rung learns edges this way, so this one has to be right "
                "first.",
                "Five ways to learn the same edges from the same start (G4's, reproduced; refined by L-BFGS; "
                "cross-fitted over all 20 training runs; both; the true axes), each training objective checked at "
                "the learned and the true angles, and each spring's slope and curvature in the test error."),
        setup_cell("s0", IMPORTS),
        code('F.ledger("s0")'),
        md(S0_QUESTION, slide=True),
        code('runs = F.ensure_results("s0")'),
        md("## The headline", slide=True),
        code("F.s0_arms(runs);"),
        code("F.s0_table(runs)"),
        code(S0_HEADLINE),
        md("## Data or resolution", slide=True),
        code("F.s0_objective(runs);"),
        code(S0_OBJECTIVE),
        md("## What an angle error costs", slide=True),
        code("F.s0_cost(runs);"),
        code(S0_COST),
        md("## Inspection report", slide=True),
        code(S0_REPORT),
        md(S0_SAYS),
        code("F.log(runs)"),
    ]


S0_SAYS = r"""## What this says

**The gap G4 left was data, not the optimizer.** In every one of the nine layouts at the main level, and in every one at the quietest, the edges learned as G4 learns fit the four held-out runs they learned from better than the true axes fit them. The optimizer is not stopping short of its target; its target sits off the truth by sampling error. Sharpening the optimizer on the same four runs (L-BFGS) moves the main level's learned ÷ true from 1.53 to 1.50.

**Cross-fitting closes most of it.** Learned from the energy cross-fitted over all twenty training runs (each run held out once, readouts solved on the other sixteen: five times the data for one pass of features), the edges cost 1.09 times the true axes' excess at the main level instead of 1.53 (median over nine layouts; the worst layout 1.52 instead of 3.66), and 1.12 instead of 1.17 at the quietest. Their angles sit 0.0099° off instead of 0.025° (main) and 0.0063° instead of 0.012° (quietest). Against Part 1 with the sheaf given, the learned graph now leaves 0.71% against 0.60% at the main level and 4.4% against 4.3% at the quietest: 1.18 and 1.03 times (G4: 1.72 and 1.09). Refining the cross-fitted edges adds a little more (1.06 and 1.09) for a third more time.

**Seeds matter.** Seed 0 alone said cross-fitting did not help at the main level (1.04 → 1.11 times the true axes); seeds 1 and 2, whose G4 edges had cost the most, carry the gain. One seed would have told the wrong story.

**What an angle error costs.** Predicted spring by spring from each spring's slope and curvature in the test error at the true axes, the cost of the learned angles tracks their actual cost with correlation 0.95 across the 18 settings (0.99 for the cross-fitted edges). A spring's curvature runs from 1,200 to 3,000 per radian² at the main level and from 18,000 to 60,000 at the quietest, so 0.03° off in one median spring costs 0.03 points of excess at the main level and 0.4 at the quietest. The costs are lopsided: in the median layout one spring carries 70% of G4's predicted cost at the main level. The slope at the true axes is not zero (the readouts are fitted to noisy runs), which is why learned angles can beat the true axes on test, as the cross-fitted edges do in two layouts at the main level.

**As registered,** all five expectations hold: G4 reproduced to machine precision (2.2 × 10⁻¹⁶ relative, all 18 settings); the learned edges beat the truth on their own held-out runs in 9 of 9 layouts; refining on the same runs moves the ratio 2%; cross-fitting brings it to 1.09 and refining adds 3%; the predicted cost tracks the actual at r = 0.95.

**For the rest of Part 3,** every stage learns edges from the cross-fitted energy, without refinement.

## Next

- **S1 · finding the springs**, with this learner, among all fifteen pairs.

## Log

- **5 Dec, seed 0** (39 minutes, while S1's smoke test also ran): launched a minute before the tree it ran on was committed as 3b1fc08, so its record reads `42c9910+dirty`. A rerun of its first setting from committed code (29a15d2) reproduced every number of that setting exactly (`results/s0/seed-0/spotcheck.json`).
- **5 Dec, seeds 1 and 2** (33 and 51 minutes; the second shared the cores with S2b's tests): from committed code, 118c3ac and d90c399. Nothing S0 runs changed between them."""


S0_HEADLINE = r"""import numpy as np
qs = F.levels(runs)
qm, qq = qs
e = lambda m, q: 100 * float(np.median(F.s0_excess(runs, q, m)))
rat = lambda m, q: float(np.median(F.s0_ratio(runs, q, m)))
fmt = lambda x: viz.fmt(x, 3) + "%"
F.say(f"Over nine layouts, the true axes leave {fmt(e('true', qm))} more error variance than the exact Kalman filter "
      f"at the main level and {fmt(e('true', qq))} at the quietest (medians); Part 1, given the sheaf, "
      f"{fmt(e('part1', qm))} and {fmt(e('part1', qq))}. Learned as in G4: {fmt(e('adam', qm))} and "
      f"{fmt(e('adam', qq))}, {viz.fmt(rat('adam', qm), 3)} and {viz.fmt(rat('adam', qq), 3)} times the true axes "
      f"(median of the per-layout ratios). Refined on the same runs: {viz.fmt(rat('adam_refine', qm), 3)} and "
      f"{viz.fmt(rat('adam_refine', qq), 3)}. Cross-fitted over all 20 runs: {viz.fmt(rat('crossfit', qm), 3)} and "
      f"{viz.fmt(rat('crossfit', qq), 3)}; refined too: {viz.fmt(rat('crossfit_refine', qm), 3)} and "
      f"{viz.fmt(rat('crossfit_refine', qq), 3)}.")"""

S0_OBJECTIVE = r"""below = lambda m, q: sum(row["arms"][m]["objective"]["learned"] < row["arms"][m]["objective"]["true"]
                         for row in F.rows(runs, q))
nset = len(F.rows(runs, qm))
F.say("The training objective at the learned angles is below its value at the true axes in " + "; ".join(
      f"{below(m, qm)} of {nset} settings at the main level and {below(m, qq)} at the quietest for {F.S0_ARMS[m]}"
      for m in ("adam", "adam_refine", "crossfit", "crossfit_refine")) + ".")"""

S0_COST = r"""from scipy.stats import pearsonr
pa = [row["arms"]["adam"]["cost"] for row in F.rows(runs)]
r_adam = pearsonr([c["predicted"] for c in pa], [c["actual"] for c in pa])[0]
pc = [row["arms"]["crossfit"]["cost"] for row in F.rows(runs)]
r_cross = pearsonr([c["predicted"] for c in pc], [c["actual"] for c in pc])[0]
curv = lambda q: np.concatenate([np.asarray(row["sensitivity"]["curvature"]) for row in F.rows(runs, q)])
F.say(f"Predicted spring by spring from each spring's slope and curvature at the true axes, the cost of G4's angle "
      f"errors tracks their actual cost with correlation {viz.fmt(r_adam, 2)} across all 18 settings "
      f"({viz.fmt(r_cross, 2)} for the cross-fitted edges). A spring's curvature runs from "
      f"{viz.fmt(curv(qm).min() / 1e3, 2)} to {viz.fmt(curv(qm).max() / 1e3, 2)} thousand per radian² at the main level "
      f"(median {viz.fmt(np.median(curv(qm)) / 1e3, 2)}): an error of 0.03° in one such spring alone costs "
      f"{viz.fmt(100 * 0.5 * np.median(curv(qm)) * np.radians(0.03) ** 2, 2)} points of excess.")"""

S0_REPORT = r"""rep = []
nset = len(F.rows(runs, qm))
worst, ncomp = F.s0_reproduces(runs)
rep.append({"characteristic": "`adam` reproduces G4's learned edges (excess ratio, largest relative difference)",
            "nominal": "≤ 1e-9", "actual": f"{worst:.1e} over {ncomp} settings", "tolerance": "—",
            "status": "in" if worst <= 1e-9 else "out"})
low = below("adam", qm)
rep.append({"characteristic": "Learned edges fit their own held-out runs better than the true axes (main level)",
            "nominal": "≥ 6 of 9", "actual": f"{low} of {nset}", "tolerance": "—", "status": "in" if low >= 6 else "out"})
ch = abs(rat("adam_refine", qm) / rat("adam", qm) - 1)
rep.append({"characteristic": "Refining on the same 4 runs changes learned ÷ true (main, median)", "nominal": "< 10%",
            "actual": f"{100 * ch:.1f}% ({viz.fmt(rat('adam', qm), 3)} → {viz.fmt(rat('adam_refine', qm), 3)})",
            "tolerance": "—", "status": "in" if ch < 0.10 else "out"})
rep.append({"characteristic": "Cross-fitting: learned ÷ true at the main level (median)", "nominal": "≤ 1.2",
            "actual": viz.fmt(rat("crossfit", qm), 3), "tolerance": "—",
            "status": "in" if rat("crossfit", qm) <= 1.2 else "out"})
chc = abs(rat("crossfit_refine", qm) / rat("crossfit", qm) - 1)
rep.append({"characteristic": "Refining the cross-fitted edges changes learned ÷ true (main, median)",
            "nominal": "little (< 10%, as for G4's)", "actual": f"{100 * chc:.1f}% ({viz.fmt(rat('crossfit', qm), 3)} → "
            f"{viz.fmt(rat('crossfit_refine', qm), 3)})", "tolerance": "—", "status": "in" if chc < 0.10 else "out"})
rep.append({"characteristic": "Cost predicted spring by spring against actual (adam, 18 settings)", "nominal": "r ≥ 0.8",
            "actual": viz.fmt(r_adam, 2), "tolerance": "—", "status": "in" if r_adam >= 0.8 else "out"})
viz.inspection_report(rep, title="S0 against its registered expectations")"""


# --------------------------------------------------------------------------------------------------- S1

S1_QUESTION = r"""## The question

**Until now every graph was given its springs.** Here it is given every pair of bodies: 15 candidate difference edges for 6 bodies, 8 of them springs. Which are the springs? Two ways to rank the pairs:

| Ranking | How it ranks the pairs |
| --- | --- |
| closed-form fit | the joint least squares behind the closed-form start, over all 15 pairs at once: each pair's block strength $\sigma_1(M_{ab})$, how strongly one body's next reading depends on its difference to the other, given everything else (Granger's question, asked of all pairs together) |
| gated edges | difference edges on every pair, each with a gate $w_e\in(0,1]$ on its messages, learned with the edges' angles by gradient of the vertices' energy plus a penalty on the gates |

The gated edges learn by

$$\min_{\theta,\,u}\ \underbrace{\frac{\mathcal E_{\text{cross}}(\theta,w)}{\mathcal E_{\text{cross}}(\theta_0,w_0)}}_{\text{the energy, relative to its start}}\;+\;\underbrace{\lambda\sum_e w_e}_{\text{what the gates cost}},\qquad w_e=\frac{\sigma(u_e)}{\max_f\sigma(u_f)},$$

with $\theta$ the edges' angles, $u_e$ each gate's logit, $\sigma$ the logistic function and $\lambda=10^{-3}$: an edge whose messages do not pay for its gate is pushed shut. Dividing by the largest gate keeps the penalty from shrinking every gate while the shared readout grows to match (only the gates' ratios mean anything to a shared readout).

**How many pairs to keep.** For $k=0,\dots,15$, the ranking's top $k$ pairs as difference edges at the ranking's angles, readouts re-solved, scored by the energy the learner trains on; the best $k$ is kept, and the graph on those pairs is learned as S0 learns the true springs (`known`). The energy is S0's choice, cross-fitted over all 20 training runs.

**Expectations, registered before the run** (`PLAN.md`): (1) the closed-form ranking's median AUROC is 0.99 or more at both levels; (2) it keeps exactly the springs in at least 8 of 9 layouts at the main level; (3) gated learning ranks at least as well (AUROC at least as high) in at least 7 of 9 layouts at each level; (4) at the main level the kept graph's excess is within 1.1 times the known springs' graph's (median).

**An addendum, registered after the first seed** (`PLAN.md`, Changes). The first seed found the springs perfectly at the main level and failed at the quietest. The closed-form ranking asks, a tick at a time, how one body's next reading depends on another's; in the quiet world almost nothing new arrives from tick to tick and each body's own past already predicts it, so that question has little to work with. The springs are still in the data. In a world of undamped linear oscillators every tilt obeys

$$\underbrace{x(t+L)+x(t-L)}_{\text{two-sided sum}}\;=\;\underbrace{2\cos\!\big(\sqrt{K}\,L\,\Delta t\big)}_{M}\;x(t)\qquad\text{exactly,}\qquad K=\omega_0^2 I+\kappa\,\mathcal L,$$

with $x(t)$ all twelve tilts, $L$ a lag in ticks, $\Delta t$ the tick, $\omega_0$ a lone pendulum's frequency, $\kappa$ the springs' stiffness and $\mathcal L$ the sheaf Laplacian. A pair's $2\times2$ block of $K$ is $-\kappa\,n_en_e^\top$ for a spring along $n_e$ and zero for a pair that is not one. So the **time-symmetric fit** regresses the two-sided sum on $x(t)$ (least squares over the training runs), takes $K=\big(\arccos(M/2)/(L\Delta t)\big)^2$ through $M$'s eigenvectors, and ranks each pair by its block's top singular value, at its block's axis. At $L=8$ the springs move the two-sided sum about $64$ times more than they move one tick's step, so the fit is far better conditioned. It runs S1's procedure with this ranking (`s1l_lagged.py`). Expectations: (5) median AUROC 0.99 or more at both levels; (6) exactly the springs kept in at least 8 of 9 layouts at each level; (7) the kept graph within 1.1 times the known springs' graph's excess at each level (median)."""


def s1():
    return [
        md(f"""# S1 · Finding the springs
{TAG}

Every graph so far was handed its springs. The sentinel will not be: a new world comes with bodies and no wiring diagram. Here the graph gets every pair of bodies and has to find which are springs, by asking which pairs' messages pay for themselves."""),
        headers("Part 3, rung 1: S0's learner on S0's world, layouts and runs, now with every pair a candidate edge.",
                PART2 + " S0 closed most of the gap learning left: with the energy cross-fitted over all 20 "
                "training runs, learned edges cost about 1.1 times the true axes' excess.", SENTINEL,
                "Two rankings of all 15 pairs (the closed-form joint fit's block strengths, and gated edges learned "
                "with a penalty on the gates), each keeping its best top k by the learner's own energy, against "
                "the graph given the springs."),
        setup_cell("s1", IMPORTS),
        code('F.ledger("s1")'),
        md(S1_QUESTION, slide=True),
        code('runs = F.with_addendum(F.ensure_results("s1"), F.ensure_results("s1l"))'),
        md("## Which pairs are springs", slide=True),
        code("F.s1_auroc(runs);"),
        code("F.s1_table(runs)"),
        md("## How many to keep", slide=True),
        code("F.s1_keep(runs);"),
        md("## Inspection report", slide=True),
        code(S1_REPORT),
        md(S1_SAYS),
        code("F.log(runs)"),
    ]


S1_REPORT = r"""import numpy as np
qs = F.levels(runs)
qm = qs[0]
rep = []
au = {q: [r["arms"]["closed"]["auroc"] for r in F.rows(runs, q)] for q in qs}
rep.append({"characteristic": "Closed-form ranking, median AUROC (worse level)", "nominal": "≥ 0.99",
            "actual": f"{min(np.median(au[q]) for q in qs):.3f}", "tolerance": "—",
            "status": "in" if min(np.median(au[q]) for q in qs) >= 0.99 else "out"})
ex = sum(r["arms"]["closed"]["exact_graph"] for r in F.rows(runs, qm))
rep.append({"characteristic": "Closed-form ranking keeps exactly the springs (main level)", "nominal": "≥ 8 of 9",
            "actual": f"{ex} of {len(F.rows(runs, qm))}", "tolerance": "—", "status": "in" if ex >= 8 else "out"})
if "gated" in F.s1_rankings(runs):
    worst = min(sum(r["arms"]["gated"]["auroc"] >= r["arms"]["closed"]["auroc"] for r in F.rows(runs, q)) for q in qs)
    rep.append({"characteristic": "Gated AUROC at least the closed-form's (layouts, worse level)", "nominal": "≥ 7 of 9",
                "actual": f"{worst} of {len(F.rows(runs, qm))}", "tolerance": "—", "status": "in" if worst >= 7 else "out"})
rk = float(np.median([r["arms"]["closed"]["ratio_to_known"] for r in F.rows(runs, qm)]))
rep.append({"characteristic": "Kept graph's excess ÷ the known springs' graph's (main, median)", "nominal": "≤ 1.1",
            "actual": f"{rk:.3f}", "tolerance": "—", "status": "in" if rk <= 1.1 else "out"})
if "lagged" in F.s1_rankings(runs):
    la = min(float(np.median([r["arms"]["lagged"]["auroc"] for r in F.rows(runs, q)])) for q in qs)
    rep.append({"characteristic": "Addendum: time-symmetric ranking, median AUROC (worse level)", "nominal": "≥ 0.99",
                "actual": f"{la:.3f}", "tolerance": "—", "status": "in" if la >= 0.99 else "out"})
    le = min(sum(r["arms"]["lagged"]["exact_graph"] for r in F.rows(runs, q)) for q in qs)
    rep.append({"characteristic": "Addendum: keeps exactly the springs (worse level)", "nominal": "≥ 8 of 9",
                "actual": f"{le} of {len(F.rows(runs, qm))}", "tolerance": "—", "status": "in" if le >= 8 else "out"})
    lk = max(float(np.median([r["arms"]["lagged"]["ratio_to_known"] for r in F.rows(runs, q)])) for q in qs)
    rep.append({"characteristic": "Addendum: kept graph ÷ known springs' graph (excess, worse level, median)",
                "nominal": "≤ 1.1", "actual": f"{lk:.3f}", "tolerance": "—", "status": "in" if lk <= 1.1 else "out"})
viz.inspection_report(rep, title="S1 against its registered expectations")"""


S1_SAYS = r"""## What this says

**At the main level the springs are found, by both rankings.** The closed-form fit and the gated edges each put all eight springs above all seven other pairs in every one of the nine layouts (AUROC 1.000), and the learner's own energy kept exactly the eight springs in all nine: keeping one pair more or fewer raises it by 12.5% or more for the gated ranking (0.6% or more for the closed-form one). The graph kept is then the graph told the springs (the same pairs, learned the same way), so its excess is the known springs' exactly. At selection the gated edges' angles sit 0.02° to 0.07° from the springs' axes; the closed-form fit's 1.5° to 6°, which S0's learner then corrects.

**At the quietest level both fail.** The closed-form fit's median AUROC is 0.70 (0.34 to 0.98 across layouts) and the gated edges' 0.79 (0.43 to 1.00). The energy kept exactly the springs in 0 and 2 of 9 layouts; over the nine, the closed-form ranking kept 25 pairs that are not springs and missed 20 springs (gated: 12 and 23). A missed spring is expensive here: the graph told the springs leaves 2.7% to 6.0% excess over the exact filter, and the kept graphs a median 152 times that (closed-form; 98 to 184 across layouts) and 128 times (gated). The energy offers no clear minimum either: one pair more or fewer moves it by about 0.2% (median).

**Why, and the fix.** In the quiet world almost nothing new arrives from tick to tick, so each body's own past already predicts it, and asking tick by tick how one body's next reading depends on another's (Granger's question) has little to work with. The springs are still in the data. The time-symmetric fit, registered as an addendum after the first seed and before it ran, regresses $x(t+L)+x(t-L)$ on $x(t)$: exact in a world of undamped oscillators, and about $L^2=64$ times better conditioned than one tick's step. Run through the same selection it found the springs in all 18 settings: AUROC 1.000, exactly the springs kept in 9 of 9 layouts at each level, the kept graph the known one. Its separation is not marginal: the weakest spring's block is 530 to 840 times the strongest other pair's at the main level, and 1,090 to 1,490 times at the quietest (closed-form: 1.2 to 3.9 times, and 0.1 to 0.85, an overlap). Every spring's block comes out at the springs' common stiffness and every other pair's near zero (the right-hand panel), and its angles sit 0.007° to 0.026° from the springs' axes before any learning, as close as S0's learned edges (0.0099° at the main level). Like listening to a bell's ring over a second instead of a single click, the time-symmetric fit hears each spring's pull over many ticks.

**As registered,** expectation 1 fails at the quietest level (median AUROC 0.70 against 0.99); 2, 3 and 4 hold (exactly the springs in 9 of 9 at the main level; the gated ranking at least as high in 9 and 8 of 9 layouts; the kept graph 1.000 times the known springs' excess). The addendum's three expectations hold (AUROC 1.000 at both levels; 9 of 9 at each level; 1.000 times).

**The limit, up front.** The time-symmetric identity holds for undamped linear oscillators, which is this world. With damping or bending it is no longer exact, and a two-time fit ($x(t+L)$ from $x(t)$ and $x(t-L)$, exact for any linear world of second order) would replace it (`PLAN.md`). The gated edges assume nothing about the world's physics, and find the springs at the main level with angles nearly as good; they fail where the world is quiet.

**For the rest of Part 3,** the time-symmetric fit is how the graph reads structure: S5 and S6 start from it, and S8 adds its pushes as regressors.

## Next

- **S2 · hidden bodies**: S2a (inference through the graph's own filter, running now), then S2b (learning bodies it never senses).

## Log

- **5 and 6 Dec, S1** (about 45 minutes a seed): seeds 0, 1 and 2 ran from three commits (`7d71e56`, `d265287`, `128a3b4`) as Part 3's code grew around them. None changed these arms; the addendum's ranking was added beside them. The graph told the springs, learned in every run, came out bit for bit the same in all 18 settings across those three commits and the addendum's (`86d1486`). Seed 2 was killed once for memory (too many jobs at once) and rerun from its start.
- **6 Dec, S1L** (17 minutes a seed): all three seeds from `86d1486`."""


# --------------------------------------------------------------------------------------------------- S2

S2_QUESTION = r"""## The question

**Until now every body was sensed** and every vertex clamped to its reading. Here one or two of the six bodies go unsensed (drawn per layout). The graph keeps a vertex for each; that vertex's state has to be inferred, tick by tick, from what the sensed vertices predict wrongly.

**The graph is one linear model.** With a linear readout every piece of the graph is linear, so the whole graph is one linear Gaussian state-space model in its own states: the tanks $z$ and the copies' states $x$,

$$\underbrace{\begin{bmatrix} z(t{+}1)\\ x(t{+}1)\end{bmatrix}}_{\xi(t+1)}=\underbrace{\begin{bmatrix} A+B_1R & B_2\\ R & 0\end{bmatrix}}_{\Phi}\begin{bmatrix} z(t)\\ x(t)\end{bmatrix}+\kappa+\underbrace{\begin{bmatrix} B_1\\ I\end{bmatrix}}_{\Gamma}\varepsilon(t{+}1),\qquad \varepsilon\sim\mathcal N\big(0,\sigma^2(t)\,I\big),$$

with $A$ the tanks' recursion, $B_1x$ what the tanks read now (each copy's reading and the first hop's messages $Kx$), $B_2x(t{-}1)$ the second hop's $K^2x$ a tick late, $R$ the shared readout and $\kappa$ its constant. A sensed copy is observed exactly (clamped); a hidden one is not. **The Kalman filter on this model is the graph's own inference**: what it believes about the hidden copies, with the precisions carried from tick to tick.

**One correction made before the run.** While the tanks fill, the graph predicts thousands of times worse than once they are full (that is why every experiment discards a burn). A filter that took those first errors at the later precision credited them to the hidden body and then trusted what it concluded. So the innovations' variance $\sigma^2(t)$ is measured tick by tick on the training runs (`nsp.pgraph_ss.innovations`).

This notebook asks only about **inference**: the graph is learned with every body sensed (S0's learner, a linear readout) and then run with some bodies hidden.

| Predictor of the sensed bodies' next tilts | |
| --- | --- |
| exact filter, the same partial readings | the yardstick |
| exact filter, every body sensed | what hiding costs the best possible predictor |
| the graph, every body sensed | teacher-forced, as in S0 |
| true axes, the graph's own inference | inference alone: readout solved, axes true |
| learned graph, its own inference | the graph S0's learner gives |
| a graph of the sensed bodies alone | the hidden bodies left to the tanks' memory |

**Expectations, registered before the run** (`PLAN.md`), at the main level: (1) with one body hidden the graph's own filter is within 1.25 times the exact partial filter's error (median), with two within 1.5 times; (2) it beats the sensed bodies' own graph in every setting; (3) learned and true axes give filters within 10% of each other (median)."""


def s2():
    return [
        md(f"""# S2a · Bodies the graph cannot sense
{TAG}

The sentinel senses through a narrow band: most of its world is out of view. The first step is inference. Given a graph that knows every body, can it keep track of the ones it no longer senses, through what they do to the ones it does?"""),
        headers("Part 3, rung 2: S0's graph and learner on S0's world, layouts and runs, with one or two bodies unsensed.",
                PART2 + " S0 closed most of learning's gap; S1 found the springs among all pairs.", SENTINEL,
                "The graph written as one linear state-space model, its Kalman filter its own inference; against "
                "the exact filter given the same partial readings, and the sensed bodies' own graph."),
        setup_cell("s2", IMPORTS),
        code('F.ledger("s2")'),
        md(S2_QUESTION, slide=True),
        code('runs = F.ensure_results("s2")'),
        md("## The headline", slide=True),
        code("F.s2_arms(runs);"),
        md("## Inspection report", slide=True),
        code(S2_REPORT),
        md(S2_SAYS),
        code("F.log(runs)"),
    ]


S2_REPORT = r"""import numpy as np
qm = max(F.s2_levels(runs))
rep = []
for h, mark in ((1, 1.25), (2, 1.5)):
    v = float(np.median([r["arms"]["graph_kalman"]["over_exact_partial"] for r in F.s2_rows(runs, qm, h)]))
    rep.append({"characteristic": f"Learned graph's own filter ÷ exact partial filter, {h} hidden (main, median)",
                "nominal": f"≤ {mark}", "actual": f"{v:.3f}", "tolerance": "—", "status": "in" if v <= mark else "out"})
allrows = [r for r in F.rows(runs, qm)]
beat = sum(r["arms"]["graph_kalman"]["sensed"] < r["arms"]["sensed_only"]["sensed"] for r in allrows)
rep.append({"characteristic": "Beats the sensed bodies' own graph (main level, settings)", "nominal": "every one",
            "actual": f"{beat} of {len(allrows)}", "tolerance": "—", "status": "in" if beat == len(allrows) else "out"})
lt = float(np.median([r["arms"]["graph_kalman"]["sensed"] / r["arms"]["perfect_kalman"]["sensed"] for r in allrows]))
rep.append({"characteristic": "Learned ÷ true axes, the graph's own filter (main, median)", "nominal": "within 10%",
            "actual": f"{lt:.3f}", "tolerance": "—", "status": "in" if abs(lt - 1) <= 0.10 else "out"})
viz.inspection_report(rep, title="S2a against its registered expectations")"""

S2_SAYS = r"""## What this says

**Given a graph learned while it could see every body, its own filter tracks the bodies it no longer senses almost as well as the exact filter.** At the main level its predictions of the sensed bodies are 1.011 times the exact partial filter's error with one body hidden (median over the nine layouts; 1.006 to 1.022) and 1.029 times with two (1.017 to 1.147). The learned axes cost nothing here: the same filter with the true axes gives 1.011 and 1.028.

**Remembering is not inferring.** The graph of the sensed bodies alone, which leaves the hidden bodies' pulls to its tanks' memory, sits at 2.6 times the exact partial filter's error at the main level (2.4 to 3.4) and about 7 times at the quietest (5.5 to 9.1). A vertex for the unseen body, its state inferred tick by tick, closes that gap.

**Inference magnifies the model's small errors, more so with two bodies hidden.** With every body sensed the graph's excess over the exact filter is about 0.5% at the main level and 4% at the quietest. Through its own filter with bodies hidden, its excess over the exact partial filter is about twice that with one hidden (median 1.8 times) and five times with two (5.1). At the quietest level that takes two hidden bodies to 1.24 times the exact partial filter's error (1.06 to 1.53). The hidden bodies themselves are estimated less well than the exact filter estimates them: 1.18 times its error with one hidden at the main level and 1.55 times with two (medians), 1.55 and 3.5 times at the quietest.

**As registered,** all four expectations hold: 1.011 against 1.25 and 1.029 against 1.5; the graph beats the sensed bodies' own graph in 18 of 18 settings; learned and true axes give filters 1.000 times apart. The bars were loose: they asked for far less than happened.

**The limit, up front.** This graph was learned with every body sensed, which the sentinel never is. S2b asks the harder question: learning bodies it never senses, through this same filter.

## Next

- **S3 · actuators** (running now), then **S2b** (learning bodies it never senses). S2b now runs after S3: on its first setting it stopped where its learner cannot start (two bodies hidden, every sensed body with a spring to one of them); that case is now recorded instead of raised, and counted as a failure (`PLAN.md`).

## Log

- **5 and 6 Dec, S2a**: all three seeds from the held checkout at `86d1486`, in 58, 29 and 36 minutes."""



# --------------------------------------------------------------------------------------------------- S3

S3_QUESTION = r"""## The question

**The sentinel acts.** Before it chooses actions (S7) it has to know what its actions do. Here two of the six bodies are pushed: a random torque on each, in both tilt directions, drawn afresh every tick and held over it (zero-order hold, so the world stays exact),

$$\underbrace{x(t{+}1)}_{\text{every body's tilts and rates}}=\underbrace{e^{A\,\Delta t}}_{\Phi}\,x(t)+\underbrace{\int_0^{\Delta t}e^{A s}\,ds\;B}_{\Gamma}\,u(t)+w(t),\qquad u(t)\sim\mathcal N(0,\,s_u^2 I),$$

with $B$ placing a unit torque per inertia on each pushed rate and $s_u = 0.05$ rad/s²: about 4% more swing variance on a pushed body, but 60 times the main level's jolts per tick. **The graph knows its commands**: one more channel on the pushed vertices' tanks, clamped like a sense (an efference copy).

**(a) What its pushes do.** Predictors of every body's next tilts in the pushed world, against the exact Kalman filter given the pushes: the exact filter with the pushes as unknown jolts of the same power, the graph reading its commands (S0's learner), the same graph blind to them, and the true axes reading the commands.

**(b) Do pushes help it learn?** The closed-form fit over every pair (S1's ranking) and over the springs alone (S0's start), from the first 1, 2, 4, 8 and 16 training runs, in three conditions that share initial states, jolts and sense noise: *quiet* (no pushes: S0's runs), *jolted* (the pushed world, the pushes unknown: as much extra motion, nothing to read) and *pushed* (the same runs, the pushes read as commands).

**Expectations, registered before the run** (`PLAN.md`), at the main level: (1) not knowing the pushes costs the exact filter at least 50% more error; (2) the graph reading its commands is within 1.1 times the exact filter given them; (3) reading them helps the graph in every setting; (4) from 2 runs up the pushed world's spring-angle error is below the quiet world's; (5) the pushed fit's is at most the jolted fit's."""


def s3():
    return [
        md(f"""# S3 · Pushes: what they do, and whether they teach
{TAG}

The sentinel has an actuator band. Before it can choose what to do, it has to learn what its actions do, and the hope (Noah's, at the start of Part 3) is that acting helps it learn the world as well."""),
        headers("Part 3, rung 3: S0's graph and learner on S0's world and layouts, two bodies pushed at random.",
                PART2 + " S0 closed most of learning's gap; S1 found the springs; S2 tracked bodies it does not sense.",
                SENTINEL, "Commands as one more clamped channel; (a) prediction against the exact filter given the "
                "pushes; (b) closed-form fits from a few runs in a quiet, a jolted and a pushed world."),
        setup_cell("s3", IMPORTS),
        code('F.ledger("s3")'),
        md(S3_QUESTION, slide=True),
        code('runs = F.ensure_results("s3")'),
        md("## (a) What its pushes do", slide=True),
        code("F.s3_arms(runs);"),
        md("## (b) Do pushes help it learn?", slide=True),
        code("F.s3_curve(runs);"),
        md("## Inspection report", slide=True),
        code(S3_REPORT),
        md(S3_SAYS),
        code("F.log(runs)"),
    ]


S3_REPORT = r"""import numpy as np
qm = F.levels(runs)[0]
sel = F.rows(runs, qm)
med = lambda a: float(np.median([r["arms"][a]["over_exact"] for r in sel]))
rep = [{"characteristic": "Not knowing the pushes: exact filter's error ÷ knowing them (main, median)", "nominal": "≥ 1.5",
        "actual": f"{med('exact_unknown'):.2f}", "tolerance": "—", "status": "in" if med("exact_unknown") >= 1.5 else "out"},
       {"characteristic": "The graph reading its commands ÷ exact filter given them (main, median)", "nominal": "≤ 1.1",
        "actual": f"{med('graph_known'):.3f}", "tolerance": "—", "status": "in" if med("graph_known") <= 1.1 else "out"}]
helps = sum(r["arms"]["graph_blind"]["over_exact"] > r["arms"]["graph_known"]["over_exact"] for r in sel)
rep.append({"characteristic": "Reading the commands helps the graph (settings, main)", "nominal": "every one",
            "actual": f"{helps} of {len(sel)}", "tolerance": "—", "status": "in" if helps == len(sel) else "out"})
counts, quiet = F.s3_curve_values(runs, qm, "quiet", "angle_springs_deg")
_, jolted = F.s3_curve_values(runs, qm, "jolted", "angle_springs_deg")
_, pushed = F.s3_curve_values(runs, qm, "pushed", "angle_springs_deg")
below = [m for m, a, b in zip(counts, pushed, quiet) if m >= 2 and np.median(a) < np.median(b)]
rep.append({"characteristic": "Closed-form fit: pushed world's spring-angle error below the quiet world's (run counts ≥ 2)",
            "nominal": "every count", "actual": f"{len(below)} of {sum(m >= 2 for m in counts)}", "tolerance": "—",
            "status": "in" if len(below) == sum(m >= 2 for m in counts) else "out"})
atmost = [m for m, a, b in zip(counts, pushed, jolted) if np.median(a) <= np.median(b)]
rep.append({"characteristic": "Closed-form fit: pushes read, spring-angle error at most the jolted fit's (run counts)",
            "nominal": "every count", "actual": f"{len(atmost)} of {len(counts)}", "tolerance": "—",
            "status": "in" if len(atmost) == len(counts) else "out"})
viz.inspection_report(rep, title="S3 against its registered expectations")"""

S3_SAYS = r"""## What this says

**Reading its own commands, the graph predicts a pushed world almost as well as the exact filter given the pushes.** At the main level its error is 1.020 times the exact filter's (median over the nine layouts; 1.012 to 1.024). The same graph at the true axes gives 1.019, so the 2% belongs to the architecture, not to learning (in S0's quiet world both were within 0.7%). Not knowing the pushes costs the exact filter 2.2 times its error (2.17 to 2.32). The graph blind to its commands sits at 3.2 times (3.16 to 3.40), worse than the exact filter that treats the pushes as noise.

**At the quietest level the architecture strains.** There the graph reading its commands is at 1.22 times the exact filter's error (1.17 to 1.27), and the true axes give 1.22 as well; in S0's quiet world both were at 1.04. Relative to the jolts the pushes carry ten times more variance here than at the main level, and the exact filter's own error is small, so whatever the tanks miss of how a push travels shows up large. That reading of the cause is mine and untested. The blind graph is at 9.4 times and the exact filter without the pushes at 5.3. This level was not part of the registered expectations, but S7 plans in this world at both levels, and its first expectation (within 1.01 times LQG's cost) will show whether a 22% prediction excess matters for control. A controller's cost is second order in its model's errors, so it may not.

**Pushes help it find which pairs are springs, through the motion they add.** S1 found that the tick-by-tick closed-form fit fails at the quietest level because almost nothing new arrives from one tick to the next. A push is something new every tick, like tapping one bell of a strung set and listening for which others ring next. At the main level the fit put exactly the springs on top in 4 of 9 layouts from 2 quiet runs, and in 9 of 9 from 2 pushed runs; quiet runs needed 4. At the quietest level the quiet world never showed them (0 of 9 at every count up to 16 runs, AUROC about 0.7), while 2 pushed runs found them in 9 of 9. Reading the pushes adds nothing to this. The jolted runs, with the same motion and nothing to read, do as well: 9 of 9 from 2 runs at both levels, with no consistent difference from 1 run. The fit only needs to hear that the taps came, not to know when.

**Reading its commands keeps learning as sharp as in the quiet world; ignoring them blurs it.** On the pushed runs, S0's learner reading its commands ends with the springs 0.0125° off at the main level (median; S0's quiet world 0.0099°) and 0.0063° at the quietest (S0 0.0063°). Blind to them it ends at 0.042° at both levels, three to seven times worse: pushes it cannot explain are noise in its energy.

**The closed-form fit's angles cannot see what expectations 4 and 5 asked about.** Its spring-angle error stops falling after about 4 runs: at the main level, quiet runs give 0.35°, 0.29° and 0.39° at 4, 8 and 16 runs. Each layout also keeps its own error across conditions: at 16 runs one layout sits at 0.65° quiet and 0.61° pushed, another at 0.11° and 0.08°. That is a floor set by the fit and the layout, and neither more runs nor pushes move it much. Pushed runs sit below quiet ones at 4, 8 and 16 runs (by 0.03° to 0.05°; at 16 runs in 7 of 9 layouts), but not at 2 (0.595° against 0.582°). Against the jolted runs they are lower at 1, 4 and 8 runs and higher at 2 and 16. Reading the pushes even widens the every-pair fit's angle errors on the springs (2.3° against the jolted fit's 1.5° at 16 runs, main level), for a reason I have not looked into. None of this limits the graph: S0's learner takes the angles from this floor to 0.01°. And the rest of Part 3 reads structure with the time-symmetric fit, whose angles start at 0.007° to 0.026° (S1). S7d asks whether pushes help that fit, one run at a time.

**As registered,** three of the five expectations hold:

| # | Expectation | Result |
| --- | --- | --- |
| 1 | Not knowing the pushes costs the exact filter at least 1.5 times its error | holds: 2.22 times |
| 2 | The graph reading its commands is within 1.1 times the exact filter given them | holds: 1.020 times |
| 3 | Reading its commands helps the graph in every setting | holds: 9 of 9 |
| 4 | From 2 runs up, the closed-form fit's angle error is lower in the pushed world than in the quiet one | fails at 2 runs (0.595° against 0.582°); holds at 4, 8 and 16 |
| 5 | Reading the pushes keeps that error at or below the jolted fit's at every run count | fails at 2 and 16 runs; holds at 1, 4 and 8 |

I registered 4 and 5 on the closed-form fit's angles. That fit's floor of its own, about 0.3°, is larger than the differences pushes make, so it was the wrong instrument. The ranking, which pushes clearly help, was not registered.

**For the sentinel,** its own pushes are always known to it, so the comparison that matters is pushed against quiet. With the tick-by-tick fit, acting finds the world's structure from fewer runs. Reading its commands keeps its predictions and its learned springs as good as in a quiet world. The pushes here are random; S7 and S7d ask what chosen pushes do.

## Next

- **S2b** (learning bodies it never senses: running now), then S4a, S4b, S5, S6, S7a, S7b, S7, S7d, S8, S9b and S9c.

## Log

- **6 Dec, S3**: all three seeds from the held checkout at `86d1486`, in 35, 31 and 29 minutes."""


# --------------------------------------------------------------------------------------------------- S2b

S2B_QUESTION = r"""## The question

**S2a learned the graph with every body sensed and only then hid some.** Here the hidden bodies are never sensed, in training or in test. The graph keeps a vertex for each (the springs are known, as in S0 and S2a) and must learn its edges and its readout from the sensed bodies alone. Learning goes through inference:

| Step | What it does |
| --- | --- |
| start | the sensed bodies' own graph, fitted in closed form, gives the sensed springs' starting angles; a spring from a hidden body pulls its sensed end along the spring's axis, so the largest direction of that end's unexplained motion is that spring's starting angle |
| readout | one readout serves every body, so it is solved where the data are complete: on the bodies whose every spring leads to a sensed body, through one hop |
| angles | every edge's angle moves to lower what the graph predicts wrongly of what it senses, with the hidden bodies inferred tick by tick by its own filter |
| complete | the graph's own smoother fills in the hidden bodies on every training run; on the runs so completed the two-hop graph is fitted and learned as S0 learns |

The angles' objective is the sensed copies' one-step error through the graph's own filter,

$$\mathcal E_{\text{sensed}}(\theta)=\frac{1}{|\text{rows}|}\sum_{r}\sum_{t>\text{burn}}\big\lVert \underbrace{y_{S}^{(r)}(t)}_{\text{sensed readings}}-\underbrace{C_S\,\hat\xi^{(r)}(t\mid t-1;\theta)}_{\text{the filter's prediction of them}}\big\rVert^2,$$

with $\hat\xi(t\mid t-1)$ the filter's prediction of every state (tanks and copies, sensed and hidden) from the sensed readings before $t$ and $C_S$ picking the sensed copies. L-BFGS lowers it with the filter's gains held fixed; the gains and the readout are recomputed between rounds.

**Two designs that failed first** (a test on seed 5, which no stage uses; `PLAN.md`): imputation EM (the smoother fills in, a closed-form refit, in turn) drifted further off from a start 80° off; and the sensed bodies' own readout could not be lent to the whole graph (missing the hidden pull, it had inflated its message weights eightfold).

**Expectations, registered before the run** (`PLAN.md`), at the main level: (1) with one body never sensed the learned graph's own filter is within 1.5 times the exact partial filter's error (median), with two within 2 times; (2) with one never sensed, the hidden body's springs end within 2° of their axes; (3) with one never sensed, it costs at most 1.3 times what the graph learned with every body sensed costs.

**Where the learner cannot start** (registered as it ran, 6 Dec): the readout needs one sensed body whose every spring leads to a sensed body. With two hidden that fails at 2 of the 9 layouts (seed 0's first two, counted from the layouts alone), so the learner is not run there, and expectation 1 counts those layouts as failures; the median over the layouts where it ran is shown beside."""


def s2b():
    return [
        md(f"""# S2b · Learning bodies it never senses
{TAG}

S2a showed the graph can track bodies it no longer senses, given a graph learned while it could see them all. The sentinel never gets that: what lies beyond its band has to be learned from what lies within it."""),
        headers("Part 3, rung 2b: S0's graph on S2a's world, layouts, runs and hidden bodies; the hidden bodies never sensed.",
                PART2 + " S2a: the graph's own Kalman filter tracks hidden bodies.", SENTINEL,
                "Learning through inference: the readout where the data are complete, the angles through the graph's "
                "own filter, then the runs completed by its own smoother and learned as S0 learns."),
        setup_cell("s2b", IMPORTS),
        code('F.ledger("s2b")'),
        md(S2B_QUESTION, slide=True),
        code('runs = F.ensure_results("s2b")'),
        md("## The headline", slide=True),
        code("F.s2b_arms(runs);"),
        md("## How the hidden springs are found", slide=True),
        code("F.s2b_angles(runs);"),
        md("## Where learning stops", slide=True),
        code("F.s2b_stops(runs);"),
        md("## Inspection report", slide=True),
        code(S2B_REPORT),
        md(S2B_SAYS),
        code("F.log(runs)"),
    ]


S2B_REPORT = r"""import numpy as np
qm = max(F.s2_levels(runs))
rep = []
for h, mark in ((1, 1.5), (2, 2.0)):
    # a layout where the learner cannot start (no complete body) counts as a failure: an infinite ratio (PLAN.md)
    vals = [r["arms"]["through_filter"]["over_exact_partial"] if "through_filter" in r["arms"] else float("inf")
            for r in F.s2_rows(runs, qm, h)]
    ran = [x for x in vals if np.isfinite(x)]
    v = float(np.median(vals))
    note = (f" (not run at {len(vals) - len(ran)} of {len(vals)}, counted as failures; median where it ran: "
            f"{np.median(ran):.3f})") if len(ran) < len(vals) else ""
    rep.append({"characteristic": f"Learned never sensing them ÷ exact partial filter, {h} hidden (main, median)",
                "nominal": f"≤ {mark}", "actual": f"{v:.3f}{note}", "tolerance": "—",
                "status": "in" if v <= mark else "out"})
ran1 = [r for r in F.s2_rows(runs, qm, 1) if "through_filter" in r["arms"]]
ang = float(np.median([np.median(r["arms"]["through_filter"]["history"][-1]["hidden_springs_deg"]) for r in ran1]))
rep.append({"characteristic": "Hidden body's springs, median angle error (main, one hidden)", "nominal": "≤ 2°",
            "actual": f"{ang:.3g}°", "tolerance": "—", "status": "in" if ang <= 2 else "out"})
rat = float(np.median([r["arms"]["through_filter"]["sensed"] / r["arms"]["privileged"]["sensed"] for r in ran1]))
rep.append({"characteristic": "Never sensed ÷ learned with every body sensed (main, one hidden, median)", "nominal": "≤ 1.3",
            "actual": f"{rat:.3f}", "tolerance": "—", "status": "in" if rat <= 1.3 else "out"})
# reported, not graded (after the run): how many settings the learner left near the lowest objective at this level
for h in (1, 2):
    st = [x for row, x in F.learner_stops(runs, qm) if len(row["hidden"]) == h]
    rep.append({"characteristic": f"Stopped within 10% of the lowest objective at this level, {h} hidden (main; "
                "reported)", "nominal": "—", "actual": f"{sum(x <= 0.10 for x in st)} of {len(st)} where it ran",
                "tolerance": "—", "status": None})
viz.inspection_report(rep, title="S2b against its registered expectations")"""

S2B_SAYS = r"""## What this says

**Learning through its own filter, the graph either finds a body it never senses or it does not, with little between.** With one body never sensed, at the main level, 5 of 9 layouts end with the graph's own filter at 1.010 to 1.024 times the exact partial filter's error. That is as good as S2a's graph, which was learned while it sensed every body (1.008 to 1.022 in the same layouts), and the hidden body's springs end 0.003° to 0.017° off. The other 4 end at 2.7 to 3.1 times, the hidden springs 42° to 69° off. The quietest level splits the same way (4 of 9 at 1.08 to 1.12 times, 5 at 3.9 to 7.9). With two never sensed, the learner could start in 7 of 9 layouts and found both bodies in 1 of them, at each level.

**The registered medians pass by one layout.** A median of nine is the fifth best. Five layouts succeeded, so expectations 1 to 3 hold for one body never sensed, each at its worst success; one more failure and all three would have failed. I registered medians, and a split this sharp is better registered as a count.

| # | Expectation (main level) | Result |
| --- | --- | --- |
| 1 | One never sensed: within 1.5 times the exact partial filter's error (median) | holds: 1.024; 4 of 9 layouts end at 2.7 to 3.1 |
| 1 | Two never sensed: within 2 times (median; where it cannot start counts as a failure) | fails: 2.72 (2.70 over the 7 where it ran) |
| 2 | One never sensed: the hidden body's springs within 2° (median) | holds: 0.017°; 4 of 9 end 42° to 69° off |
| 3 | One never sensed: at most 1.3 times the error of S2a's graph | holds: 1.009; 4 of 9 at 2.7 to 3.1 |

**The objective is right; the search stops short of it.** The angles learn from the sensed bodies' one-step error through the graph's own filter, with the readout and the filter's gains recomputed at the angles. After the run I evaluated that objective at the springs' true axes in every setting (`experiments/s2b_objective_check.py`; it reproduces every setting's recorded start to four digits). There it is 1.13 to 1.18 sense-noise variances at the main level (1.04 to 1.08 at the quietest). All 11 settings that succeeded stopped at their true axes' value, within 0.1% (one at 2.4%). All 21 that failed stopped 17% to 52% above it. So the lowest valley is at the true axes, and the failing searches settled in higher ones. Picture a ball let go on a hillside with several hollows: it rolls into whichever one its first slope leads to, however deep the others are.

**Where it starts does not tell where it ends.** S2b's start (the sensed bodies' own graph fitted in closed form, then the largest direction of each sensed end's unexplained motion) is far off everywhere: in every setting some spring starts 38° to 89° off, sensed springs included. Successes start no closer than failures. One success began with its three hidden springs 32° to 40° off, one failure with its four 3° to 50° off. The objective at the start does not separate them either (successes 19% to 35% above the true axes' value, failures 18% to 140%). One pattern, from few layouts: when the hidden body has four springs, only one sensed body has every spring leading to a sensed body, so the readout is solved on that body's two tilts alone. Both such layouts failed at both levels (4 settings); with two or more such bodies, 9 of 14 one-hidden settings succeeded.

**A round is not a descent.** Each round moves the angles with the filter's gains held fixed, then recomputes the gains, and the recomputed objective can rise. In one failing layout the sensed springs went from 4°–12° off after the first round to 41°–78° by the sixth, and the objective then rose through the last six rounds (1.62 to 1.70 sense-noise variances). In the main level's one success with two never sensed, the objective climbed to more than four times the true axes' value before falling to it.

**For the sentinel.** S6 and S8 learn through the filter in this same way, but they start from the completed time-symmetric fit (S5's reading), whose angles should start near the true axes, not from S2b's start. S6 runs these same settings, so it will show whether a better start is enough; S8 runs after it. S6's expectation 3 compares it with S2b's graph, and S2b's failures would flatter S6 in their layouts. So, registered before S6 runs, its report also gives the same ratio against S2a's graph, and how many settings each learner left within 10% of the lowest objective at its level (both reported, not graded). If S6's learner stops short too, the objective can choose the cure without knowing the truth: learn from several starts and keep the one whose objective ends lowest. In S2b no failure ended within 17% of where the successes did.

## Next

- **S4a** (a new layout, the readout carried over: running now), then S4b, S5, S6, S7a, S7b, S7, S7d, S8, S9b and S9c.

## Log

- **6 Dec, S2b**: all three seeds from the held checkout at `2b6d8d8`. Seed 0 in 22 minutes, seed 1 in 60, seed 2 in 38 and 37 across two of the queue's two-hour chunks (the three settings finished in the first were kept; the one it cut off was rerun).
- **6 Dec, after the run**: `experiments/s2b_objective_check.py` evaluated the objective at S2b's start and at the true axes in every setting, from the commit that adds it."""


# --------------------------------------------------------------------------------------------------- S4

S4_QUESTION = r"""## The question

**One readout serves every body,** and it holds what is the same everywhere in this world: how a pendulum swings and how a spring pulls. A new layout changes only where the bodies hang and which pairs are springs. So a graph that has learned one layout should need little data for the next.

Each of the seed's three layouts is a target once; its source is the seed's next layout, learned from all 20 of its training runs as S0 learns. From the target's first $n$ training runs ($n$ = 1, 2, 4, 8, 16; the springs given):

| Learner | What it learns from the $n$ runs |
| --- | --- |
| from scratch | everything: S0's learner on the $n$ runs alone (the closed-form start, Adam on the energy cross-fitted over as many parts as divide $n$; with one run, the closed-form start with a linear readout) |
| transfer | only the angles: the source's readout and tanks held fixed, the angles from the closed-form start, then L-BFGS on the vertices' energy over all $n$ runs (nothing is solved on them, so none is held out) |

The data each needs: the fewest runs at which its excess is within 1.25 times what learning from scratch reaches with all 20. The sentinel's test asks that a new layout take at most a third of the data learning from scratch takes.

**Expectations, registered before the run** (`PLAN.md`), over the nine layouts at the main level: (1) carried over, the readout comes within reach with at most a third of the runs learning from scratch needs (median); (2) with 4 runs, the carried readout beats learning from scratch in at least 7 of 9 layouts; (3) with 16 runs, the carried readout's excess is within 1.25 times what learning from scratch reaches with all 20 (median).

**How (1) is counted** (as S8's test counts it, written before either ran): scratch with all 20 runs is within reach by definition, so a scratch curve that has not reached by 16 runs needs more than 16 and at most 20, and the ratio is then a range; a carried readout that has not reached by 16 runs counts as a failure."""


def s4():
    return [
        md(f"""# S4a · A new layout: does the graph reuse what it knows?
{TAG}

The sentinel will meet worlds it has not seen. Most of what it knows should carry over: the bodies and springs are the same kinds, only their arrangement is new."""),
        headers("Part 3, rung 4a: S0's graph and learner on S0's world and layouts, each layout learned from a few runs.",
                PART2 + " S0 closed most of learning's gap; S1 found the springs; S2 handled hidden bodies; S3, pushes.",
                SENTINEL, "The source layout's readout carried to a new layout, against learning the new layout from "
                "scratch, as the target's runs grow from 1 to 16."),
        setup_cell("s4", IMPORTS),
        code('F.ledger("s4")'),
        md(S4_QUESTION, slide=True),
        code('runs = F.ensure_results("s4")'),
        md("## Data against error", slide=True),
        code('F.s4_curve(runs, ["scratch", "transfer"], "A new layout: transfer against learning from scratch");'),
        md("## Layout by layout", slide=True),
        code("F.s4_table(runs)"),
        md("## What the carried readout is worth (after the run)", slide=True),
        code("F.s4_worth(runs);"),
        md("## Inspection report", slide=True),
        code(S4_REPORT),
        md(S4_SAYS),
        code("F.log(runs)"),
    ]


S4_SAYS = r"""## What this says

**Carried over, the readout makes a new layout's first runs count.** With one run of the new layout, the graph with the source's readout predicts at 2.3% over the exact filter, where learning from scratch is at 122% (main level, median over nine layouts). With two runs it is 1.1% against 7.8%, with four 0.96% against 2.7%, with eight 0.80% against 1.3%. Then the two meet: with sixteen runs scratch is a little ahead (0.61% against 0.73%), and with all twenty it is at 0.66%. The carried readout also finds the springs faster: 0.034° off with two runs where scratch is 0.079° off, and 0.018° against 0.027° with four. From eight runs the angles are the same (0.024° and 0.013° at sixteen). The quietest level repeats the pattern with a smaller lead (with one run 15% against 379%, with four 5.6% against 8.1%, and scratch ahead at sixteen, 4.8% against 5.4%).

**It is a head start of a few runs, not a faster pace.** After the run I asked how many of the new layout's runs the carried readout is worth: how many runs learning from scratch needs to match it (`F.match_runs`, the figure above). At the main level, scratch needs 4.0 runs to match the carried readout's first run, 10.2 to match its first two, 9.6 its first four and 13.4 its first eight (medians). The lead is roughly constant, 3 to 8 runs, whatever the count. The reason is what each learner has left to learn. The readout is the same in every layout, and the carried one was learned from twenty of the source's runs; learning it from scratch takes the new layout's runs. The angles belong to the new layout, and both learners learn them from the same runs at about the same rate once they have eight or so. So carrying the readout saves exactly the runs the readout would have needed: a fixed amount, not a share. A runner given a head start leads by the same distance all the way, so the lead is a large share of a short race and a small share of a long one.

**So the registered test, which asks for a share, fails.** It asks the carried readout to come within reach (1.25 times what scratch reaches with all twenty runs) with at most a third of the runs scratch needs.

| # | Expectation (main level) | Result |
| --- | --- | --- |
| 1 | The carried readout needs at most a third of the runs scratch needs to come within reach (median) | fails: 0.50; in 4 of 9 layouts it is not within reach by 16 runs |
| 2 | With 4 runs, the carried readout beats scratch in at least 7 of 9 layouts | holds: 8 of 9 (the ninth a tie: 1.2893% against 1.2868%) |
| 3 | With 16 runs, the carried readout's excess is within 1.25 times scratch's with all twenty (median) | holds: 1.15 |

Expectation 1 is decided where the two curves have levelled off. The reach line sits at 0.46% to 1.34% depending on the layout, inside the band where every learned graph ends after eight runs (with sixteen runs scratch is at 0.38% to 1.22%, the carried readout at 0.24% to 1.10%). Whether a layout's carried readout gets under its line is close to chance. Even scratch's own median is no lower with twenty runs than with sixteen (0.66% against 0.61%). Measured where the curves are still steep, the carried readout is worth 4.0 times its runs with one run and 5.1 times with two, but 2.4 times with four and 1.7 with eight. At the quietest level it is worth 3.0, 2.8, 1.7 and 1.1 times.

**Learning on from the carried readout does not lower where it ends.** The carried readout is held fixed, so one might expect it to stop at its own floor. An inspection after the run (`experiments/s4_finetune_check.py`, on seed 0's three main-level layouts; it reproduces the saved transfer at all fifteen points) learned the readout on from the carried one: a ridge pulls it toward the carried readout rather than toward zero, its strength cross-fitted over the new layout's runs. Against the frozen readout it did better at 4 of the 12 points from two runs on (one of them by 0.002%), worse at 3, and the same at 5, where the cross-fit kept the carried readout as it was. With sixteen runs it ended at 0.605%, 0.647% and 0.687%, against 0.727%, 0.571% and 0.687% frozen. Where the learned graphs end at this level is set by what limits all of them, not by whose readout it is: chiefly the angles' precision, since at the main level a hundredth of a degree moves the excess by tens of percent (in S0, angles 0.025° off cost 1.53 times the true axes' excess and 0.0099° off 1.09 times), and the readouts' own noise.

**For the sentinel.** S8's transfer test (its criterion 3) has expectation 1's form: the runs each learner needs to come within 1.25 times the scratch graph's excess on all twenty, at most a third. By S4a it will be decided where the curves have levelled off, and so close to chance. A form that matches what a carried readout does is what it is worth at S8's smallest count of runs (two): at least three times, meaning scratch needs at least six runs to match it. S4a's main level would pass that (10.2 runs for two) and its quietest would not (5.5). Noah chose this form on 6 Dec, before S8 ran. It adjusts S8's test to match these data rather than passing the test as first described, and S8's report keeps the registered form beside the graded one (`PLAN.md`, Changes).

## Next

- **S4b** (choosing among stored kinds: running now), then S5, S6, S7a, S7b, S7, S7d, S8, S9b and S9c.

## Log

- **6 Dec, S4a**: all three seeds from the held checkout at `86d1486`. Seed 0 in 41 minutes. Seed 1 in 49, across two of the queue's two-hour chunks (the five settings finished in the first were kept). Seed 2 in 52, slowed by the check below running beside it.
- **6 Dec, after the run**: `experiments/s4_finetune_check.py` on seed 0's three main-level layouts. The measure of what the carried readout is worth (`F.match_runs`, `F.s4_worth`) was defined after the run, on seeds 0 and 1."""


S4_REPORT = r"""import numpy as np
exp = runs[0]["dir"].parent.name
total = int(runs[0]["meta"]["config"][exp]["train_runs"])
rep = []
for q in F.levels(runs):
    lvl, main = F.level_name(runs, q), F.level_name(runs, q) == "main"
    tag = "main" if main else "quietest; reported"
    rs_ = F.rows(runs, q)
    # (1) the sentinel's test (3): runs carried ÷ runs from scratch; scratch that has not reached by 16 runs needs
    # more than 16 and at most all 20, so the ratio is then a range (as S8's test grades it)
    b = F.need_ratios(rs_, "transfer", total)
    mlo, mhi = float(np.median([x for x, _ in b])), float(np.median([y for _, y in b]))
    late = sum(not F.runs_need(t, "scratch", total)[1] for t in rs_)
    st = ("in" if mhi <= 1 / 3 else ("out" if mlo > 1 / 3 else None)) if main else None
    shown = f"{mhi:.3f}" if mlo == mhi else f"between {mlo:.3f} and {mhi:.3f}"
    never = sum(np.isinf(y) for _, y in b)
    rep.append({"characteristic": f"(1) Runs the carried readout needs ÷ scratch's, to come within reach ({tag}, median)",
                "nominal": "≤ 1/3" if main else "—",
                "actual": f"{shown} ({len(b)} layouts; carried not within reach by 16 runs in {never}, counted as "
                          f"failures; scratch only after 16 in {late})",
                "tolerance": "—", "status": st})
    at = lambda t, m, arm: next(c[arm]["over_exact"] for c in t["curve"] if c["runs"] == m)
    wins = sum(at(t, 4, "transfer") < at(t, 4, "scratch") for t in rs_)
    rep.append({"characteristic": f"(2) With 4 runs, carried beats scratch ({tag})", "nominal": "≥ 7 of 9" if main else "—",
                "actual": f"{wins} of {len(rs_)}", "tolerance": "—",
                "status": ("in" if wins >= 7 else "out") if main else None})
    r16 = float(np.median([(at(t, 16, "transfer") - 1) / (t["scratch_all"] - 1) for t in rs_]))
    rep.append({"characteristic": f"(3) With 16 runs, carried excess ÷ scratch's with all {total} ({tag}, median)",
                "nominal": "≤ 1.25" if main else "—", "actual": f"{r16:.3f}", "tolerance": "—",
                "status": ("in" if r16 <= 1.25 else "out") if main else None})
    # after the run, not graded: the runs scratch needs to match the carried readout with 1, 2 and 4 runs
    worth = []
    for m in (1, 2, 4):
        v = [x if exact else np.inf for x, exact in (F.match_runs(t, "transfer", m) for t in rs_)]
        worth.append(f"{m}: {float(np.median(v)):.1f}" if np.isfinite(np.median(v)) else f"{m}: > {total}")
    rep.append({"characteristic": f"Runs scratch needs to match the carried readout with 1 · 2 · 4 runs ({lvl}, median; "
                                  "after the run)", "nominal": "—", "actual": " · ".join(worth), "tolerance": "—",
                "status": None})
viz.inspection_report(rep, title="S4a against its registered expectations (main level graded)")"""


S4B_QUESTION = r"""## The question

**Until now every body was the same pendulum and every spring the same spring.** Here a layout mixes two kinds of body (lone frequencies 2.0 and 2.6 rad/s, three bodies of each) and two stiffnesses of spring ($\kappa$ and $2\kappa$, half the springs each), drawn per body and per spring. The graph has met both kinds before, on another mixed layout (the home, the seed's next layout) where every body's kind and every spring's stiffness were known. There it learned one readout per kind of body, both solved together from all 20 of the home's runs. A readout learned in a world of one kind alone did not carry: a smoke test found such readouts many times worse than learning from scratch even when told every kind (`PLAN.md`). In the new mixed layout each vertex chooses among the stored readouts with a gate and each edge scales its messages:

$$\hat x_v(t{+}1)=\sum_{k}\underbrace{\pi_{vk}}_{\text{softmax}(a_v)_k}\,R_k^{\top} f_v(t),\qquad s_e=4^{\tanh u_e},$$

with $\hat x_v(t{+}1)$ vertex $v$'s prediction of its next reading, $f_v(t)$ its features (its tank, fed its reading and the edges' messages, each message scaled by its edge's $s_e$), $R_k$ the stored readout of kind $k$, $\pi_{vk}$ the weight vertex $v$'s gate puts on kind $k$ (from its free numbers $a_v$), and $s_e$ edge $e$'s scale (from its free number $u_e$, kept between a quarter and four; a spring of stiffness $\kappa$ wants $s_e=1$ and one of $2\kappa$ wants $s_e=2$). Every graph uses the home's tank, tuned to the home's runs, which hold both kinds.

| Learner, from the mixed layout's first $n$ runs | |
| --- | --- |
| gated | the stored readouts held fixed; the angles, the gates and the scales by L-BFGS on the vertices' energy, then each vertex held to the kind its gate chose (a choice, not a blend) while the angles and scales settle |
| stored kinds, told which | each body's true kind and each spring's true scale; only the angles learned: the best the stored kinds allow |
| from scratch | S0's learner, one readout for every body |

**Expectations, registered before the run** (`PLAN.md`), over the nine layouts at the main level: (1) with 4 runs or more, the gates name every body's kind in at least 8 of 9 layouts; (2) with 4 runs, the gated graph is within 1.25 times the stored readouts told every kind (median); (3) with 4 runs, the gated graph beats learning from scratch (median). Excess here means error variance over the exact filter's, as in S4a."""


def s4b():
    return [
        md(f"""# S4b · Choosing among stored kinds
{TAG}

Transfer that copies everything fails as soon as the new world is not quite the old one. Selective transfer reuses each piece where it fits: here, which stored kind each body is, and how stiff each spring is."""),
        headers("Part 3, rung 4b: S0's graph on S0's layouts, with bodies and springs of two kinds each.",
                PART2 + " S4a: a carried readout is a head start of a few runs.", SENTINEL,
                "A gate per vertex among stored readouts and a scale per edge, learned from a few runs, against the "
                "same readouts told the kinds and against learning from scratch."),
        setup_cell("s4b", IMPORTS),
        code('F.ledger("s4b")'),
        md(S4B_QUESTION, slide=True),
        code('runs = F.ensure_results("s4b")'),
        md("## Data against error", slide=True),
        code('F.s4_curve(runs, ["scratch", "gated", "oracle"], "Mixed kinds: gating stored readouts");'),
        md("## Layout by layout", slide=True),
        code("F.s4b_table(runs)"),
        md("## Inspection report", slide=True),
        code(S4B_REPORT),
        md(S4B_SAYS),
        code("F.log(runs)"),
    ]


S4B_SAYS = r"""## What this says

**Choosing among stored kinds works, and choosing costs nothing over being told.** In all nine layouts every body's largest gate names its kind, from the new layout's first run on. The springs' scales come out within 0.1% of their stiffness ratios (median; the worst layout 0.2%, with one run). From two runs on, the gated graph predicts as well as the same stored readouts told every kind and every stiffness: 7.8% against 7.7% over the exact filter with two runs, 6.4% against 6.5% with four, 6.2% against 6.2% with sixteen (main level, medians). Learning from scratch with one readout for every body sits at 400% to 550% and barely moves with more runs. One readout cannot serve two kinds of pendulum, and one weight on the messages cannot serve two stiffnesses of spring. Think of a librarian who can tell from a book's first page which shelf it belongs on: the shelving is quick and sure once there are shelves to choose from.

| # | Expectation (main level) | Result |
| --- | --- | --- |
| 1 | With 4 runs or more, every body's kind named in at least 8 of 9 layouts | holds: 9 of 9 at 4, 8 and 16 runs (and at 1 and 2) |
| 2 | With 4 runs, the gated graph within 1.25 times the stored kinds told every kind (median) | holds: 1.017 |
| 3 | With 4 runs, the gated graph beats learning from scratch (median) | holds: 0.016 times its excess, lower in 9 of 9 |

**The shelves set the limit, and it is high.** Told every kind, the stored readouts end 2.9% to 14.9% over the exact filter with sixteen runs (median 6.2%), where S4a's one-kind graph with a carried readout ends at 0.73%. After the run, `experiments/s4b_floor_check.py` (seed 0's three layouts) learned the kinds' readouts on the new layout itself, from all twenty of its runs, with every kind known, as S4b learns them on the home:

| Layout | In place, the home's tank | In place, its own tank | S4b: carried, told the kinds, 16 runs |
| --- | --- | --- | --- |
| 0 · 0 | 3.52% | 3.55% | 5.20% |
| 0 · 1 | 5.00% | 5.03% | 12.28% |
| 0 · 2 | 4.98% | 5.10% | 7.44% |

So the floor has two parts. Learning in place, this graph ends at 3.5% to 5.0% in a mixed world, five to eight times the 0.66% it reaches from twenty runs in a world of one kind (S4a's scratch, median); the tank's tuning moves that by at most 0.12%. Carrying the readouts from the home multiplies it by 1.5 to 2.5. What holds the graph back in a mixed world is not settled here. Each kind's readout is linear (S4b's graphs keep the nonlinear block off) and is solved on three bodies' rows, half of what one shared readout has; and two kinds and two stiffnesses spread the world's modes more widely for the same three ringing modes. The registered expectations compared the gated graph with the stored kinds and with scratch, so they did not ask this.

**For the sentinel.** S8's world has one kind of body and one stiffness of spring, so this floor does not reach it. For later worlds, S4b shows that choosing among stored kinds is cheap and reliable (every kind named from one run), and that the stored kinds, not the choosing, decide how well the graph can do. A world of many kinds would want them learned better than here: in place, from more bodies, or with richer readouts.

## Next

- **S5** (from scratch: running now), then S6, S7a, S7b, S7, S7d, S8, S9b and S9c.

## Log

- **6 Dec, S4b**: all three seeds from the held checkout at `86d1486`. Seed 0 in 25 minutes, seed 1 in 22, seed 2 in 14 and 19 across two of the queue's two-hour chunks (the setting finished in the first was kept).
- **6 Dec, after the run**: `experiments/s4b_floor_check.py` on seed 0's three layouts, about five and a half minutes per in-place learning, run beside S5."""


S4B_REPORT = r"""import numpy as np
rs_ = F.rows(runs)
at = lambda t, m: next(c for c in t["curve"] if c["runs"] == m)
ex = lambda t, m, arm: at(t, m)[arm]["over_exact"] - 1
rep = []
# (1) with 4 runs or more, every body's kind named in at least 8 of 9 layouts: at each of 4, 8 and 16 runs
counts = {m: sum(at(t, m)["gated"]["kinds_right"] == len(t["body_kind"]) for t in rs_) for m in (4, 8, 16)}
rep.append({"characteristic": "(1) Every body's kind named by its largest gate, with 4 · 8 · 16 runs",
            "nominal": "≥ 8 of 9 at each", "actual": " · ".join(f"{v} of {len(rs_)}" for v in counts.values()),
            "tolerance": "—", "status": "in" if min(counts.values()) >= 8 else "out"})
r2 = float(np.median([ex(t, 4, "gated") / ex(t, 4, "oracle") for t in rs_]))
rep.append({"characteristic": "(2) With 4 runs, gated excess ÷ the stored kinds told every kind (median)",
            "nominal": "≤ 1.25", "actual": f"{r2:.3f}", "tolerance": "—", "status": "in" if r2 <= 1.25 else "out"})
r3 = float(np.median([ex(t, 4, "gated") / ex(t, 4, "scratch") for t in rs_]))
w3 = sum(ex(t, 4, "gated") < ex(t, 4, "scratch") for t in rs_)
rep.append({"characteristic": "(3) With 4 runs, gated excess ÷ scratch's (median)", "nominal": "< 1",
            "actual": f"{r3:.3f} (gated lower in {w3} of {len(rs_)})", "tolerance": "—",
            "status": "in" if r3 < 1 else "out"})
# reported: the springs' scales, and the kinds with fewer runs
se = float(np.median([at(t, 4)["gated"]["scale_error"] for t in rs_]))
rep.append({"characteristic": "Springs' scales with 4 runs: median relative error (median over layouts; reported)",
            "nominal": "—", "actual": f"{100 * se:.1f}%", "tolerance": "—", "status": None})
few = {m: sum(at(t, m)["gated"]["kinds_right"] == len(t["body_kind"]) for t in rs_) for m in (1, 2)}
rep.append({"characteristic": "Every kind named with 1 · 2 runs (reported)", "nominal": "—",
            "actual": " · ".join(f"{v} of {len(rs_)}" for v in few.values()), "tolerance": "—", "status": None})
viz.inspection_report(rep, title="S4b against its registered expectations")"""


# --------------------------------------------------------------------------------------------------- S5

S5_QUESTION = r"""## The question

**What the graph is given:** the twelve tilt channels, in an order drawn per layout. Not which two channels are one body, not which direction of the world each reads, not which bodies are joined. It has a pool of eight slots, each a vertex of the usual kind (two directions, the family's readout): more than it needs.

**One fit says it all.** The start is S1's addendum's time-symmetric fit of every channel at once, which gives the stiffness $K$ between channels, $x(t+L)+x(t-L)=2\cos\!\big(\sqrt{K}\,L\,\Delta t\big)\,x(t)$. Three readings of $K$'s shape, with $C=K-\lambda_{\min}(K)\,I$ (the lone pendulum's own pull taken off):

$$\underbrace{\min_{v\,\in\,\{\pm1\}^{12},\ \sum v=0}\ \lVert C\,v\rVert}_{\text{directions: a shift of every body alike stretches no spring}}\qquad
\underbrace{\min_{\text{pairings}}\ \sum_{\text{body pairs }(u,w)}\sigma_2\big(C_{uw}\big)^{2}}_{\text{bodies: a spring's pull is one }2\times2\text{ block of rank one}}\qquad
\underbrace{\sigma_1\big(C_{uw}\big)}_{\text{springs: rank the pairs}}$$

with $v$ a split of the channels into two halves of six (the two directions, $+1$ and $-1$), $C_{uw}$ the $2\times2$ block between bodies $u$ and $w$ once the channels are paired, and $\sigma_1\ge\sigma_2$ its singular values. Paired the wrong way, a slot's two channels mix two bodies' pulls and the blocks are no longer rank one: like matching the left and right gloves of six pairs by how they fit together.

**Then as before.** Each body's channels fill one slot (two idle), S1's selection keeps the top $k$ pairs with $k$ chosen by the learner's energy, and among pairings scored within a factor 10 of the best (at most 3) the energy chooses too. The graph on the slots and pairs kept is learned as S0 learns, and compared with the same graph told the bodies and the springs.

**Expectations, registered before the run** (`PLAN.md`): (1) the two directions read right in all nine layouts at both levels; (2) the channels paired into the bodies right in at least 8 of 9 layouts at each level; (3) exactly the springs kept in at least 8 of 9 at each level; (4) the learned graph's excess within 1.1 times that of the graph told the bodies and springs, at each level (median)."""


def s5():
    return [
        md(f"""# S5 · From scratch
{TAG}

Until now the graph was told which readings are which body. A new world will not say. Here it gets twelve unlabelled channels and a pool of vertices, and has to work out the world's two directions, which channels are one body, and which bodies are joined, before learning anything."""),
        headers("Part 3, rung 5: S0's world, layouts and runs, the channels unlabelled.",
                PART2 + " S1's addendum: the time-symmetric fit reads every spring from twenty runs.", SENTINEL,
                "One time-symmetric fit over the unlabelled channels: the split that stretches no spring gives the "
                "directions, rank-one blocks give the bodies, the blocks between slots the springs; then S1's "
                "selection and S0's learner, against the graph told everything."),
        setup_cell("s5", IMPORTS),
        code('F.ledger("s5")'),
        md(S5_QUESTION, slide=True),
        code('runs = F.ensure_results("s5")'),
        md("## How clearly the world was read", slide=True),
        code("F.s5_margins(runs);"),
        code("F.s5_table(runs)"),
        md("## Inspection report", slide=True),
        code(S5_REPORT),
        md(S5_SAYS),
        code("F.log(runs)"),
    ]


S5_SAYS = r"""## What this says

**Told nothing, the graph read the world exactly, and so learned exactly what it learns when told.** In all nine layouts at both levels, one time-symmetric fit over the twelve unlabelled channels found the world's two directions, paired the channels into the six bodies and kept exactly the eight springs. With the structure read right, the graph it learns is the graph told the bodies and springs, its slots in another order: the same learner from the same start, so the two end at the same excess, within $3\times10^{-7}$ of each other (relative). Expectation 4 is therefore decided by the first three. It could fail only through a misreading, and there was none.

| # | Expectation | Result |
| --- | --- | --- |
| 1 | The two directions read right in all nine layouts, at both levels | holds: 9 of 9 at each |
| 2 | The channels paired into the bodies right in at least 8 of 9 layouts, at each level | holds: 9 of 9 at each |
| 3 | Exactly the springs kept in at least 8 of 9 layouts, at each level | holds: 9 of 9 at each |
| 4 | The learned graph's excess within 1.1 times that of the graph told the bodies and springs (median), at each level | holds: 1.000 at each |

**By how much.** How far the right reading stood from the next one, over the nine layouts:

| | Main level | Quietest |
| --- | --- | --- |
| Directions: the next split's residual $\lVert C\,v\rVert$ ÷ the right split's | 101 to 362 (median 188) | 264 to 491 (376) |
| Bodies: the next pairing's score ÷ the right pairing's | 5 to 1,445 (108) | 54 to 6,577 (625) |
| Springs: every spring ranked above every other pair (AUROC) | 1.000 in 9 of 9 | 1.000 in 9 of 9 |
| Springs: the learner's energy at the next-best count of pairs, above its value at eight | 13% to 18% (16%) | 12% to 23% (20%) |

One layout came close on the bodies: seed 2's second, at the main level, where the next pairing scored only 5 times the right one. That put two pairings within the factor of 10 that hands the choice to the learner's energy, and the energy chose right (the other pairing's energy 12% higher). Everywhere else one pairing stood alone. Back to the gloves of the question: in one drawer a glove nearly fitted the wrong partner, and trying both on settled it.

**The quieter world is the clearer one to read.** Its margins are twice as wide for the directions and six times for the bodies (medians). The two-sided sum $x(t+L)+x(t-L)=2\cos\!\big(\sqrt{K}\,L\,\Delta t\big)\,x(t)$ is exact for an undamped world left to itself. What it cannot explain is the random kicks between $t-L$ and $t+L$, and the quietest level's kicks have a tenth of the main level's variance. S1's addendum found the same for the springs alone (the weakest spring's block 530 to 840 times the strongest other pair's at the main level, 1,090 to 1,490 times at the quietest). Prediction runs the other way: told everything, the graph leaves 0.71% over the exact filter at the main level and 4.4% at the quietest (medians), the pattern S0 found.

**What it assumes.** Each reading leans on something this world grants:

- the directions, that every body is the same pendulum, so taking the lone pendulum's pull off ($C=K-\lambda_{\min}(K)\,I$) leaves only the springs, which a shift of every body alike does not stretch;
- the bodies, that a spring pulls along one axis, so its $2\times2$ block between two bodies has rank one;
- the springs, that the world is linear and undamped, so the two-sided sum is exact.

S4b's world of two kinds of body would break the first, since the bodies' own pulls differ. Springs that pulled alike in every direction would take away the second's footing, every block then of rank two. Friction bends the third: S9a measured by how much, and S9c runs the sentinel with it. The fit read from all twenty training runs; how few would do was not asked here. None of this counts against S5, which asked about this world. It marks where the reading would need replacing.

**For the sentinel.** S8 reads its new world from scratch as S6 does: one body never sensed, the others' tilts in an order drawn per layout. With every body sensed, S5 shows that the reading is decisive and that not being told then costs nothing. The failures seen so far came with a body hidden. Before S8 ran, its reading was checked on twelve layouts of other seeds and failed in two, once on the bodies' pairing and once on the directions (`PLAN.md`, Changes, 6 Dec). S6 measures that reading on its own.

## Next

- **S6** (from scratch through a narrow band: running now), then S7a, S7b, S7, S7d, S8, S9b and S9c.

## Log

- **6 Dec, S5**: all three seeds from the held checkout at `86d1486`. Seed 0 in 51 minutes (beside S4b's floor check), seed 1 in 27, seed 2 in 23 and 4 across two of the queue's two-hour chunks (the five settings finished in the first were kept)."""


S5_REPORT = r"""import numpy as np
rep = []
for q in F.levels(runs):
    sel, lvl = F.rows(runs, q), F.level_name(runs, q)
    n = len(sel)
    d = sum(r["directions"]["right"] for r in sel)
    rep.append({"characteristic": f"The two directions read right ({lvl})", "nominal": f"{n} of {n}",
                "actual": f"{d} of {n}", "tolerance": "—", "status": "in" if d == n else "out"})
    b = sum(r["pairing"]["right"] for r in sel)
    rep.append({"characteristic": f"The channels paired into the bodies right ({lvl})", "nominal": f"≥ {8 * n / 9:.0f} of {n}",
                "actual": f"{b} of {n}", "tolerance": "—", "status": "in" if b >= 8 * n / 9 else "out"})
    e = sum(r["springs_found"]["exact_graph"] for r in sel)
    rep.append({"characteristic": f"Exactly the springs kept ({lvl})", "nominal": f"≥ {8 * n / 9:.0f} of {n}",
                "actual": f"{e} of {n}", "tolerance": "—", "status": "in" if e >= 8 * n / 9 else "out"})
    rk = float(np.median([r["ratio_to_known"] for r in sel]))
    rep.append({"characteristic": f"Learned graph's excess ÷ the graph told everything ({lvl}, median)", "nominal": "≤ 1.1",
                "actual": f"{rk:.3f}", "tolerance": "—", "status": "in" if rk <= 1.1 else "out"})
viz.inspection_report(rep, title="S5 against its registered expectations")"""


# --------------------------------------------------------------------------------------------------- S6

S6_QUESTION = r"""## The question

**What the graph is given:** the sensed bodies' tilts as channels, in an order drawn per layout. Not which two channels are one body, not how many bodies it does not sense, not which are joined. One or two bodies are hidden (S2a's, the same draws), and the pool has idle slots it can recruit as hidden vertices.

**Counting what it cannot see.** Over the whole world the time-symmetric fit is exact. Split into the sensed tilts $x_s$ and the hidden ones $x_h$, its sensed rows read

$$x_s(t+L)+x_s(t-L)\;=\;M_{ss}\,x_s(t)\;+\;\underbrace{M_{sh}\,x_h(t)}_{\text{the hidden bodies' pull}}.$$

Fitting the sensed channels alone absorbs the part of $x_h$ that the sensed tilts predict, $B\,x_s(t)$; what is left over is $M_{sh}\big(x_h(t)-B\,x_s(t)\big)$ plus noise, a signal with **two directions per hidden body** (its two tilts). The residual's singular values above twice the noise's (the median of the smaller half) count the hidden directions; half of them, rounded up, are the bodies to recruit. Like hearing a second voice in a room by what the first voice's echo cannot explain.

**Completing the readings.** The residual's leading directions $c(t)$ are the hidden body's motion seen through an unknown linear map. Completing $x_h(t)=A\,c(t)+B\,x_s(t)$, the fit over the completed channels must give a **symmetric** stiffness, since a spring pulls both its ends alike (Newton's third law). Choosing $A$ and $B$ so that it does (least squares from 6 starts) fixes the hidden body's tilts up to a turn of its frame, and the motions that stretch no spring (every body shifted alike) fix the turn.

**Reading the structure** as S5 reads it, on the completed stiffness: the world's two directions, the sensed channels paired into bodies, the pairs ranked by their blocks, and the learner's energy choosing how many to keep. **Learning** as S2b learns, from that structure and its angles: the readout where the data are complete, then the angles through the graph's own filter.

| Predictor of the sensed bodies' next tilts | What it is told |
| --- | --- |
| exact partial filter | everything: the true model (the yardstick) |
| black box: subspace identification | nothing: canonical variate analysis of the sensed channels (Larimore 1990), its order the canonical correlations above 0.6, its own steady Kalman filter |
| the sensed bodies' own graph | nothing: its structure read the same way, no hidden vertices |
| from scratch | nothing: counted, completed, read and learned through its filter |
| told the structure (S2b) | the bodies, the hidden body's place and the springs |

With two hidden bodies the completion leaves their four channels mixed by an unknown rotation of four dimensions. Separating them is not written, so the graph from scratch is built only when the count says one; with two, the count and the black box are reported.

**Expectations, registered before the run** (`PLAN.md`): (1) the number hidden is read right in at least 8 of 9 layouts at the main level, for one and for two; (2) with one hidden at the main level, the directions, the sensed bodies and the springs (the hidden body's included) are all read exactly in at least 8 of 9; (3) with one hidden at the main level, the graph from scratch predicts within 1.5 times the exact partial filter's error (median), and within 1.25 times the excess of the graph told the structure (median of the per-layout ratios); (4) it beats the sensed bodies' own graph in every layout at the main level."""


def s6():
    return [
        md(f"""# S6 · From scratch, through a narrow band
{TAG}

The sentinel will not sense everything it has to model. Here it gets some bodies' readings, in no particular order, and nothing else: not which channels are one body, not how many bodies it cannot see, not which are joined. It has to count what it cannot see, place it, and learn it."""),
        headers("Part 3, rung 6: S2a's hidden bodies, read from scratch.",
                PART2 + " S5 asked the same with every body sensed; S2b learned a body it never senses, told the "
                "structure.", SENTINEL,
                "Count the hidden bodies from what the sensed channels' fit cannot explain; complete the readings so "
                "that the stiffness is symmetric; read the structure as S5 does; learn through the filter as S2b "
                "does. Against the exact filter, a black box and the graph told the structure."),
        setup_cell("s6", IMPORTS),
        code('F.ledger("s6")'),
        md(S6_QUESTION, slide=True),
        code('runs = F.ensure_results("s6")\nruns_s2b = F.ensure_results("s2b")'),
        md("## Counting what it cannot see", slide=True),
        code("F.s6_count(runs);"),
        md("## Predicting through the band", slide=True),
        code("F.s6_arms(runs, runs_s2b);"),
        code("F.s6_table(runs, runs_s2b)"),
        md("## Where learning stops", slide=True),
        code('F.s2b_stops(runs, arm="scratch");'),
        md("## Inspection report", slide=True),
        code(S6_REPORT),
        md(S6_SAYS),
        code("F.log(runs)"),
    ]


S6_SAYS = r"""## What this says

**Through a narrow band, the graph from scratch predicts as well as the graph told the structure, wherever the band shows it what it is missing.** With one body hidden, the count, the completion and S5's reading found the structure exactly in 8 of 9 layouts at the main level (9 of 9 at the quietest). Learning through the filter then took the graph to 1.016 times the exact partial filter's error (median), 1.6% over it. The graph told the structure (S2b) left 2.4%, a black box 81%. Two of the four expectations hold. The misses have one cause: the count sees a hidden body only through its springs' pull on the bodies the graph senses, and it needs two directions of pull per hidden body, one per tilt.

| # | Expectation | Result |
| --- | --- | --- |
| 1 | The number hidden read right in at least 8 of 9 layouts at the main level, for one and for two | fails: 9 of 9 for one, 7 of 9 for two |
| 2 | One hidden, main level: the directions, the sensed bodies and the springs all read exactly in at least 8 of 9 | holds: 8 of 9 |
| 3 | One hidden, main level: within 1.5 times the exact partial filter's error (median), and within 1.25 times the excess of the graph told the structure (median of the per-layout ratios) | holds: 1.016, and 0.975 |
| 4 | One hidden, main level: it beats the sensed bodies' own graph in every layout | fails: 8 of 9 |

**What the band cannot show.** Each spring pulls along one axis, so each spring from a hidden body to a sensed one adds one direction to the hidden tilts' pull on the sensed tilts, and springs along nearly the same axis add little. A hidden body needs two directions to be counted and completed; two hidden bodies need three for the count to say two (half the directions, rounded up). The pull's directions, read after the run off the true stiffness (the singular values of its block from the hidden tilts to the sensed ones, relative to the largest), show each miss:

| Layout | Hidden | Springs leaving the hidden set | Their pull's directions | What the count saw, over the noise | What followed |
| --- | --- | --- | --- | --- | --- |
| seed 1's second | body 0 | two, at 45° and 58° | 1 and 0.11 | 8.8, then 1.6 | one body (right), but its second tilt not recovered. At the main level the springs came out wrong (seven pairs kept, five of them springs) and it predicted at 280% over the exact filter, the sensed bodies' own graph at 174%: expectation 4's miss |
| seed 1's third | bodies 0 and 1 | three | 1, 0.71, 0.03 | 9.3, 5.1, then 1.07 | one body: expectation 1's first miss |
| seed 2's first | bodies 1 and 5 | three | 1, 0.68, 0.09 | 9.9, 6.4, then 1.33 | one body: its second |

Elsewhere the needed direction stood well clear of the count's threshold (twice the noise): the second at 3.3 to 7.6 times the noise with one hidden, the third at 3.2 to 6.2 with two (main level). Directions of noise alone never passed 1.15. Picture someone behind a curtain holding ropes tied to people you can see. You feel each step they take along a rope, but if both ropes run nearly the same way (45° and 58°), a step across them reaches no one. The band does carry that body: told its springs, S2b predicted that layout at 2.4%. What the band carries too faintly is the structure.

**Given a right reading, learning ends where it should.** With one body hidden and its springs read right (17 settings, both levels), learning through the filter started within 1.7 times the lowest objective any setting reached at its level in 15, and all 15 ended within 2% of it. Starting from the completed fit is what S2b lacked: told the structure, its learner ended that close in 5 of 9 at the main level, and in the other four the graph from scratch left a fortieth of its excess or less (ratios 0.003 to 0.023). In the four layouts where both learners ended near the floor, the ratios are 0.98, 0.99, 1.03 and 2.2. Two settings started far above it, at 18 and 29 times. One came down to the floor. The other (seed 1's first layout, quietest level) swung between rounds and stopped at the round limit, 5.2 times above and 406% over the exact filter. At the main level the one setting that stopped above is expectation 4's miss, its springs wrong before learning began.

| One hidden: excess over the exact partial filter, median of nine | Main level | Quietest |
| --- | --- | --- |
| black box: subspace identification | 81% | 313% |
| the sensed bodies' own graph | 174% | 647% |
| **from scratch** | **1.6%** | **10.2%** |
| told the structure (S2b) | 2.4% | 288% |
| S2a's graph, every body sensed in training (reported) | 1.1% | 8.1% |

Against S2a's graph, which saw every body in training, the graph from scratch leaves 1.85 times its excess at the main level and 1.23 times at the quietest (medians of the per-layout ratios): near, not level. The black box fits a linear model of the sensed channels at the order the data support (24 or 25; the world's own is 24), so it could represent the world exactly; from twenty runs it lands at 81%. Assuming pendulums joined by springs, with one more body to recruit, turns the same runs into 1.6%. The same assumption without the recruit does worse than the black box (174%). With two hidden nothing here does well: the black box at 151%, the graph told the structure at 170% (medians), and the graph from scratch is not built for two.

**What it assumes.** S5's three (one kind of pendulum, springs that pull along one axis, no friction), and two more: one hidden body, since completing two bodies' channels is not written, and a hidden body whose springs to the sensed bodies point at least two ways.

**For the sentinel.** S8 reads as S6 does, at the main level with one body hidden and the pushes as regressors. Two things carry over. Its hidden body is drawn among the bodies not pushed, so whether that body's springs point two ways is left to the layout; where they do not, S8 will misread as S6 did. And S8's learner stays as registered, without several starts. S2b's entry proposed them in case S6's learner also stopped short. At the main level it stopped short only where the springs were already wrong, and learning turns springs but cannot add or remove one; its one stop from a right reading came at the quietest level, from a start 18 times above the floor. Several starts would multiply S8's learning for a failure seen once, at a level S8 does not run (`PLAN.md`, Changes, 7 Dec). Noah can reverse this before S8 runs.

## Next

- **S7a** (does the model run like the world: running now), then S7b, S7, S7d, S8, S9b and S9c.

## Log

- **7 Dec, S6**: all three seeds from the held checkout at `86d1486`. Seed 0 in 46 minutes (restarted from its first setting when the container restarted at midnight), seed 1 in 62, seed 2 in 48 across two of the queue's two-hour chunks (its first setting, finished in the first chunk, was kept)."""


S6_REPORT = r"""import numpy as np
qm = F.row_levels(runs)[0]
rep = []
for h in (1, 2):
    pairs = F.s6_pairs(runs, runs_s2b, qm, h)
    n, right = len(pairs), sum(bool(row["arms"]["count"]["right"]) for row, _ in pairs)
    rep.append({"characteristic": f"Number hidden read right, {h} hidden (main)", "nominal": f"≥ {8 * n / 9:.0f} of {n}",
                "actual": f"{right} of {n}", "tolerance": "—", "status": "in" if right >= 8 * n / 9 else "out"})
pairs = F.s6_pairs(runs, runs_s2b, qm, 1)
n = len(pairs)
sc = [row["arms"].get("scratch") or row["arms"].get("scratch_structure") or {} for row, _ in pairs]
exact = sum(bool(x.get("directions_right") and x.get("bodies_right") and x.get("exact_graph")) for x in sc)
rep.append({"characteristic": "Directions, sensed bodies and springs all read exactly, one hidden (main)",
            "nominal": f"≥ {8 * n / 9:.0f} of {n}", "actual": f"{exact} of {n}", "tolerance": "—",
            "status": "in" if exact >= 8 * n / 9 else "out"})
ran = [(row, told) for row, told in pairs if "scratch" in row["arms"]]
ov = float(np.median([row["arms"]["scratch"]["over_exact_partial"] for row, _ in ran])) if ran else float("nan")
rep.append({"characteristic": "From scratch ÷ the exact partial filter, one hidden (main, median)", "nominal": "≤ 1.5",
            "actual": f"{ov:.3f} (built in {len(ran)} of {n})", "tolerance": "—",
            "status": "in" if ran and len(ran) == n and ov <= 1.5 else "out"})
ratio = [F.s6_excess(row, told, "scratch") / F.s6_excess(row, told, "told") for row, told in ran
         if F.s6_excess(row, told, "told")]
med = float(np.median(ratio)) if ratio else float("nan")
rep.append({"characteristic": "From scratch ÷ told the structure (S2b), excess, one hidden (main, median)",
            "nominal": "≤ 1.25", "actual": f"{med:.3f} ({len(ratio)} layouts)", "tolerance": "—",
            "status": "in" if ratio and med <= 1.25 else "out"})
# Reported beside it, not graded (registered after S2b ran, before S6 did; PLAN.md): S2b's learner stopped short in
# some layouts, where the ratio above flatters S6, so the same ratio against S2a's graph (learned with every body
# sensed), and how often each learner stopped near the lowest objective at this level.
priv = [F.s6_excess(row, told, "scratch") / (told["arms"]["privileged"]["over_exact_partial"] - 1) for row, told in ran
        if told is not None and told["arms"]["privileged"]["over_exact_partial"] > 1]
rep.append({"characteristic": "From scratch ÷ S2a's graph (every body sensed in training), excess, one hidden "
            "(main, median; reported)", "nominal": "—", "tolerance": "—", "status": None,
            "actual": f"{np.median(priv):.3f} ({len(priv)} layouts)" if priv else "—"})
for name, rr, arm in (("from scratch", runs, "scratch"), ("S2b, told the structure", runs_s2b, "through_filter")):
    st = [x for row, x in F.learner_stops(rr, qm, arm) if len(row["hidden"]) == 1]
    rep.append({"characteristic": f"Learning through the filter ({name}) stopped within 10% of the lowest objective "
                "at this level, one hidden (main; reported)", "nominal": "—", "tolerance": "—", "status": None,
                "actual": f"{sum(x <= 0.10 for x in st)} of {len(st)}"})
beats = sum(row["arms"]["scratch"]["sensed"] < row["arms"]["sensed_only"]["sensed"] for row, _ in ran)
rep.append({"characteristic": "From scratch beats the sensed bodies' own graph, one hidden (main)",
            "nominal": f"{n} of {n}", "actual": f"{beats} of {n}", "tolerance": "—", "status": "in" if beats == n else "out"})
viz.inspection_report(rep, title="S6 against its registered expectations")"""


# --------------------------------------------------------------------------------------------------- S7a

S7A_QUESTION = r"""## The question

**Does the model run like the world?** S7 plans by rolling the graph's model forward, so first the graph is tested as a sampler, as G2 tested G1's graph, now with G4's design learned as S0 learns.

**One step.** The graph's prediction $\hat y$ is the mean of a Gaussian whose covariance $\Sigma$ is its own one-step error covariance on the training runs (all twelve tilts jointly). Its score is the negative log-likelihood of the next reading $y$, per tilt,

$$\text{NLL}\;=\;\frac{1}{2\cdot 12}\Big(\underbrace{(y-\hat y)^{\top}\Sigma^{-1}(y-\hat y)}_{\text{surprise}}\;+\;\underbrace{\log\det\big(2\pi\,\Sigma\big)}_{\text{spread}}\Big),$$

against the exact Kalman filter's predictive distribution (the excess, in nats per tilt), and how often the reading falls in the central 90% interval: a model can be accurate and still claim too much or too little certainty.

**Free running.** From the end of the burn the graph runs on its own: its prediction plus noise becomes the next reading. The noise sits at the senses (a draw from $\Sigma$), or mostly in its vertices' reservoirs (Gaussian noise on every reservoir unit, scaled so that, teacher-forced, it adds the same variance). Its runs are compared with the real test runs: the variance ratio, the root-mean-square gap between their log spectra (decades, up to 0.1 cycles per tick), and how strongly each spring's two ends move together. The true model run from the exact filter's state sets the floor: its distance from the real runs is sampling noise. Like judging a forger by whether the copy's brushstrokes have the original's rhythm, not by any one stroke.

| Sampler | Model | Noise |
| --- | --- | --- |
| the true model | the world's own | its jolts and sense noise |
| Part 1 | Part 1's best readout, in closed loop | at the senses |
| the graph | G4's design, learned as S0 learns | at the senses, or in its reservoirs |
| its vertices alone | no edges | at the senses |

**Expectations, registered before the run** (`PLAN.md`): (1) one step ahead, the graph's excess NLL over the exact filter's is at most G2's (+0.005 nats per tilt at the main level, +0.009 at the quietest; median); (2) running free with noise at the senses, its spectrum is at most 1.5 times as far from the real runs' as the true model's own runs are (median), at both levels; (3) with the noise in its reservoirs, the spectrum's distance is within 1.2 times that with noise at the senses (median)."""


def s7a():
    return [
        md(f"""# S7a · The graph as a sampler
{TAG}

Before the sentinel plans by running its model forward, the model has to run like the world: right on average one step ahead, honest about its uncertainty, and with the world's rhythms when left to run on its own."""),
        headers("Part 3, rung 7a: S0's world and learner, the graph run as a generator.",
                PART2 + " G2 tested G1's graph this way: within 0.005 nats per tilt of the exact filter at the main "
                "level.", SENTINEL,
                "The graph's one-step predictive distribution against the exact filter's; its free runs, with noise "
                "at the senses or in its reservoirs, against the real runs and the true model's own."),
        setup_cell("s7a", IMPORTS),
        code('F.ledger("s7a")'),
        md(S7A_QUESTION, slide=True),
        code('runs = F.ensure_results("s7a")'),
        md("## One step, and running free", slide=True),
        code("F.s7a_samplers(runs);"),
        code("F.s7a_table(runs)"),
        md("## Inspection report", slide=True),
        code(S7A_REPORT),
        md(S7A_SAYS),
        code("F.log(runs)"),
    ]


S7A_SAYS = r"""## What this says

**The graph runs like the world.** One step ahead, its predictive distribution is within a thousandth of a nat per tilt of the exact filter's, and its 90% intervals hold 90% of the readings. Left to run on its own with its noise at the senses, its runs have the world's rhythms to within sampling noise. Moving the noise into its reservoirs leaves its runs about one and a half times as far from the world's rhythms as the true model's own runs, more than was registered. Expectations 1 and 2 hold at both levels; 3 fails at both.

| # | Expectation | Result |
| --- | --- | --- |
| 1 | One step ahead, the graph's excess NLL over the exact filter's at most G2's: 0.005 nats per tilt at the main level, 0.009 at the quietest (median) | holds: 0.0008 and 0.0013 |
| 2 | Running free with noise at the senses, its spectrum at most 1.5 times as far from the real runs' as the true model's own runs (median), at both levels | holds: 0.63 and 0.99 |
| 3 | With the noise in its reservoirs, the spectrum's distance within 1.2 times that with noise at the senses (median) | fails: 2.33 and 1.53 |

**By how much.** Medians over the nine layouts, main level (quietest in brackets):

| Sampler | Excess NLL one step ahead (nats per tilt) | In the central 90% | Spectrum gap, running free (decades) | Springs' ends moving together: error |
| --- | --- | --- | --- | --- |
| the true model (one step: the exact filter) | 0 | 90.0% (90.1%) | 0.017 (0.015) | 0.003 (0.001) |
| Part 1's best readout | 0.0008 (0.0014) | 90.0% (90.0%) | 0.020 (0.017) | 0.004 (0.001) |
| the graph, noise at the senses | 0.0008 (0.0013) | 90.0% (90.0%) | 0.011 (0.015) | 0.004 (0.001) |
| the graph, noise in its reservoirs | as above | as above | 0.025 (0.022) | 0.005 (0.002) |
| its vertices alone | 0.107 (0.134) | 90.0% (89.7%) | 0.044 (0.039) | 0.103 (0.109) |

One step ahead the graph passes G2's test six times over at the main level, and it is level with Part 1's best readout: as one-step samplers the two are the same. Every sampler here knows how sure to be, the vertices alone included, since each one's covariance is its own error's. What the vertices alone lack is accuracy (0.107 nats per tilt) and, running free, the springs: their two ends do not move together (an error of 0.10, against 0.003 to 0.005 for every sampler with edges).

**The floor is noisy.** At the main level the graph's runs with noise at the senses landed closer to the real runs than the true model's own runs did: 0.63 of its gap, and closer in 7 of 9 layouts. The true model's gap is the floor only on average over its noise, and with ten runs per layout it scatters. Per layout the graph's ratio to it runs from 0.48 to 1.5 at the main level and from 0.38 to 1.68 at the quietest. Expectation 2's bar of 1.5 has room for that scatter. Expectation 3's (1.2 times the gap with noise at the senses) has less, and at the main level the low gap of the runs with noise at the senses swells its ratio. Measured instead against the true model's own runs, expectation 2's yardstick, the runs with noise in the reservoirs sit at 1.48 and 1.51 times their gap (ratios of medians): at expectation 2's bar, not under expectation 3's. That is a reading made after the run; as registered, expectation 3 fails.

**Why the reservoirs cost more: a guess, not tested.** The world's noise enters only its velocities, and its own dynamics carry it to the senses. The reservoir noise enters every unit of every vertex's tanks. It is scaled so that, one step ahead, it adds the share of the variance the senses' own noise leaves (11% at the main level, 5% at the quietest), and the tanks' ringing shapes it on its way out. Variance can be matched that way, but where the noise goes in sets the spectrum's shape. G2 met the same with G1's graph: noise in its reservoirs put its runs 2.32 and 1.04 times as far off as the true model's own. Here it is 1.48 and 1.51: better at the main level, worse at the quietest.

**For the sentinel.** S7 plans with the graph's model by the backward Riccati recursion. Its plans roll the model forward without noise, so where the noise sits does not enter them. What S7a gives S7 is the model itself: one step ahead as good as the exact filter's to a thousandth of a nat, and run on its own, the world's rhythms and its springs' co-movement within sampling noise. Expectation 3 matters for a sentinel that imagines its futures by sampling, with noise inside its own dynamics, which Part 3 does not build. If one is built, its noise belongs at the senses until its placement has a study of its own.

## Next

- **S7b** (the graph rolled forward 64 ticks, and sixteen steps ahead where the world bends: running now), then S7, S7d, S8, S9b and S9c.

## Log

- **7 Dec, S7a**: all three seeds from the held checkout at `86d1486`, 13 minutes each (801, 753 and 774 s), in one of the queue's two-hour chunks."""


S7A_REPORT = r"""import numpy as np
rep = []
for q in F.levels(runs):
    sel, lvl = F.rows(runs, q), F.level_name(runs, q)
    ex = float(np.median([r["one_step"]["graph"]["excess_nll"] for r in sel]))
    rep.append({"characteristic": f"One step: the graph's excess NLL over the exact filter's ({lvl}, median)",
                "nominal": f"≤ {F.G2_EXCESS[lvl]} (G2's)", "actual": f"{ex:.4f}", "tolerance": "—",
                "status": "in" if ex <= F.G2_EXCESS[lvl] else "out"})
    fr = lambda m, sel=sel: float(np.median([r["free_run"][m]["spectrum_distance"] for r in sel]))
    ratio = fr("graph_sense") / fr("true_model")
    rep.append({"characteristic": f"Running free, noise at the senses: spectrum gap ÷ the true model's ({lvl}, medians)",
                "nominal": "≤ 1.5", "actual": f"{ratio:.3f}", "tolerance": "—", "status": "in" if ratio <= 1.5 else "out"})
    ratio = fr("graph_reservoir") / fr("graph_sense")
    rep.append({"characteristic": f"Noise in the reservoirs ÷ at the senses: spectrum gap ({lvl}, medians)",
                "nominal": "≤ 1.2", "actual": f"{ratio:.3f}", "tolerance": "—", "status": "in" if ratio <= 1.2 else "out"})
viz.inspection_report(rep, title="S7a against its registered expectations")"""


# --------------------------------------------------------------------------------------------------- S7b

S7B_QUESTION = r"""## The question

**How far ahead does the model hold?** S7 plans to an episode's end, hundreds of ticks, by rolling the graph's model forward.

**(a) Rolled forward.** On S0's world the graph, learned as S0 learns, is teacher-forced up to a tick of a test run (one every 32 ticks after the burn), then rolled forward: each prediction becomes the next reading, with no noise. Its error $h$ ticks ahead on the clean tilts,

$$\underbrace{\mathbb E\,\big\lVert x(t+h)-\hat x(t+h\mid t)\big\rVert^{2}}_{\text{rolled forward from }t}\quad\Big/\quad\underbrace{\mathbb E\,\big\lVert x(t+h)-\hat x_{\text{exact}}(t+h\mid t)\big\rVert^{2}}_{\text{the true model from the exact filter's state}},$$

and the same for the graph's **direct** readout for $h$ ticks ahead: a readout solved for $x(t+h)$ from the same features at $t$, as R2 did. Rolling forward reuses one model $h$ times, so its errors can compound; a direct readout learns each horizon separately, so it needs data for each.

**(b) Where the world bends.** On N1's world of large swings (0.1, 0.3 and 0.5 rod lengths; at 0.5 the pendulums swing about 30°), perfect edges in G4's design (the true spring pull through two hops) are read $h$ ticks ahead by a readout that is linear, or linear by default (G4's: its nonlinear block's ridge chosen on held-out runs, shut when the data do not pay for it). N1's trained networks gained on a linear readout more the further ahead they looked (0.60 to 0.72 times its error 16 steps ahead). Does the default readout?

**Expectations, registered before the run** (`PLAN.md`): (1) (a) at the main level, rolled forward 64 ticks the graph predicts within 1.1 times the exact filter's error (median), and better than its own direct readout for 64 ticks ahead in every layout; (2) (b) at the largest swing, the default readout's error ratio to the linear readout's 16 ticks ahead is below its ratio 1 tick ahead, and at most 0.9 (median)."""


def s7b():
    return [
        md(f"""# S7b · The graph rolled forward
{TAG}

A plan is only as good as the model's view of the ticks ahead. Here the graph is rolled forward from the middle of test runs and compared with the best possible forecast, and, where the world bends, its readout is asked whether it keeps the bend further ahead."""),
        headers("Part 3, rung 7b: S0's world and N1's large swings, the graph predicting many ticks ahead.",
                PART2 + " R2 read many ticks ahead with direct readouts; N1's trained networks gained on a linear "
                "readout further ahead.", SENTINEL,
                "Rolled forward against the exact filter's forecast and the graph's own direct readouts; at large "
                "swings, the default readout against a linear one."),
        setup_cell("s7b", IMPORTS),
        code('F.ledger("s7b")'),
        md(S7B_QUESTION, slide=True),
        code('runs = F.ensure_results("s7b")'),
        md("## (a) How far ahead the model holds", slide=True),
        code("F.s7b_horizons(runs);"),
        md("## (b) Where the world bends", slide=True),
        code("F.s7b_swings(runs);"),
        code("F.s7b_table(runs)"),
        md("## Inspection report", slide=True),
        code(S7B_REPORT),
        md(S7B_SAYS),
        code("F.log(runs)"),
    ]


S7B_SAYS = r"""## What this says

**Rolled forward, the graph's model holds.** Sixty-four ticks ahead it forecasts within 1% of the exact filter at the main level, and the gap does not grow with the horizon. **Where the world bends, its readout does not carry the bend further ahead.** Expectation 1 holds; 2 fails.

| # | Expectation | Result |
| --- | --- | --- |
| 1 | (a) At the main level, rolled forward 64 ticks the graph predicts within 1.1 times the exact filter's error (median), and better than its own direct readout for 64 ticks ahead in every layout | holds: 1.009, and 9 of 9 |
| 2 | (b) At the largest swing, the default readout's error ratio to the linear readout's 16 ticks ahead below its ratio 1 tick ahead, and at most 0.9 (median) | fails: 0.973, against 0.976 at 1 tick |

**(a) How far ahead.** Error over the exact filter's, median of nine layouts, rolled forward · direct readout:

| Ticks ahead | 1 | 4 | 16 | 64 |
| --- | --- | --- | --- | --- |
| main level | 1.006 · 1.006 | 1.007 · 1.008 | 1.010 · 1.012 | 1.009 · 2.02 |
| quietest | 1.043 · 1.043 | 1.042 · 1.039 | 1.055 · 1.077 | 1.035 · 6.94 |

The exact filter's own error grows six-fold from 1 to 64 ticks at the main level (2.4-fold at the quietest): those are the jolts no model can foresee. The rolled graph stays within 1% of it all the way, so its own errors do not compound on this scale. A direct readout learns each horizon separately from the same twenty runs. Sixty-four ticks ahead it leaves twice the exact filter's error at the main level and seven times at the quietest, where the part no model can foresee is smallest. Rolling forward beat it in all nine layouts; the direct readout's error ran from 1.34 to 2.31 times the exact filter's at the main level. It is like forecasting the weather by running one model of the physics forward rather than learning a separate rule for each lead time: when the one-step model is nearly exact, running it on is the better use of the data.

**(b) Where the world bends.** The default readout's error over the linear readout's, median of N1's six layouts:

| Swing (rod lengths) | 1 tick | 4 | 16 | 64 |
| --- | --- | --- | --- | --- |
| 0.1 | 0.980 | 0.967 | 0.998 | 1.000 |
| 0.3 | 0.959 | 0.940 | 0.979 | 1.000 |
| 0.5 | 0.976 | 0.953 | 0.973 | 1.000 |

The default readout gains a few percent at every swing, most at 4 ticks, and its gain fades further ahead; by 64 ticks its nonlinear block is shut or nearly so. N1's trained ReLU networks, reading Part 1's tanks, left 0.60 to 0.72 times the linear readout's error 16 steps ahead, and fixed random hinges 0.72 to 0.85. The default readout's nonlinear part is fixed and simple: the tanks fed the reading's positive and negative halves apart, and the sizes of their states (`nsp.pgraph.linear_first`). That was enough for G4 one step ahead (0.96 to 0.98 of the linear readout's error); it is not enough to carry the bend further ahead. One layout of six reached 0.73 at 16 ticks; the median did not move.

**What it assumes.** (a) is S0's world, linear and undamped, with small swings, and the exact filter is the true model's. S7 plans to the episode's end, 399 ticks ahead; S7b looked 64 ahead, and the ratio did not grow between 1 and 64.

**For the sentinel.** S7 and S8 plan by rolling the graph's model forward in a linear world, and (a) says that model holds: how far the plan can see is limited by the jolts, not by the model. (b) is for a world that bends, which S8's is not. If a later world bends, the readout linear by default will not carry the bend far ahead, and trained hinges (N1) are the known alternative.

## Next

- **S7** (goals as priors on the senses, planning by lowering the energy over future commands, and habits: running now), then S7d, S8, S9b and S9c.

## Log

- **7 Dec, S7b**: all three seeds from the held checkout at `86d1486`, 14 to 15 minutes each (840, 882 and 874 s), in one of the queue's two-hour chunks."""


S7B_REPORT = r"""import numpy as np
rep = []
qm = F.levels(runs)[0]
sel = F.rows(runs, qm)
hmax = str(max(int(h) for h in sel[0]["horizons"]))
rolled = float(np.median([r["horizons"][hmax]["rolled"] for r in sel]))
rep.append({"characteristic": f"(a) Rolled forward {hmax} ticks ÷ the exact filter's error (main, median)",
            "nominal": "≤ 1.1", "actual": f"{rolled:.3f}", "tolerance": "—", "status": "in" if rolled <= 1.1 else "out"})
beats = sum(r["horizons"][hmax]["rolled"] < r["horizons"][hmax]["direct"] for r in sel)
rep.append({"characteristic": f"(a) Rolled forward beats the direct readout {hmax} ticks ahead (main, layouts)",
            "nominal": f"{len(sel)} of {len(sel)}", "actual": f"{beats} of {len(sel)}", "tolerance": "—",
            "status": "in" if beats == len(sel) else "out"})
sw = [row for r in runs for row in r["metrics"]["swings"] if row["swing"] == max(x["swing"] for x in r["metrics"]["swings"])]
r1 = float(np.median([row["horizons"]["1"]["default_over_linear"] for row in sw]))
r16 = float(np.median([row["horizons"]["16"]["default_over_linear"] for row in sw]))
rep.append({"characteristic": "(b) Largest swing: default ÷ linear readout, 16 ticks ahead (median), against 1 tick",
            "nominal": "< the 1-tick ratio, and ≤ 0.9", "actual": f"{r16:.3f} (1 tick: {r1:.3f})", "tolerance": "—",
            "status": "in" if r16 < r1 and r16 <= 0.9 else "out"})
viz.inspection_report(rep, title="S7b against its registered expectations")"""


# --------------------------------------------------------------------------------------------------- S7

S7_QUESTION = r"""## The question

**Goals are priors on future senses.** The sentinel's one energy has a second term: for some sensed copies a preferred value $x^\star$, weighted by $W$, on the ticks ahead; and each command has a prior too, zero-mean with weight $\rho$ (what a push costs). Choosing commands means lowering that energy over the ticks ahead:

$$\mathcal E_{\text{goal}}(u)\;=\;\sum_{k=1}^{H}\underbrace{\big\lVert G\,s(t{+}k)-x^\star\big\rVert_{W}^{2}}_{\text{goal: priors on future senses}}\;+\;\sum_{k=0}^{H-1}\underbrace{\rho\,\lVert u(t{+}k)\rVert^{2}}_{\text{what pushes cost}},\qquad s(t{+}1)=F\,s(t)+B\,u(t)+c,$$

with $s$ the graph's own state (its tanks and its copies' states, `nsp.pgraph_ss`), $F$, $B$, $c$ its model with commands, $G$ the sensed copies and $H$ the ticks ahead. The prediction errors' own terms do not depend on the commands (under the model their expected value is the innovations' variance whatever $u$ is), so this is a quadratic in the commands, and its exact minimiser is **the backward Riccati recursion of linear-quadratic control** (`nsp.control`, tested against the least-squares minimiser written out whole). With the Kalman filter for the beliefs and the true model it is **LQG**, optimal for this cost in a linear Gaussian world by the separation principle. The graph does the same with its own model and its own filter.

**Episodes, not an unbounded horizon.** In four of six layouts checked, the two pushed bodies cannot reach one of the world's modes (a motion at the lone pendulum's frequency that stretches no spring and leaves both pushed bodies still), and reachable modes decay over hundreds of ticks. A regulator built for an unbounded horizon spends on decays an episode never sees. So each controller runs an episode, the 399 ticks after the burn, and LQG is the plan to the episode's end: exactly optimal for the episode's expected cost.

| Controller | Beliefs | Plan |
| --- | --- | --- |
| no pushes | | |
| LQG | exact Kalman filter, true model | to the episode's end, true model |
| LQG, h ticks ahead | the same | only h ticks ahead, replanned every tick |
| the graph | its own filter (S2a's) | to the episode's end, its own model |
| the graph, h ticks ahead | its own filter | h ticks ahead |
| the graph at the true axes | its own filter | to the end |
| habit | its own filter | none: one readout for the motor family maps each pushed copy's tank to its command, trained on the graph's plans in episodes of its own |

**Two goals:** *still* (every sensed tilt at zero: calm the swinging) and *hold* (one body that is not pushed, a spring away from a pushed one, held at a tilt of the world's swing, the others at zero). **Two bands:** every body sensed, and one body hidden (its tilts out of the goal). **Two push costs:** $\rho=1$ (the optimal controller pushes about as hard as S3's random pushes) and $\rho=0.01$ (three to four times harder: high gain, where a model's errors tell more).

**Scores.** The mean cost per tick of the episode over LQG's; and **the share of LQG's gain over doing nothing** that a controller keeps, $(\text{open}-\text{it})/(\text{open}-\text{LQG})$. The part of the cost no controller can change (the unreachable mode) dilutes the ratio, not the share.

**Expectations, registered before the run** (`PLAN.md`): (1) every body sensed, the graph's plan within 1.01 times LQG's cost and at least 98% of its gain; (2) one body hidden, within 1.02 times at the main level and 1.05 at the quietest; (3) 64 ticks of planning keep at least 85% of the gain, 16 ticks less than 90% at the gentle push cost, and the graph's horizon-limited plans within 2 points of the true model's; (4) the habit keeps at least 85% of LQG's gain."""


def s7():
    return [
        md(f"""# S7 · Reaching goals with its own model
{TAG}

The sentinel acts. Its goals are priors on what it will sense, and it chooses pushes by lowering the same energy it learns from, over the ticks ahead. In a linear world that is exactly linear-quadratic control, so the yardstick is the best possible controller: the true model with the exact filter."""),
        headers("Part 3, rung 7: S3's pushed world and graph, now choosing its own pushes.",
                PART2 + " S3: the graph reading its commands predicts as the exact filter given them.", SENTINEL,
                "Two goals, two bands, two push costs, over episodes of 399 ticks, against finite-horizon LQG."),
        setup_cell("s7", IMPORTS),
        code('F.ledger("s7")'),
        md(S7_QUESTION, slide=True),
        code('runs = F.ensure_results("s7")'),
        md("## One episode", slide=True),
        code("F.s7_example(runs);"),
        md("## What each controller keeps of LQG's gain", slide=True),
        code('F.s7_share(runs, "full");'),
        code('F.s7_share(runs, "hidden");'),
        code("F.s7_table(runs)"),
        md("## Inspection report", slide=True),
        code(S7_REPORT),
        md(S7_SAYS),
        code("F.log(runs)"),
    ]


S7_SAYS = r"""## What this says

**Planning with its own model and filter, the graph does what the best possible controller does.** In all 144 settings (nine layouts, two levels, two bands, two goals, two push costs) its plan to the episode's end cost at most 1.0003 times LQG's, the controller with the true model and the exact filter. **How far ahead it plans matters far more than what it plans with**: 16 ticks ahead keeps about half of LQG's gain over doing nothing when pushes are dear and about 70% when they are cheap; 64 ticks, 86% and 92%. **A habit, one readout from each pushed copy's own tank to its command, keeps 88% to 96% of the gain (median), but on one layout its loop was unstable and did worse than doing nothing.** All four expectations hold.

| # | Expectation | Result |
| --- | --- | --- |
| 1 | Every body sensed: the plan to the episode's end within 1.01 times LQG's cost and at least 98% of its gain (median, at each level, goal and push cost) | holds: 1.0001 and 100.0% at worst |
| 2 | One body hidden: within 1.02 times LQG's cost at the main level and 1.05 at the quietest | holds: 1.0001 and 1.0000 |
| 3 | 64 ticks ahead keep at least 85% of the gain; 16 ticks less than 90% at the gentle push cost; the graph's plans of either horizon within 2 points of the true model's | holds: 86.0% at worst; 49.6% at most; 0.19 points at most |
| 4 | Every body sensed, the habit keeps at least 85% of the gain (median, at each push cost) | holds: 89.8% at worst |

**Why the plan matches LQG.** It was expected before the run: in a linear world a controller's cost is second order in its model's errors. The best plan sits at the bottom of a bowl, and a small step to the side barely raises you. The graph's one-step errors are within a hair of the exact filter's (S3, S7a), so its plan's cost is within a hair of LQG's: 1.0000 to 1.0001 times in the medians, 1.0003 in the worst single setting. Its springs' angles were 0.007° off (median), and at the true axes it planned no better. It held at the hard push cost too, where the plan pushes about three times harder than the random pushes the graph learned from (rms 0.13 to 0.15 on seed 0's main-level layouts, against 0.05): in a linear world a model right at one scale is right at every scale.

**How far ahead it plans.** The share of LQG's gain the graph's own plans keep, median of nine layouts at the main level, every body sensed, goal `still`:

| Plan | Gentle push cost ($\rho=1$) | Hard ($\rho=0.01$) |
| --- | --- | --- |
| 16 ticks ahead | 48% | 70% |
| 64 ticks ahead | 86% | 92% |
| to the episode's end | 100% | 100% |

A plan of $h$ ticks counts only $h$ ticks of what a push buys, while in an undamped world calming a swing pays on every tick to the episode's end. An inspection after the run (`experiments/s7_horizon_check.py`: the true model's plans on seed 0's three layouts at the main level) shows where the short plans lose. With dear pushes the plan to the end calms the world slowly: under it no mode falls by a factor $e$ in fewer than 82 ticks, and most take hundreds. A plan of 16 ticks, a quarter of a lone pendulum's swing, sees little of that. Its feedback gain is a quarter of the full plan's, it pushes a third as hard (rms 0.016 against 0.045 to 0.050), and under it the modes take 400 ticks or more to fall by $e$, an episode or longer. With cheap pushes the plan stops the pushed bodies themselves within 11 to 13 ticks (those modes sit 97% or more on the pushed bodies), and a 16-tick plan sees that and does the same (12 to 14). What it misses is the slower work of calming the bodies the pushes reach only through springs: 65 ticks and more under the full plan, 600 and more under 16 ticks. It is like judging an investment by its first month's return: a cheap one you make anyway, and a dear one a month never repays.

**The habit.** At the gentle push cost it leaves 2% of the variance of the plan's commands unexplained (on episodes held out from its fit, median) and keeps 94% to 96% of LQG's gain; at the hard cost it leaves 17%, keeping 88% to 93%. A readout fitted once, with no clock and only its own copy's tank, stands in for a plan recomputed through the whole state, and keeps most of what the plan does.

**Where the habit failed.** On seed 0's first layout at the quietest level, every body sensed, at the hard push cost, the habit kept 48% of LQG's gain for `still`, and for `hold` cost 4.4 times LQG's, where doing nothing costs 1.9 times. An inspection after the run (`experiments/s7_habit_check.py`, which reproduces both costs) found its loop unstable. Its pushes shrink for the first hundred ticks or so, as the plan's do, then grow: for `hold`, about 1.6 times every 57 ticks, to 3.5 in the episode's last stretch where the plan's are 0.085, and the swing grows with them. It does the same on its own training episodes, so this is not a matter of test runs it never saw. As registered, the habit's ridge was chosen by how well it copies the plan's commands on held-out episodes. That hardly varies across S7's grid of ridges (15% to 16% of their variance left), while the loop each ridge closes runs from wildly unstable (−4006% of the gain at a ridge of $10^{-6}$) to stable and keeping 95% at the grid's strongest, $10^{-2}$, for both goals. S7 took the weakest, $10^{-10}$, whose weights are some 600 times larger. Copying a controller's commands where the controller has been says little about where the copy itself goes: small errors move the state off the teacher's path, where the copy was never fitted. That is the known weakness of learning a controller by imitation (behavioral cloning; Ross and Bagnell 2010; Ross, Gordon and Bagnell 2011). It is like a learner driver who copied an instructor's steering on a straight road: each small drift of his own is a road he was never shown how to steer back from. The fix is to choose the habit by the loop it closes, on held-out episodes, or to teach it on its own paths (Ross, Gordon and Bagnell's DAgger). The habit's loop was checked only here; whether other habits drift too slowly to show within an episode is not known.

**What it assumes.** A linear world with Gaussian noise and a quadratic cost, where the plan is exact in one backward pass and planning and filtering separate (the separation principle). The graph's readout is linear, so its model is linear too. The goals are fixed for an episode and known, and every controller starts from the same states with the same jolts and noise. A world that bends (S7b's (b)) would need more than one backward pass.

**For the sentinel.** S8's goals criterion asks for 90% of LQG's gain at the gentle push cost, the graph planning to the episode's end with its own model and filter. S7 says the planning is not where that can fail: with a right model the plan keeps all of LQG's gain. What can fail is the model S8 learns from scratch through its narrow band: with one body hidden, S6 misread the springs in one of nine layouts at the main level, where the hidden body's two springs left it 13° apart. A plan of 16 ticks would fail the criterion by itself. The habit is not part of S8; a sentinel that acts by habit should choose its habit by the loop it closes.

## Next

- **S7d** (pushes chosen for what they reveal: run; its notebook is next), **S8** (the sentinel: running now), then S9b and S9c, the graph and the sentinel in a world with friction.

## Log

- **7 Dec, S7**: all three seeds from the held checkout at `86d1486`, 28 to 31 minutes each (1714, 1686 and 1864 s). Seed 0 started at 03:59 and started again at 04:02, when the queue's two-hour chunk ended before its first setting had finished; the rest ran in the next chunk.
- **7 Dec, after the run**: `experiments/s7_horizon_check.py` (the true model alone on seed 0's three main-level layouts, a minute) and `experiments/s7_habit_check.py` (seed 0's first layout at the quietest level, about seven minutes beside S8), from the commit that adds them."""


S7_REPORT = r"""import numpy as np
qs, rhos = F.row_levels(runs), F.s7_rhos(runs)
goals = ("still", "hold")
med = lambda sel, key, arm: float(np.median([r[key][arm] for r in sel]))
rep = []
combos = lambda band: [F.s7_rows(runs, q, band, g, rho) for q in qs for g in goals for rho in rhos]
w = max(med(sel, "over_lqg", "graph") for sel in combos("full"))
rep.append({"characteristic": "Every body sensed: the graph's plan ÷ LQG's cost (worst median)", "nominal": "≤ 1.01",
            "actual": f"{w:.4f}", "tolerance": "—", "status": "in" if w <= 1.01 else "out"})
w = min(med(sel, "share_of_gain", "graph") for sel in combos("full"))
rep.append({"characteristic": "Every body sensed: share of LQG's gain the plan keeps (worst median)", "nominal": "≥ 98%",
            "actual": f"{100 * w:.1f}%", "tolerance": "—", "status": "in" if w >= 0.98 else "out"})
for q in qs:
    bound = 1.02 if F.level_name(runs, q) == "main" else 1.05
    w = max(med(F.s7_rows(runs, q, "hidden", g, rho), "over_lqg", "graph") for g in goals for rho in rhos)
    rep.append({"characteristic": f"One body hidden: the graph's plan ÷ LQG's cost ({F.level_name(runs, q)}, worst median)",
                "nominal": f"≤ {bound}", "actual": f"{w:.4f}", "tolerance": "—", "status": "in" if w <= bound else "out"})
sels = combos("full") + combos("hidden")
w = min(med(sel, "share_of_gain", a) for sel in sels for a in ("lqg_64", "graph_64"))
rep.append({"characteristic": "64 ticks ahead: share of LQG's gain kept (worst median, both bands)", "nominal": "≥ 85%",
            "actual": f"{100 * w:.1f}%", "tolerance": "—", "status": "in" if w >= 0.85 else "out"})
gentle = [F.s7_rows(runs, q, b, g, max(rhos)) for q in qs for b in ("full", "hidden") for g in goals]
w = max(med(sel, "share_of_gain", a) for sel in gentle for a in ("lqg_16", "graph_16"))
rep.append({"characteristic": "16 ticks ahead, gentle push cost: share kept (highest median)", "nominal": "< 90%",
            "actual": f"{100 * w:.1f}%", "tolerance": "—", "status": "in" if w < 0.90 else "out"})
gap = max(abs(float(np.median([r["share_of_gain"][f"graph_{h}"] - r["share_of_gain"][f"lqg_{h}"] for r in sel])))
          for sel in sels for h in (16, 64))
rep.append({"characteristic": "Graph's horizon-limited plans against the true model's (worst median gap)",
            "nominal": "≤ 2 points", "actual": f"{100 * gap:.2f} points", "tolerance": "—",
            "status": "in" if gap <= 0.02 else "out"})
w = min(med(sel, "share_of_gain", "habit") for sel in combos("full"))
rep.append({"characteristic": "Every body sensed: share of LQG's gain the habit keeps (worst median)", "nominal": "≥ 85%",
            "actual": f"{100 * w:.1f}%", "tolerance": "—", "status": "in" if w >= 0.85 else "out"})
viz.inspection_report(rep, title="S7 against its registered expectations")"""


# --------------------------------------------------------------------------------------------------- S7d

S7D_QUESTION = r"""## The question

**One quiet run cannot teach the springs.** S1's addendum reads them from the time-symmetric fit,

$$\underbrace{x(t+L)+x(t-L)}_{\text{two-sided sum}}\;=\;\underbrace{2\cos\!\big(\sqrt{K}\,L\,\Delta t\big)}_{M}\;x(t),\qquad K=\omega_0^2 I+\kappa\,\mathcal L,$$

with $x(t)$ all twelve tilts, $L=8$ ticks of $\Delta t$, $\omega_0$ a lone pendulum's frequency, $\kappa$ the springs' stiffness and $\mathcal L$ the sheaf Laplacian; a pair's $2\times2$ block of $K$ is its spring's pull, zero for a pair that is not one. From twenty runs it finds every spring. From one quiet run it cannot: four of the world's twelve motions stretch no spring (the two shifts of every body alike, the turn, and one mechanism of the layout), all four swing at $\omega_0$, and a free swing at one frequency spans only two directions of that family, $x(t)=a\cos\omega_0t+b\sin\omega_0t$. What is never seen, the fit cannot pin down.

**Pushes add what the free swing lacks.** With the pushes $u$ known, the window's pushes join the regressors and the relation is exact again: $x(t+L)+x(t-L)=M\,x(t)+\sum_{j=-L}^{L-1}H_j\,u(t+j)$.

**Which pushes reveal most?** The fit's precision rests on the readings' scatter $S=\sum_t x(t)\,x(t)^\top$. A push that drives mode $k$ of the fitted stiffness (eigenvector $v_k$, frequency $\omega_k$) at its own frequency builds that mode's amplitude at rate $F/(2\omega_k)$, so it adds to $S$ a term along $v_k$ of size proportional to $g_k=\lVert v_{k,\text{pushed}}\rVert^2/\omega_k^2$ ($v_{k,\text{pushed}}$: the mode's part on the pushed bodies). By the matrix determinant lemma,

$$\log\det\big(S+g_k\,v_kv_k^{\top}\big)\;=\;\log\det S\;+\;\log\big(1+g_k\,\underbrace{v_k^{\top}S^{-1}v_k}_{\text{how little of }v_k\text{ has been seen}}\big),$$

so the push that adds most information drives the mode with the largest $g_k\,v_k^{\top}S^{-1}v_k$: **Wynn's rule** for a sequential D-optimal design (Wynn 1970; Fedorov 1972). Like pushing a child's swing in time with it, a push at a mode's own frequency adds up; a random push mostly cancels itself.

| Condition | Pushes |
| --- | --- |
| quiet | none |
| random | S3's: $u\sim\mathcal N(0,\,0.05^2)$ in each direction of each pushed body, every tick (white: most of their power lands far from the pendulums' frequencies) |
| resonant | the same power: random for the first 128 ticks, then every 64 ticks the fit on the run so far gives the modes, and the pushes drive one, **drawn at random** in proportion to $g_k$, at its frequency along its pushed part |
| chosen | the same, but the mode **chosen by Wynn's rule** |

`resonant` separates the two things the chosen pushes do: push at the world's own frequencies (which the fit supplies), and choose among them by information. Every condition starts from the same state with the same jolts and sense noise, and the pushed ones share their first 128 ticks; three runs per layout and level, over the nine layouts. The graph knows which bodies its pushes move, as S3's graph does.

**Scores**, each from a single run: the springs' AUROC from the fit's blocks; whether its top eight pairs are exactly the springs; the springs' median angle error; and the least-seen direction's variance, $\lambda_{\min}(S)/T$ over the sense noise's variance (1: a direction seen only through the noise).

**Expectations, registered before the run** (`PLAN.md`): (1) one quiet run leaves a direction seen only through the noise (under 2 noise variances, median) and reads the springs exactly in at most 4 of 27 runs at each level; (2) at the same push power (within 10%, run by run) the chosen pushes read the springs exactly in more runs than random pushes, and in at least 18 of 27, at each level; (3) run by run, their median angle error is below random pushes' in at least 18 of 27 at each level; (4) they leave the least-seen direction at least twice the variance random pushes leave (median), at each level. Added before the run, once the resonant condition was written: (5) against resonant pushes of a mode drawn at random, the chosen pushes gain little (exact in at most 3 runs more, angle error below theirs in fewer than 18 of 27 runs, at each level): on the test seed the gain came from resonance, not from the choice.

**Modest by design.** The rule is written for this fit. The sentinel's own way would be inference over its energy with an information term (the epistemic part of expected free energy; Friston et al. 2015); that is not written."""


def s7d():
    return [
        md(f"""# S7d · Pushes chosen for what they reveal
{TAG}

A learner that acts can choose what it sees. One quiet run leaves part of this world unseen; random pushes show some of it. Here the graph's pushes are chosen, as the run goes, for what they will reveal of the springs."""),
        headers("Part 3, rung 7d: S3's pushed world, one run at a time, every body sensed.",
                PART2 + " S1's addendum: the time-symmetric fit reads every spring from twenty runs.", SENTINEL,
                "Quiet, random and chosen pushes of the same power, from the same start and noise, scored by what "
                "one run's fit reads of the springs."),
        setup_cell("s7d", IMPORTS),
        code('F.ledger("s7d")'),
        md(S7D_QUESTION, slide=True),
        code('runs = F.ensure_results("s7d")'),
        md("## What one run teaches", slide=True),
        code("F.s7d_reveal(runs);"),
        code("F.s7d_table(runs)"),
        md("## Inspection report", slide=True),
        code(S7D_REPORT),
        md(S7D_SAYS),
        code("F.log(runs)"),
    ]


S7D_SAYS = r"""## What this says

**What teaches the springs in one run is pushing in time with the world.** One quiet run read them exactly in none of 27 runs at either level. Random pushes of the same power read them in 18 of 27 at the main level and 8 at the quietest; pushes that drive one of the world's modes at its own frequency, in 26 and 21. **Choosing that mode for what it reveals added little**: Wynn's rule read the springs in exactly as many runs as a mode drawn at random, and its angle error was the lower in 16 and 13 of 27 runs. All five expectations hold, the fifth as registered after the test seed showed it.

| # | Expectation | Result |
| --- | --- | --- |
| 1 | One quiet run leaves a direction seen only through the noise (under 2 noise variances, median) and reads the springs exactly in at most 4 of 27 runs | holds: 1.21 and 0.97 noise variances; 0 of 27 at both levels |
| 2 | At the same push power (within 10%, run by run), the chosen pushes read the springs exactly in more runs than random pushes, and in at least 18 of 27 | holds: 26 against 18 at the main level, 21 against 8 at the quietest; power within 8.2% |
| 3 | Run by run, their angle error below random pushes' in at least 18 of 27 | holds: 23 and 25 of 27 |
| 4 | Their least-seen direction at least twice random pushes' (median) | holds: 5.3 and 5.1 times |
| 5 | Against resonant pushes of a mode drawn at random they gain little: exact in at most 3 runs more, angle error below theirs in fewer than 18 of 27 | holds: 26 against 26 and 21 against 21; 16 and 13 of 27 |

**Why resonance.** A free swing at one frequency spans only two directions of the four motions that share it, so a quiet run sees the rest only through the noise: its least-seen direction sat at the noise's own level (1.2 and 0.97 noise variances, median). There the fit guesses. Its ranking of the pairs was no better than chance (AUROC 0.45 and 0.46) and the springs' angles were off by 37° and 46°. White pushes spread their power over every frequency, and a pendulum answers only near its own, so most of their power is lost: they lifted the least-seen direction to about 4.5 noise variances. A push at a mode's own frequency adds to the last, as pushes in time with a child's swing do, and the same power lifted it to 20 to 30. It is the difference between tapping a wine glass and singing its note: the tap reaches every frequency a little, the note one frequency a lot.

**Why the choice adds little.** After its first 128 ticks a run makes eight choices, one every 64 ticks, among the world's twelve modes. Even drawn at random, eight choices reach most of the modes a push can reach, which leaves information little to choose (a guess, registered before the run from the test seed, not tested). Wynn's rule is also a rule for the whole scatter's log-determinant, not for its least-seen direction: at the quietest it left that direction at 22 noise variances, the random modes at 30.

**Information has a price.** Pushes in time with the world make it swing more. Against the same run left quiet, they raised the swing's mean square by 6% to 15% (median, run by run), white pushes by 1% to 3%. A sentinel that must calm its world and also learn it trades one against the other; that is the balance expected free energy strikes between its epistemic and pragmatic parts (Friston et al. 2015), which is not written here.

**What it assumes.** The bodies each push moves are known, every body is sensed, and the world is linear and undamped. The fit is S1's time-symmetric fit with the window's pushes as regressors, and the rule drives the fit's own modes, so it needs the fit's frequencies, which a run supplies after its first 128 ticks. Each score is one run's; the counts are over nine layouts and three runs each, per level. The pushes are compared at equal power, not at equal cost to a goal.

**For the sentinel.** S8 learns from twenty runs of S3's white random pushes, as registered, and S7d does not change that: twenty runs from twenty starts already span what one free swing lacks (S1's addendum read every spring from twenty quiet runs). S7d matters for a sentinel that must learn from one run: it should push at its world's own frequencies, which its own fit supplies, and choosing among them by what they reveal added little here. An information term in the energy would have to beat resonance to earn its place.

## Next

- **S8** (the sentinel, all of it, on layouts no stage has used: running now), then S9b and S9c, the graph and the sentinel in a world with friction.

## Log

- **7 Dec, S7d**: all three seeds from the held checkout at `86d1486`, under two seconds each (1.3, 1.5 and 1.2 s): the fit is closed form, so a seed's eighteen runs under four conditions take about a second."""


S7D_REPORT = r"""import numpy as np
rep = []
for q in F.row_levels(runs):
    sel = F.rows(runs, q)
    n, lvl = len(sel), F.level_name(runs, q)
    c = lambda cond, key, sel=sel: np.array([float(r["conditions"][cond][key]) for r in sel])
    seen, ex = float(np.median(c("quiet", "seen_least"))), int(c("quiet", "exact").sum())
    rep.append({"characteristic": f"Quiet run ({lvl}): least-seen variance, median; springs read exactly",
                "nominal": f"< 2; ≤ {4 * n / 27:.0f} of {n}", "actual": f"{seen:.2f}; {ex} of {n}", "tolerance": "—",
                "status": "in" if seen < 2 and ex <= 4 * n / 27 else "out"})
    power = float(np.abs(c("seek", "push_power") / c("random", "push_power") - 1).max())
    es, er = int(c("seek", "exact").sum()), int(c("random", "exact").sum())
    rep.append({"characteristic": f"Chosen pushes ({lvl}): springs read exactly, against random; power gap (worst run)",
                "nominal": f"> random, ≥ {18 * n / 27:.0f} of {n}; ≤ 10%",
                "actual": f"{es} against {er}; {100 * power:.1f}%", "tolerance": "—",
                "status": "in" if es > er and es >= 18 * n / 27 and power <= 0.10 else "out"})
    below = int((c("seek", "angle_deg") < c("random", "angle_deg")).sum())
    rep.append({"characteristic": f"Chosen pushes ({lvl}): angle error below random's, run by run",
                "nominal": f"≥ {18 * n / 27:.0f} of {n}", "actual": f"{below} of {n}", "tolerance": "—",
                "status": "in" if below >= 18 * n / 27 else "out"})
    ratio = float(np.median(c("seek", "seen_least")) / np.median(c("random", "seen_least")))
    rep.append({"characteristic": f"Chosen pushes ({lvl}): least-seen variance ÷ random pushes' (medians)",
                "nominal": "≥ 2", "actual": f"{ratio:.2f}", "tolerance": "—", "status": "in" if ratio >= 2 else "out"})
    if "resonant" in sel[0]["conditions"]:
        en = int(c("resonant", "exact").sum())
        below = int((c("seek", "angle_deg") < c("resonant", "angle_deg")).sum())
        rep.append({"characteristic": f"Chosen against resonant pushes of a random mode ({lvl}): exact; angle below",
                    "nominal": f"≤ {en} + 3; < {18 * n / 27:.0f} of {n}", "actual": f"{es} against {en}; {below} of {n}",
                    "tolerance": "—", "status": "in" if es <= en + 3 and below < 18 * n / 27 else "out"})
viz.inspection_report(rep, title="S7d against its registered expectations")"""


# --------------------------------------------------------------------------------------------------- S8

S8_QUESTION = r"""## The question

**The sentinel, all of it, in a new world.** This world's physics (six pendulums on eight springs, two of them pushed) on layouts no stage has used (seeds 6, 7 and 8). The band is narrow: one body is never sensed; the others' tilts arrive as channels in an order drawn per layout; and the graph reads its own four push channels, an efference copy (it knows what it commanded, not which body or direction each command moves). Nothing else is told.

**One energy, one predictor** (`PLAN.md`):

$$E\;=\;\underbrace{\sum_{t}\sum_{v}\big\lVert x_v(t{+}1)-\hat x_v(t{+}1)\big\rVert^{2}_{\Pi_v}}_{\text{every vertex's one-step error}}\;+\;\underbrace{\sum_{t>\text{now}}\sum_{g}\big\lVert x_g(t)-x_g^{\star}\big\rVert^{2}_{\Pi^{\star}}}_{\text{goals: priors on future senses}}$$

with $x_v$ a vertex's state and $\hat x_v$ the graph's prediction of it, $\Pi_v$ its precision, and $x_g^\star$ the goals' preferred values weighted by $\Pi^\star$. Learning lowers the first term over the past; inference fills in the vertex it never senses (S2); acting lowers both over the ticks ahead (S7).

**From scratch** (S5 and S6, with the pushes). The time-symmetric fit over the sensed channels, with the window's pushes as regressors (exact again in a pushed world), counts the hidden body from what it cannot explain; the completion makes the stiffness symmetric; the directions, the bodies and the springs are read from the completed stiffness; and each actuator's body and direction from the completed fit's push coefficients, since a push moves its own body, along its own direction, first. The graph is then learned through its own filter as S2b learns, reading its commands.

**The test, registered before Part 3 ran.** The thresholds are Noah's placeholders.

| | Criterion | As run |
| --- | --- | --- |
| 1 | prediction | the sensed channels' excess over the exact filter given the same band and pushes, within 1.25 times that of the same reading and learning told the structure (the bodies, the hidden body's place, the springs, the actuators) |
| 2 | goals | S7's two goals at the gentle push cost, the graph planning with its own model and filter, keeps at least 90% of LQG's gain over doing nothing given the same band (median); the cost ratio to LQG beside it. First registered as a cost within 1.25 times LQG's; switched by Noah on 6 Dec, before S8 ran, because doing nothing already costs only 1.2 to 2.7 times LQG over an episode, so the ratio passed controllers that achieve nothing |
| 3 | transfer | each layout learned from its first 2, 4, 8 and 16 runs, from scratch and with the seed's next layout's readout and tanks carried over. **Graded since 6 Dec** (below): the runs scratch needs to match what the carried readout reaches with its first two, at least six (three times its runs). **As registered**, reported beside it: the carried readout needs at most a third of the runs scratch needs to come within 1.25 times the scratch graph's excess on all twenty |

Each criterion is judged on the median over the nine layouts.

**Criterion 3 was adjusted to match the data, before S8 ran.** This changes the test to fit what S4a measured; it is not the test as first described, passed. The trace:

1. *Registered* (5 Dec, before Part 3 ran): a new layout takes at most a third of the data learning from scratch takes, measured as the runs each learner needs to come within 1.25 times the scratch graph's excess on all twenty runs.
2. *Observed* (S4a, 6 Dec, every body sensed and the springs given): a readout carried to a new layout is a head start of a few runs, not a share of the data. Scratch needs 4.0, 10.2, 9.6 and 13.4 runs to match the carried readout's first 1, 2, 4 and 8 (main level, medians).
3. *Why the registered form misreads it*: the reach line sits where both learners level off. After eight runs every learned graph ends in a band of excess that holds the line, so whether a layout gets under it is close to chance. S4a's registered form failed at 0.50. Learning on from the carried readout did not change that (`experiments/s4_finetune_check.py`).
4. *The adjustment*: measure the saving where the curves are still steep, at the first count of runs. The carried readout should be worth at least three times its runs: scratch needs six or more runs to match its first two. That is Noah's "a third of the data", put where it can be measured.
5. *Decided* by Noah on 6 Dec (21:06), before S8 ran: "Your recommendation sounds fine. Just make a note that we are adjusting the test to match the data rather than passing the test as initially described." S8's code and its held checkout are unchanged; only the grading moved.
6. *What it costs to know*: the new form was chosen after seeing S4a. On S4a it would pass at the main level (10.2 runs for two) and fail at the quietest (5.5), so it is not a form that passes everything. S8's own data were unseen when it was chosen.

The registered form stays in the report, beside the graded one, with its own result. Scratch on all twenty runs is within reach of itself by definition, so a scratch curve that has not reached by its last point needs more runs than that, and at most twenty; that ratio is then reported as a bound."""


def s8():
    return [
        md(f"""# S8 · The sentinel
{TAG}

Everything Part 3 built, at once, in a world no stage has seen: a narrow band of senses in no particular order, pushes it knows it made but not where they land, a body it never senses, and nothing told. It has to find the world's shape, learn it, act in it, and carry what it learned to the next layout."""),
        headers("Part 3, the last rung: seeds 6 to 8, one body hidden, two pushed, the channels unlabelled.",
                PART2 + " S1 to S7: springs found, hidden bodies tracked and learned, pushes read, layouts and kinds "
                "transferred, the world read from scratch, goals reached by planning.", SENTINEL,
                "The registered test: prediction against the graph told the structure, goals against LQG, transfer "
                "against learning from scratch."),
        setup_cell("s8", IMPORTS),
        code('F.ledger("s8")'),
        md(S8_QUESTION, slide=True),
        code('runs = F.ensure_results("s8")'),
        md("## The test, layout by layout", slide=True),
        code("F.s8_test(runs);"),
        code("F.s8_table(runs)"),
        md("## Inspection report", slide=True),
        code(S8_REPORT),
        md(S8_SAYS),
        code("F.log(runs)"),
    ]


S8_SAYS = r"""## What this says

**The sentinel works wherever it reads the world's structure right, and it read it right in 5 of 9 new layouts.** There it predicts exactly as the same learner told the structure does, and its plans keep 99.6% to 100% of LQG's gain over doing nothing. In the other four it misread the directions of motion, and with them the actuators in three; its error ran 2.5 to 3.3 times the exact filter's, and its plans kept 71% to 87%. So criteria 1 and 2 pass in the median, by one layout, and criterion 3 fails in both its forms.

| # | Criterion (median of the nine layouts) | Result |
| --- | --- | --- |
| 1 | prediction: scratch's excess within 1.25 times that of the same learner told the structure | holds: 1.000 (the five read right at 1.000; the four misread at 13 to 129) |
| 2 | goals: at least 90% of LQG's gain over doing nothing, both goals | holds: 99.6% for each goal (the four misread at 71% to 87%) |
| 3 | transfer, graded since 6 Dec: scratch needs at least six runs to match what the carried readout reaches with its first two | fails: 0 (no graph at two runs in 8 of 9 layouts, counted as failures; 4.0 runs in the ninth) |
| 3′ | transfer, as registered (reported, not graded): the carried readout needs at most a third of scratch's runs to come within 1.25 times scratch's excess on all twenty | would fail: the carried readout came within reach in 2 of 9 layouts (with half of scratch's runs and with as many), never in the other 7 |

**The outcome splits, so the medians say little.** A median of nine is the fifth best. Five layouts were read right, so the median is the worst of them, and criteria 1 and 2 hold there; one more misread and both would have failed. As S2b's notebook said of its own split, a result this sharp is better registered as a count, and the misread layouts' cost beside it.

**What it read.** It counted the one hidden body right in all nine layouts. The directions came out right in 5 of 9 layouts, the bodies and the springs in 7, and the actuators in 6. Every misread began with the directions. In 6·2 and 8·1 the bodies and springs came out right and only the directions were swapped, taking 8·1's actuators with them. In 7·2 and 8·0 the wrong directions took the bodies, the springs and the actuators too.

**Why the directions failed.** The directions are which channels carry one direction of motion, call it east–west, and which the other. A shift of every body east stretches no spring, nor does a shift north, so their difference, $+1$ on the east channels and $-1$ on the north ones, is one of the world's free motions whatever the springs. S5's reading, which S8 uses, takes the four least-stiff motions of the estimated coupling $\hat C$ (the completed stiffness less its least eigenvalue) as the free ones, since six bodies on eight springs have exactly four (two shifts, the turn and one mechanism). It then picks, of the 126 ways to split the ten sensed channels into two halves of five, the one whose $\pm1$ pattern lies nearest their span.

Picture the coupling as a landscape over the twelve tilts whose height is how far the springs stretch. The free motions are a flat floor four directions wide, and every other direction climbs. S5's reading first decides where the floor is, then asks which pattern lies on it. When a fifth motion is a gentle ramp, or the estimate is rough, the estimated floor's fourth direction tilts up the ramp; the true pattern no longer lies on it, and a wrong one can lie nearer. How far it can tilt is bounded by the estimate's error over the gap between the fourth and fifth stiffness, which is the fifth's own stiffness $\lambda_5$, because the first four are zero (Davis and Kahan 1970, in the form of Yu, Wang and Samworth 2015):

$$\underbrace{\big\lVert\sin\Theta(\hat E,E)\big\rVert_F}_{\text{how far the estimated floor tilts}}\;\le\;\frac{2\,\min\!\big(2\,\lVert\hat C-C\rVert_{\mathrm{op}},\;\lVert\hat C-C\rVert_F\big)}{\underbrace{\lambda_5}_{\text{the gap}}},$$

with $E$ and $\hat E$ the true and the estimated four least-stiff motions, $\Theta$ the angles between their spans, $C$ the true coupling, and $\lVert\cdot\rVert_{\mathrm{op}}$ and $\lVert\cdot\rVert_F$ the largest singular value and the root sum of squares. When the error reaches $\lambda_5$, the bound allows any tilt. The estimate's own fourth stiffness, which would be zero without error, shows how rough it is. The layouts, sorted by it over the true fifth (`experiments/s8_directions_check.py`, run on each seed as it finished):

| Layout | Estimated 4th stiffness | True 5th stiffness | Directions |
| --- | --- | --- | --- |
| 6·0 | 0.081 | 0.24 | right |
| 7·0 | 0.17 | 0.32 | right |
| 8·2 | 0.19 | 0.28 | right |
| 8·0 | 0.109 | 0.12 | misread |
| 8·1 | 0.069 | 0.058 | misread |
| 7·2 | 0.038 | 0.014 | misread |
| 7·1 | 0.066 | 0.021 | right |
| 6·1 | 0.035 | 0.00018 | right |
| 6·2 | 0.036 | 0.000001 | misread |

Where the estimate's fourth stayed at two thirds of the true fifth or below, all three layouts read right. Where it came within a tenth of it or passed it, four of six misread. In 6·2 three bodies lie almost on a line, joined along it, and the fifth motion is two millionths as stiff as the sixth. On the true coupling the reading is right in every layout, so the error is the estimate's.

**A reading that weighs stiffness instead of cutting at four.** Score each pattern $v$ by its least stretch, $\min_h\lVert\hat C\,[v;h]\rVert/\lVert v\rVert$, with the hidden body's two channels $h$ free (S6 already turns the hidden body's frame by the same stretch). The true pattern $w$ stretches nothing in the true coupling, so its score is at most the estimate's error, $\lVert(\hat C-C)\,w\rVert\le\lVert\hat C-C\rVert_{\mathrm{op}}\lVert w\rVert$, with no gap in the bound. A wrong pattern pays for each stiff direction it leans into, in proportion to its stiffness. Run after S8's first misread, it reads the directions right in all nine of S8's layouts and in all nine of seeds 9 to 11, which no stage uses, its best pattern at least twice as good as the runner-up in all eighteen; S5's reading gets 5 of 9 and 6 of 9. It was found after seeing a failure, so it is a candidate to register and test on layouts not yet seen, not a result. S8 and S9c run unchanged.

**Prediction.** Read right, scratch and told end at the same excess, as in S5 (the ratio is 1.000 to within $10^{-8}$). Misread, scratch's excess is 13 to 129 times the told graph's. That ratio magnifies small denominators: the same misreads put the error at 2.5 to 3.3 times the exact filter's. The told graph's own excess runs from 1.4% to 20% (median 2.6%), and above 17% in three layouts (7·1, 8·0, 8·2); alone, a hidden body cost it 1.1% (S2a) and its pushes 2.0% (S3), so the combination costs something neither showed, for a reason not yet known.

**Goals.** Planning with its own model and filter, the sentinel keeps 99.6% to 100% of LQG's gain where it read the structure right, as S7 found. Where it misread, it keeps 71% to 87%. An inspection after the run (`experiments/s8_goals_check.py`) replays the goal episodes from what S8 saved and reproduces its shares to the fifth digit. In every misread layout the sentinel pushes about as hard as LQG, but part of its push power points elsewhere:

| Layout | Share of LQG's gain kept | Push power off LQG's | LQG's own pushes, scaled as the graph's |
| --- | --- | --- | --- |
| 6·2 | 87.3% | 25% | 98.5% |
| 7·2 | 87.3% | 24% | 98.7% |
| 8·1 | 79.4% | 32% | 99.1% |
| 8·0 | 70.9% | 43% | 94.5% |

The scale costs little: LQG's own pushes shrunk to the graph's size keep 94.5% to 99.1%. The loss is the part that points the wrong way, and it grows with it; the two equal 87.3% shares were a coincidence. It is like a driver who brakes as hard as he should, but with the wheel turned a little.

**Transfer.** Graded since 6 Dec, criterion 3 asks what the carried readout is worth at its first count, two runs. With two runs S8 fits one and holds the other out, and one run is too little for the reading: in 8 of 9 layouts it counted no hidden body or kept no spring, so there was no graph to carry a readout onto. Those count as failures, as registered for a wrong count. In the ninth, 6·1, scratch matched the carried readout with 4.0 runs. So the graded criterion fails on the reading, not on the readout. The registered form fails too: the carried readout came within reach of scratch's twenty-run excess in 2 of 9 layouts.

With more runs, what carrying does depends on how both layouts were read:

| Source and target | Layouts | The carried readout | Scratch |
| --- | --- | --- | --- |
| both read right, the source learned well | 6·0 | 0.93% over the exact filter with 8 runs | 4.0% with 8 runs |
| both read right, the source at 20% (7·1) | 7·0 | 20.7% with 16 runs: the source's excess carried over | 2.6% with 16 runs |
| the source misread | 6·1, 7·1, 8·2 | 210% to 280% with 16 runs | 2.2% and 22% with 16 runs (6·1, 7·1); in 8·2 its reading on sixteen runs misread too (153%) |
| the target misread | 6·2, 7·2, 8·0, 8·1 | 340% to 69,000% with 16 runs | 129% to 240% with 16 runs |

A carried readout is only as good as the readings of both layouts it joins. It is like moving a tuned instrument to a new hall: it plays well only if the old hall was measured right and the new one is too.

**What it assumes.** A linear world without friction, one kind of pendulum, springs that pull along one axis, one hidden body, pushes the graph knows it made, and twenty runs of white random pushes to learn from. The yardsticks are the exact filter and LQG on the true model, given the same band and pushes. The thresholds are Noah's placeholders, and criterion 3 is graded as adjusted on 6 Dec.

## Next

- **S9b** (the graph in a damped world: running now), then **S9c** (this test, unchanged, with friction 0.1/s; registered 6 Dec). S9c's third expectation asks that each criterion S8 passes, S9c passes too; S8's criteria 1 and 2 pass by one layout.
- **S8r** (registered 7 Dec, before it runs; Noah's call on the audit of 7 Dec: S8r first, ahead of building the network's own dynamics): this test with the stretch-based reading, on seeds 12 to 14, graded as counts with the medians beside them. It queues after S9c.

## Log

- **7 Dec, S8**: seed 6 first ran from the held checkout at `2b6d8d8` (from 05:30) and stopped at 06:16 in its first transfer, where the reading on one run kept no spring and the graph without edges raised an exception. The guard at `7451f1c` makes such a point fail as a wrong count does; nothing else changed. All three seeds then ran from `7451f1c`: seed 6 from 06:21 to 08:36, seed 7 to 10:46 and seed 8 to 12:59, across the queue's two-hour chunks (each restart resumes from the settings and transfers already saved). Seed 6's three settings, run at both commits, match to the bit: the rows apart from their timings, and every saved array.
- **7 Dec, while S8 ran**: the report and the layout table gained the directions (no criterion changed), after seed 6's third layout read the bodies, springs and actuators right and the directions wrong. Two inspections, from the commits that add them: `experiments/s8_directions_check.py` (S8's reading replayed up to the directions, with the same code and random streams; seeds 9 to 11 for the stretch-based reading) and `experiments/s8_goals_check.py` (the goal episodes of 6·2, 7·2, 8·0 and 8·1 replayed from S8's saved arrays, about a minute each beside S8)."""


S8_REPORT = r"""import numpy as np
crit = F.s8_criteria(runs)
total = int(runs[0]["meta"]["config"][runs[0]["dir"].parent.name]["train_runs"])
rows = [r for _, r in F.s8_rows(runs)]
n = len(rows)
rep = []
c1 = sum(r["count"]["bodies"] == 1 for r in rows)
rep.append({"characteristic": "One hidden body counted", "nominal": "(reported)", "actual": f"{c1} of {n}",
            "tolerance": "—", "status": "in" if c1 == n else "out"})
# the directions too: S8 records them but its first report left them out (added 7 Dec, after seed 6's layout 2 read
# the bodies, springs and actuators right and the directions wrong)
st = sum(all(r.get("structure", {}).get(key) for key in F.S8_PARTS.values()) for r in rows)
each = ", ".join(f"{name} {sum(bool(r.get('structure', {}).get(key)) for r in rows)}"
                 for name, key in F.S8_PARTS.items())
rep.append({"characteristic": "Directions, bodies, springs and actuators all read exactly", "nominal": "(reported)",
            "actual": f"{st} of {n} ({each})", "tolerance": "—", "status": "in" if st == n else "out"})
pr = [r["criterion_prediction"] for r in rows if "criterion_prediction" in r]
m1 = float(np.median(pr)) if pr else float("nan")
rep.append({"characteristic": "(1) Prediction: scratch's excess ÷ told the structure's (median)",
            "nominal": f"≤ {crit['prediction']}", "actual": f"{m1:.3f} ({len(pr)} of {n} layouts)", "tolerance": "—",
            "status": "in" if pr and len(pr) == n and m1 <= crit["prediction"] else "out"})
for goal in ("still", "hold"):              # graded by the share of LQG's gain (Noah, 6 Dec); the cost ratio beside
    v = [r["goals"][goal]["over_lqg"] for r in rows if "goals" in r]
    sh = [r["goals"][goal]["share_of_gain"] for r in rows if "goals" in r]
    m2, s2 = (float(np.median(v)), float(np.median(sh))) if sh else (float("nan"), float("nan"))
    rep.append({"characteristic": f"(2) Goal '{goal}': share of LQG's gain over doing nothing kept (median); "
                                  "cost ÷ LQG's",
                "nominal": f"≥ {100 * crit['goals_share']:.0f}%", "actual": f"{100 * s2:.1f}%; {m2:.4f}" if sh else "—",
                "tolerance": "—", "status": "in" if sh and len(sh) == n and s2 >= crit["goals_share"] else "out"})
# (3) as graded since 6 Dec, before S8 ran: adjusted to match S4a's data (Noah's decision; PLAN.md, Changes). What
# the carried readout is worth at the curve's first count m0: the runs scratch needs to match it, at least
# m0 / crit["transfer"] (a third of the data: scratch needs three times the runs).
m0 = min(c["runs"] for _, t in F.s8_transfers(runs) for c in t["curve"])
mark = round(m0 / crit["transfer"], 1)
worth, unmeasured, beyond = [], 0, 0
for _, t in F.s8_transfers(runs):
    v, exact = F.match_runs(t, "carried", m0, key="over_exact_partial", total=total)
    if v is None:                                    # no carried readout at m0 (the count failed there): a failure
        worth.append(0.0); unmeasured += 1
    elif exact:
        worth.append(v)
    else:                                            # scratch never matched it, even with all its runs
        worth.append(float("inf")); beyond += 1
if worth:
    mw = float(np.median(worth))
    rep.append({"characteristic": f"(3) Transfer, as graded since 6 Dec (the test adjusted to S4a's data): runs "
                                  f"scratch needs to match the carried readout's first {m0} (median)",
                "nominal": f"≥ {mark:g}", "actual": (f"> {total}" if np.isinf(mw) else f"{mw:.1f}")
                + f" ({len(worth)} layouts; scratch never matched it in {beyond}; not measured, counted as failures, "
                  f"in {unmeasured})", "tolerance": "—", "status": "in" if len(worth) == n and mw >= mark else "out"})
# (3) as registered: reported beside it, no longer graded
lo, hi, bounds = [], [], 0
for _, t in F.s8_transfers(runs):
    mc, _ = F.s8_need(t, "carried", total)
    ms, exact = F.s8_need(t, "scratch", total)
    if mc is None:                                   # the carried readout never came within reach on the curve
        lo.append(float("inf")); hi.append(float("inf"))
    elif exact:
        lo.append(mc / ms); hi.append(mc / ms)
    else:                                            # scratch needs more than its last point, at most all its runs
        lo.append(mc / total); hi.append(mc / ms); bounds += 1
if lo:
    mlo, mhi = float(np.median(lo)), float(np.median(hi))
    would = "would hold" if len(hi) == n and mhi <= crit["transfer"] else ("would fail" if mlo > crit["transfer"]
                                                                          else "undecided")
    shown = f"{mhi:.3f}" if mlo == mhi else f"between {mlo:.3f} and {mhi:.3f}"
    rep.append({"characteristic": "(3) Transfer, as registered (reported, not graded since 6 Dec): runs the carried "
                                  "readout needs ÷ scratch's to come within reach (median)",
                "nominal": f"≤ {crit['transfer']:.3f}",
                "actual": f"{shown}: {would} ({len(hi)} layouts" + (f"; scratch had not reached by its last point in "
                                                                    f"{bounds}" if bounds else "") + ")",
                "tolerance": "—", "status": None})
viz.inspection_report(rep, title="The sentinel's test (prediction and transfer thresholds: Noah's placeholders; "
                                 "criterion 3 graded as adjusted on 6 Dec)")"""


# --------------------------------------------------------------------------------------------------- S9a

S9A_QUESTION = r"""## The question

**The time-symmetric fit, how the graph now reads structure (S1's addendum), is exact only in a world that loses no energy.** Run backward, a frictionless swing is as lawful as forward; a swing with friction grows. Here friction slows each body in proportion to its rate,

$$\ddot x=-\underbrace{K\,x}_{\text{pendulums and springs}}-\underbrace{\Gamma\,\dot x}_{\text{friction}}+\text{jolts},$$

with $x$ every body's two tilts, $K$ the stiffness (each pendulum's $\omega_0^2$ on the diagonal, each spring's pull $-\kappa\,nn^\top$ in its pair's block) and $\Gamma=\gamma I$ when friction is the same for every body. Three fits of the same runs, $L=8$ ticks of $dt=0.05$ s:

| Fit | Regresses | Exact when |
| --- | --- | --- |
| time-symmetric (S1L's) | $x(t+L)+x(t-L)$ on $x(t)$ | no friction: $M=2\cos(\sqrt K\,L\,dt)$ |
| damped time-symmetric | $x(t+L)+\beta\,x(t-L)$ on $x(t)$, $\beta$ fitted | friction the same for every body |
| two-time | $x(t+L)$ on $x(t)$ and $x(t-L)$ | any linear world of second order |

**Why the damped one is exact.** Each mode swings as $e^{-\gamma t/2}\cos(\omega_d t+\varphi)$, with $\omega_d=\sqrt{\omega^2-\gamma^2/4}$, so

$$\underbrace{x(t+L)}_{\text{a lag later}}+\underbrace{e^{-\gamma L\,dt}}_{\beta}\,\underbrace{x(t-L)}_{\text{a lag earlier}}=\underbrace{2\,e^{-\gamma L\,dt/2}\cos(\omega_d L\,dt)}_{\text{the mode's multiplier}}\;x(t):$$

the earlier reading, louder by the decay over the two lags, is turned down by $\beta$ to match. Then $K=\big(\arccos(M/2\sqrt\beta)/L\,dt\big)^2+\gamma^2/4$ through $M$'s eigenvectors, and $\gamma=-\ln\beta/(L\,dt)$ (`tests/test_friction.py` checks the relation exactly). **The two-time fit** steps $(x(t),x(t-L))$ forward by $L$ ticks with the companion matrix $\left[\begin{smallmatrix}A&B\\I&0\end{smallmatrix}\right]$, whose eigenvalues are $e^{\lambda L\,dt}$ for the world's own $\lambda$ and whose eigenvectors' top halves are the modes $\phi$; each satisfies $(\lambda^2I+\lambda\Gamma+K)\,\phi=0$, which fixes $K$ and $\Gamma$ whatever the friction.

**The worlds.** S1's layouts and training runs, every body sensed, under four frictions sharing initial states, jolts and sense noise: none; 0.1/s and 0.3/s the same for every body (a run keeps about a fifth, then 1 to 2%, of its swing: the motion is soon what the jolts sustain); each body its own, drawn from 0 to 0.2/s. Each fit reads the first 1 to 20 runs.

**Expectations, registered before the run** (`PLAN.md`), over the nine layouts at 20 runs, at each level: (1) without friction every fit finds the springs as S1L's did; (2) the time-symmetric fit's angle error is at least 3 times its frictionless error at 0.1/s and 10 times at 0.3/s; (3) with friction the same for every body, the damped fit's is at most half the time-symmetric fit's at 0.1/s and a third at 0.3/s, and it reads the friction within 10% in at least 8 of 9 layouts; (4) with each body its own friction the two-time fit's is below both others'; (5) friction does not hide the springs: every fit keeps median AUROC 1.000 and exactly the springs in at least 8 of 9 layouts. Seen before registering: a check on seed 0's three layouts at 20 runs, both levels."""


def s9a():
    return [
        md(f"""# S9a · Reading the springs in a damped world
{TAG}

Noah's decision of 6 Dec: test both worlds, the undamped one as the baseline. Before any learning, the first question is whether the graph can still read the world's structure when the world loses energy."""),
        headers("Part 3, S9 (the damped world), part a: S1's world, layouts and runs, every body sensed, with friction.",
                PART2 + " S1's addendum: the time-symmetric fit reads every spring, exactly, in an undamped world.",
                SENTINEL, "Three closed-form fits of the springs under four frictions, from one to twenty runs."),
        setup_cell("s9a", IMPORTS),
        code('F.ledger("s9a")'),
        md(S9A_QUESTION, slide=True),
        code('runs = F.ensure_results("s9a")'),
        md("## The headline", slide=True),
        code("F.s9a_angles(runs);"),
        md("## What each fit needs", slide=True),
        code("F.s9a_curves(runs);"),
        code("F.s9a_table(runs)"),
        md("## Inspection report", slide=True),
        code(S9A_REPORT),
        md(S9A_SAYS),
        code("F.log(runs)"),
    ]


S9A_REPORT = r"""import numpy as np
rep = []
med = lambda q, fr, f, k="angle_deg": float(np.median([r["curve"][-1][f][k] for r in F.s9a_rows(runs, q, fr)]))
for q in F.row_levels(runs):
    lv = F.level_name(runs, q)
    last = lambda fr: [r["curve"][-1] for r in F.s9a_rows(runs, q, fr)]
    ok1 = all(sum(bool(c[f]["exact"]) for c in last("none")) >= 8 and med(q, "none", f, "auroc") == 1.0
              for f in F.S9A_FITS)
    rep.append({"characteristic": f"(1) No friction: every fit AUROC 1.000, the springs exactly ({lv})",
                "nominal": "≥ 8 of 9 each", "actual": ", ".join(f"{sum(bool(c[f]['exact']) for c in last('none'))} of 9"
                                                              for f in F.S9A_FITS),
                "tolerance": "—", "status": "in" if ok1 else "out"})
    r1, r3 = (med(q, g, "time_symmetric") / med(q, "none", "time_symmetric") for g in ("0.1", "0.3"))
    rep.append({"characteristic": f"(2) Time-symmetric fit's angle error over its frictionless one, 0.1/s and 0.3/s ({lv})",
                "nominal": "≥ 3; ≥ 10", "actual": f"{r1:.1f}; {r3:.1f}", "tolerance": "—",
                "status": "in" if r1 >= 3 and r3 >= 10 else "out"})
    d1, d3 = (med(q, g, "damped") / med(q, g, "time_symmetric") for g in ("0.1", "0.3"))
    within = [sum(abs(c["damped"]["gamma"] - float(g)) <= 0.1 * float(g) for c in last(g)) for g in ("0.1", "0.3")]
    rep.append({"characteristic": f"(3) Damped fit's angle error over the time-symmetric fit's, 0.1/s and 0.3/s; friction read within 10% ({lv})",
                "nominal": "≤ 0.5; ≤ 0.333; ≥ 8 of 9", "actual": f"{d1:.2f}; {d3:.2f}; {within[0]} and {within[1]} of 9",
                "tolerance": "—", "status": "in" if d1 <= 0.5 and d3 <= 1 / 3 and min(within) >= 8 else "out"})
    tt, ts, dm = (med(q, "per_body", f) for f in ("two_time", "time_symmetric", "damped"))
    rep.append({"characteristic": f"(4) Each body its own friction: two-time fit's angle error below both others' ({lv})",
                "nominal": "below both", "actual": f"{tt:.3f}° against {ts:.3f}° and {dm:.3f}°", "tolerance": "—",
                "status": "in" if tt < min(ts, dm) else "out"})
    worst = min(sum(bool(c[f]["exact"]) for c in last(fr)) for fr in F.S9A_FRICTIONS for f in F.S9A_FITS)
    au = min(med(q, fr, f, "auroc") for fr in F.S9A_FRICTIONS for f in F.S9A_FITS)
    rep.append({"characteristic": f"(5) Under every friction every fit: median AUROC, the springs exactly (worst; {lv})",
                "nominal": "1.000; ≥ 8 of 9", "actual": f"{au:.3f}; {worst} of 9", "tolerance": "—",
                "status": "in" if au == 1.0 and worst >= 8 else "out"})
viz.inspection_report(rep, title="S9a against its registered expectations")"""


S9A_SAYS = r"""## What this says

**Friction does not hide the springs.** Under every friction, at both levels, every fit ranks all eight springs above every other pair (AUROC 1.000) and keeps exactly the springs in 9 of 9 layouts at twenty runs.

**It bends the time-symmetric fit's angles.** Its median spring-angle error grows from 0.015° without friction to 0.13° at 0.1/s and 0.57° at 0.3/s at the main level (quietest: 0.006°, 0.14° and 0.53°), and to 1.0° in the worst layout. The error hardly depends on the noise level, so it is the fit misreading the world rather than noise. It does shrink as runs are added (at 0.3/s: 4° at 4 runs, 2° at 8, 1.1° at 16, 0.57° at 20), so the plan's word after the check, a bias, needs a qualifier: more runs dilute the misreading, and at twenty it is still 3.5 to 9 times what the fits that allow for friction leave. One reading, not tested here: over many runs started at random phases the misfit (the earlier reading's extra loudness) averages toward a part that leaves the springs' axes nearly where they are.

**Allowing for friction removes most of it.** The damped fit reads the friction within 3.5% in every layout and brings the angles to 0.038° at 0.1/s and 0.064° at 0.3/s (main), 0.29 and 0.11 times the time-symmetric fit's; the two-time fit to 0.032° and 0.075°. What is left at 0.3/s, 4 to 12 times the frictionless error, is the signal friction takes away: a run keeps 1 to 2% of its swing.

**Each body its own friction separates the two.** The damped fit's single number is then the wrong form, and it is no better than the time-symmetric fit (0.15° against 0.16° at the main level); the two-time fit, whose form is right, sits at 0.029° (quietest: 0.14°, 0.20° and 0.017°).

**What the general fit costs.** The two-time fit has twice the coefficients. Without friction it needs 8 runs to keep exactly the springs in 9 of 9 layouts, where the time-symmetric and damped fits need 4 (with 4 runs it keeps them in 7 and 6 of 9); with one or two runs it reads nothing (angles 55° to 63° off).

**As registered,** all five expectations hold at both levels (the report above).

**The limit, up front.** Every body sensed and no pushes. The stages that infer hidden bodies (S6, S8) read structure through the time-symmetric fit's residual, which under friction also carries the misfit; S9c tests the sentinel as it stands. And the angles matter there: S2b's design test saw hidden-body estimates degrade steeply with spring-angle error, so 0.5° to 1° at heavy friction is not negligible.

## Next

- **S9b** (S0's learner in the damped world, every body sensed, against that world's exact Kalman filter) and **S9c** (the sentinel's test, S8 as it stands, at 0.1/s; 0.3/s if compute allows), queued after S8.

## Log

- **6 Dec, S9a**: all three seeds from `624120f`, about two seconds each (closed form)."""


# --------------------------------------------------------------------------------------------------- S9b

S9B_QUESTION = r"""## The question

**Noah's question about dissipation, asked of the world.** The graph's memory is its tanks: each vertex's reservoir rings at the training runs' own periods and forgets at its own fixed rate (`ring_decay`), whatever the world does. In a world with friction the swing itself fades,

$$\ddot x=-\underbrace{K\,x}_{\text{pendulums and springs}}-\underbrace{\gamma\,\dot x}_{\text{friction}}+\text{jolts},\qquad \underbrace{\lVert x(t)\rVert}_{\text{the free swing}}\;\propto\;e^{-\gamma t/2},$$

so a run says less about the world as it goes: at $\gamma=0.1$/s a run keeps about a fifth of its swing, at $0.3$/s 1 to 2%, and the motion is soon what the jolts sustain. Can a reservoir whose memory has its own schedule still predict a world that forgets on another?

**The setting is S0's**, every body sensed and the springs known: difference edges along the springs, split vertices, two hops, a linear readout; its edges learned as S0 learns them (60 Adam steps on the energy cross-fitted over all twenty training runs) and set along the true axes, with Part 1's tank readout beside them. Every predictor is scored against the exact Kalman filter **of the damped world**, on the clean next tilt; S0's own results are the undamped baseline, from the same draws.

**Expectations, registered before the run** (`PLAN.md`), over the nine layouts at each level: (1) the learned graph's excess over the exact filter is at most twice S0's at 0.1/s and three times at 0.3/s (medians); (2) learning still costs little: learned ÷ true axes at most 1.25; (3) the learned edges' angle error grows as the closed-form fits that allow for friction did in S9a: at most 4 times S0's at 0.1/s and 12 times at 0.3/s."""


def s9b():
    return [
        md(f"""# S9b · The graph's own prediction in a damped world
{TAG}

The second part of Noah's damped world. S9a asked whether the springs can still be read; here the graph itself, learned as S0 learns it, predicts a world that loses energy."""),
        headers("Part 3, S9 (the damped world), part b: S0's world, layouts, runs and graph, every body sensed, with friction.",
                PART2 + " S0: learned from all twenty runs, the edges cost 1.09 times the true axes' excess.",
                SENTINEL, "S0's learner and the true axes against the exact filter of a world with friction, at two "
                "frictions, with S0 as the undamped baseline."),
        setup_cell("s9b", IMPORTS),
        code('F.ledger("s9b")'),
        md(S9B_QUESTION, slide=True),
        code('runs = F.ensure_results("s9b")\nruns_s0 = F.ensure_results("s0")'),
        md("## The headline", slide=True),
        code("F.s9b_excess(runs, runs_s0);"),
        code("F.s9b_table(runs, runs_s0)"),
        md("## Inspection report", slide=True),
        code(S9B_REPORT),
        md(S9B_START, slide=True),
        code('sys.path.insert(0, str(STUDY / "experiments"))\nimport s9b_start_check as sc\n'
             "starts = F.s9b_starts(runs, runs_s0, sc.start, cfg)\nF.s9b_start(starts, runs);"),
        code("F.s9b_start_table(starts, runs)"),
        md(S9B_SAYS),
        code("F.log(runs)"),
    ]


S9B_REPORT = r"""import numpy as np
rep = []
for q in F.row_levels(runs):
    lv = F.level_name(runs, q)
    base = F.s9b_rows(runs, runs_s0, q, 0)
    ex0 = float(np.median([F.s0_value(r, "crossfit") for r in base]))
    an0 = float(np.median([r["arms"]["crossfit"]["median_angle_deg"] for r in base]))
    for g, mark, amark in ((0.1, 2, 4), (0.3, 3, 12)):
        sel = F.s9b_rows(runs, runs_s0, q, g)
        if not sel:
            continue
        ex = float(np.median([F.s0_value(r, "crossfit") for r in sel])) / ex0
        rat = float(np.median([F.s0_value(r, "crossfit") / F.s0_value(r, "true") for r in sel]))
        an = float(np.median([r["arms"]["crossfit"]["median_angle_deg"] for r in sel])) / an0
        rep.append({"characteristic": f"(1) Learned graph's excess over S0's, {g:g}/s ({lv})", "nominal": f"≤ {mark}",
                    "actual": f"{ex:.2f}", "tolerance": "—", "status": "in" if ex <= mark else "out"})
        rep.append({"characteristic": f"(2) Learned ÷ true axes, {g:g}/s ({lv}, median)", "nominal": "≤ 1.25",
                    "actual": f"{rat:.3f}", "tolerance": "—", "status": "in" if rat <= 1.25 else "out"})
        rep.append({"characteristic": f"(3) Learned edges' angle error over S0's, {g:g}/s ({lv})", "nominal": f"≤ {amark}",
                    "actual": f"{an:.2f}", "tolerance": "—", "status": "in" if an <= amark else "out"})
viz.inspection_report(rep, title="S9b against its registered expectations")"""


S9B_START = r"""## Inspection after the run: the start or the steps?

**Why look.** At the quietest level with friction at 0.3/s the learned graph failed in most layouts while the same graph along the true axes did not, so the graph can carry that world and its learning cannot. S0's learner has two parts. First a closed-form start: one least-squares fit predicts every body's next reading from its own reservoir and from its differences to each neighbour, through one $2\times 2$ block per pair,

$$y_b(t+1)\;\approx\;R^\top f_b(t)\;+\;\sum_{a}\,M_{ba}\,\bigl(y_a(t)-y_b(t)\bigr),$$

with $y_b(t)$ body $b$'s two sensed tilts at tick $t$, $f_b(t)$ its reservoir's state, $R$ the readout every body shares, and $M_{ba}$ the block for neighbour $a$. A spring pulls along its own axis only, so its block should be nearly rank one; each edge starts along its block's top singular vector. Then 60 Adam steps on the cross-fitted energy, each turning an edge by a fraction of a degree.

**The check** (`experiments/s9b_start_check.py`) rebuilds every setting up to its start from the same named random streams, and sets the start beside the springs' true axes and beside the angles the run learned. It reproduces the start energy each run recorded, to within one part in $10^{11}$, in all 54 settings (S0's 18 and S9b's 36). The figure puts every spring of every layout at its start's angle error (across) and its learned angle error (up); a dot on the diagonal did not move, and a dot below it came closer. The dotted line marks 20°, the furthest any edge turned in its 60 steps in any of the 54 settings, and the dashed curve the closest a spring starting further out could have come back: a dot right of the dotted line started out of reach."""


S9B_SAYS = r"""## What this says

**The graph carries a world with friction; its learner fails at heavy friction in the quietest world.** Told its springs' axes, the graph predicts the damped world as well as the undamped one, at both levels and both frictions. Learning those axes holds at 0.1/s at both levels, and at 0.3/s at the main level for prediction, though not for the angles. At the quietest level with friction at 0.3/s it failed in 7 of 9 layouts, and the inspection traces every failure to the learner's start.

| Expectation (registered) | Main, 0.1/s | Main, 0.3/s | Quietest, 0.1/s | Quietest, 0.3/s |
|---|---|---|---|---|
| (1) Learned excess ÷ S0's (≤ 2 at 0.1/s, ≤ 3 at 0.3/s) | holds: 1.03 | holds: 1.32 | holds: 1.02 | fails: 50 |
| (2) Learned ÷ true axes, median (≤ 1.25) | holds: 1.10 | holds: 1.17 | holds: 1.11 | fails: 53 |
| (3) Learned angle error ÷ S0's (≤ 4 at 0.1/s, ≤ 12 at 0.3/s) | holds: 3.9 | fails: 22 | holds: 2.7 | fails: about 1,000 |

**Noah's question, for the graph told its axes: yes.** Each vertex's tank forgets on its own fixed schedule (`ring_decay`), whatever the world does, and that costs nothing measurable here. Along the true axes the graph's error over the damped world's exact filter is 0.69% at both frictions at the main level, against 0.65% without friction (S0), and 4.4% and 4.2% at the quietest, against 4.3%. Part 1's tank readout, given the sheaf, moves no more (main level: 0.60% without friction, 0.66% and 0.61% with).

**At the main level, learning holds for prediction at both frictions.** The learned graph ends 0.72% over the exact filter at 0.1/s and 0.94% at 0.3/s (S0: 0.71%), 1.10 and 1.17 times the true axes' excess (S0: 1.09). Its edges sit 0.038° off their springs at 0.1/s and 0.22° at 0.3/s, against 0.0099° without friction. At 0.3/s that is 22 times S0's, past the 12 times registered, so expectation 3 fails there while prediction holds. The bound came from S9a's closed-form fits that allow for friction, which read the same runs to 0.064°. The search is not what falls short: in 8 of 9 layouts the energy is lower at the learned edges than at the true axes (by at most 0.02%). With heavy friction the twenty runs simply pin the angles less tightly, and a few tenths of a degree cost little (0.94% against the true axes' 0.69%).

**At the quietest level with friction at 0.3/s, learning failed in 7 of 9 layouts.** Those seven ended 108% to 399% over the exact filter, while the same graph along the true axes stayed at 3.3% to 5.2%. Their edges sit 2.6° to 28° off in the median spring and 10° to 87° in the worst. The two that held (1·2 and 2·2) ended at 5.8% and 6.4%, within 1.12 times their true axes' excess. The energy is not what failed. In all seven it is 3.1% to 11% higher at the learned edges than at the true axes, so the true axes are still lower ground, and it was still falling at the 60th step. The search stopped short.

**The start put them out of reach.** In each failing layout the closed-form start left 1 to 4 of the 8 springs more than 20° off, the worst 30° to 88°; 20° is the furthest any edge turned in its 60 steps in any of the 54 settings (about a third of a degree a step). The two layouts that held are the only two where every spring started within reach (their worst, 7.9° and 6.9°). The edges learn together, through one readout they share, and the far ones drag the rest: in three of the seven a spring that started within 1.2° of its axis ended 4.7° to 6.8° off (the dots above the diagonal). Without friction the start sits within 1.3° of every spring, at 0.1/s within 2.9°, and at the main level at 0.3/s within 16.5°, all within reach. Picture a walker set down on the far side of a broad, nearly level valley and allowed sixty short steps: the ground does slope the right way, but sixty steps do not cover the distance.

**Why the start breaks, most likely.** It reads each spring from one tick's change, 0.05 s. Friction drains the swing (a run keeps 1 to 2% of it at 0.3/s), and at the quietest level the jolts sustain little motion, so a spring's pull over one tick barely stands out of the sense noise. The blocks stop naming one direction: a block's second singular value over its first (median over a layout's springs) is at most 0.014 without friction and 0.05 to 0.39 at 0.3/s at the quietest level. The main level, with ten times the jolts, sits between (0.06 to 0.15). The information is in the runs: S9a's damped fit, which compares readings eight ticks apart, reads the same twenty training runs' springs to 0.073° (median layout; 0.083° at worst) at 0.3/s at the quietest level. What fails is a start that looks one tick ahead.

**A small check of that account.** The start check ran while seed 2's last settings were still running. From the start alone it showed layout 2·1 with springs out of reach and 2·2 with none; 2·1 then failed and 2·2 held. One layout each way, so this is consistency, not a test.

**The smoke test misled on the level.** Before the run, seed 0's first layout at the main level and 0.3/s, with half the runs, ended 5.99% over the exact filter, and the plan expected expectations 1 to 3 to fail at 0.3/s. With all twenty runs the same layout ended at 0.58%. Halving the runs moved that setting from the side that holds to the side that fails, which fits a start limited by noise.

**What this changes.** The sentinel's last learning step is this learner, started the same way on the runs its smoother completed (`s8_sentinel.py`, `learner.py`), so a heavily damped, quiet world would reach it too. S9c tests the sentinel at 0.1/s at the main level, where S9b holds. A start that survives heavy friction is untested; the candidates are S9a's damped fit as the start (it reads these runs to 0.073°), more steps, or S0's L-BFGS refinement, whose line search is not limited to small steps. None is registered.

**The limit, up front.** Three seeds, nine layouts per level; two frictions, the same for every body; S0's learner only. The reach is measured, not derived: 20° at Adam's step of 0.003, and another step size or budget would move it.

## Next

- **S9c**, the sentinel in the damped world (0.1/s, S8's seeds), running now; then **S8r**.
- **Possible, not registered:** S0's learner at 0.3/s at the quietest level, started from S9a's damped fit, to test the account above. Noah's call.

## Log

- **7 Dec, S9b**: seeds 0 to 2 from `7451f1c` (the S9 checkout), 26 to 29 minutes each; seed 2 resumed after a chunk restart at 14:06 with five of its twelve settings saved.
- **7 Dec, after the run**: `experiments/s9b_start_check.py` rebuilt every setting's start (about five seconds each, beside S9c) and reproduced each recorded start energy; from the commit that adds it."""


# --------------------------------------------------------------------------------------------------- S9c

S9C_QUESTION = r"""## The question

**The sentinel's test in a world that loses energy.** S8 as it stands, on S8's world, layouts (seeds 6, 7 and 8), runs and band, with friction the same for every body at $\gamma=0.1$/s:

$$\ddot x=-\underbrace{K\,x}_{\text{pendulums and springs}}-\underbrace{\gamma\,\dot x}_{\text{friction}}+\underbrace{B\,u}_{\text{pushes}}+\text{jolts},$$

with $x$ every body's two tilts, $K$ the stiffness, $u$ the four push channels and $B$ where they act. A run of 656 ticks keeps about a fifth of its free swing. Nothing in the sentinel changes. Its reading still uses the time-symmetric fit, which assumes no friction: S9a found that under friction the fit still ranks every spring first but bends their angles (0.13° at 0.1/s against 0.015° without, every body sensed, twenty runs). The yardsticks are the damped world's own: the exact filter and LQG are built on the true model with friction. S8's results are the baseline, the same draws without friction.

**What friction threatens first.** The hidden body is counted from what the fit cannot explain: its pull on the sensed bodies leaves two directions in the fit's residual, one per direction of its swing, and the count keeps those standing more than twice above the noise. Before registering (`PLAN.md`, Changes, 6 Dec) S8's reading was run on seed 5, which no stage uses, three layouts at the main level. Without friction the two directions stood 8.1 to 10.9 and 5.0 to 7.6 times above the noise; at 0.1/s, 3.7 to 4.8 and 2.2 to 3.3 times, and the count, bodies and directions were still right in 3 of 3; at 0.3/s the second fell to 1.5 to 1.8 times and the bodies came out wrong in 3 of 3. Friction drains the hidden body's swing, and its pull fades with it, so the signal from what the graph cannot see goes first. S9c runs at 0.1/s only.

**Expectations, registered before the run** (`PLAN.md`), over the nine layouts:

1. The count, the bodies, the springs and the actuators are read exactly in at least as many layouts as in S8, less one.
2. The hidden body's weaker residual direction stands at most half as far above the noise as in S8 (median over layouts, in multiples of the noise: the direction's singular value over the noise's, as the count records it).
3. Each of the sentinel's three criteria that S8 passes, S9c passes too.

The criteria are graded as S8's are: criterion 2 by the share of LQG's gain (Noah, 6 Dec), criterion 3 as adjusted on 6 Dec. The directions, which S8's report added on 7 Dec after S8 misread some, are shown beside expectation 1, which was registered without them."""


def s9c():
    return [
        md(f"""# S9c · The sentinel in a damped world
{TAG}

The last part of Noah's damped world: the sentinel's test, unchanged, on S8's layouts with friction in every pendulum. S8, the same draws without friction, is the baseline."""),
        headers("Part 3, S9 (the damped world), part c: S8's world, layouts, runs and band, with friction 0.1/s in "
                "every body.",
                PART2 + " S8, without friction: where it read the structure right (5 of 9 layouts) the sentinel "
                "predicted and planned as if told; where it misread, it failed both; transfer failed.", SENTINEL,
                "S8 as it stands against its registered test and against S8 itself, the same draws without friction."),
        setup_cell("s9c", IMPORTS),
        code('F.ledger("s9c")'),
        md(S9C_QUESTION, slide=True),
        code('runs = F.ensure_results("s9c")\nruns_s8 = F.ensure_results("s8")'),
        md("## The test, layout by layout", slide=True),
        code("F.s8_test(runs);"),
        code("F.s8_table(runs)"),
        md("## Against S8, without friction", slide=True),
        code("F.s9c_table(runs, runs_s8)"),
        md("## Inspection report", slide=True),
        code(S9C_REPORT),
        md(S9C_READING, slide=True),
        code('sys.path.insert(0, str(STUDY / "experiments"))\nimport s9c_reading_check as rc\n'
             "reading = rc.check(cfg)\nF.s9c_reading(reading, {way: label for way, (label, _) in rc.WAYS.items()});"),
        code("F.s9c_signal(reading)"),
        md(S9C_SAYS),
        code("F.log(runs)"),
    ]


S9C_REPORT = r"""import numpy as np
rows9, rows8 = [r for _, r in F.s8_rows(runs)], [r for _, r in F.s8_rows(runs_s8)]
n = len(rows9)
rep = []
# (1) as registered (6 Dec): the count, the bodies, the springs and the actuators; the directions reported beside it
e9, e8 = F.s9c_read_exactly(rows9), F.s9c_read_exactly(rows8)
rep.append({"characteristic": "(1) Count, bodies, springs and actuators read exactly", "nominal": f"≥ {e8 - 1} of {n} "
            f"(S8's {e8}, less one)", "actual": f"{e9} of {n}", "tolerance": "—", "status": "in" if e9 >= e8 - 1 else "out"})
d9, d8 = (sum(bool(r.get("structure", {}).get("directions_right")) for r in rows) for rows in (rows9, rows8))
rep.append({"characteristic": "Directions read right (beside (1), which was registered without them)",
            "nominal": "(reported)", "actual": f"{d9} of {n} (S8: {d8} of {n})", "tolerance": "—", "status": None})
w9, w8 = (float(np.median([F.s9c_weaker(r) for r in rows])) for rows in (rows9, rows8))
rep.append({"characteristic": "(2) The hidden body's weaker residual direction over the noise (median)",
            "nominal": f"≤ {w8 / 2:.2f} (half of S8's {w8:.2f})", "actual": f"{w9:.2f}", "tolerance": "—",
            "status": "in" if w9 <= w8 / 2 else "out"})
# (3) each criterion S8 passes, S9c passes too; one S8 fails is reported, not required
v9, v8 = F.s8_verdicts(runs), F.s8_verdicts(runs_s8)
for key, name in (("prediction", "1, prediction: scratch's excess ÷ told's"),
                  ("goals", "2, goals: share of LQG's gain, the lower goal"),
                  ("transfer", "3, transfer as graded: runs scratch needs to match the carried readout")):
    p8, p9 = v8[key]["passes"], v9[key]["passes"]
    show = lambda v, key=key: (f"{100 * v[key]['median']:.1f}%" if key == "goals" else
                               f"{v[key]['median']:.3f}" if key == "prediction" else
                               ("> 20" if np.isinf(v[key]["median"]) else f"{v[key]['median']:.1f}"))
    rep.append({"characteristic": f"(3) Criterion {name} (median)",
                "nominal": f"passes, as S8 does ({show(v8)})" if p8 else f"not required: S8 fails it ({show(v8)})",
                "actual": f"{'passes' if p9 else 'fails'} ({show(v9)})", "tolerance": "—",
                "status": ("in" if p9 else "out") if p8 else None})
viz.inspection_report(rep, title="S9c against its registered expectations (S8, without friction, the baseline)")"""


S9C_READING = r"""## Inspection after the run: where the reading breaks

**Why look.** With friction the sentinel lost the structure in three of the five layouts S8 read right (6·0, 7·0 and 8·2), each the same way: one hidden body counted, the directions of swing right, the channels paired into the wrong bodies, and the springs and actuators wrong with them. The count, which the plan expected friction to threaten first, held in all nine.

**The reading, in four steps** (S6's, with S8's pushes):

1. *The fit.* The time-symmetric fit predicts the sum of each sensed channel's readings $L=8$ ticks (0.4 s) ahead and behind from the present ones, $x(t+L)+x(t-L)\approx M\,x(t)$, the pushes as regressors too. A world of pendulums and springs without friction obeys it exactly, noise aside.
2. *The count and the completion.* What the fit cannot explain, its residual, carries the hidden body's pull in two directions, one per direction of its swing. The count keeps the residual directions standing more than twice above the noise. The completion builds the hidden body's two channels, tick by tick, from the residual's two leading directions.
3. *The completed fit.* The fit again, over the sensed channels and the two completed ones, and from it the stiffness $K$.
4. *The parts.* From $K$ the channels are split into the two directions of swing, then paired into bodies. A spring pulls along one axis, so the $2\times 2$ block of $K$ between two bodies it joins has rank one, and the reading keeps the pairing whose blocks come nearest that. Each actuator's channel is the one its pushes move most. Springs and actuators are named by body, so a wrong pairing takes both with it.

**The check** (`experiments/s9c_reading_check.py`, after the run) rebuilds each layout from the same named random streams and reads it again with one thing changed at a time; all nine layouts, nine ways, take about half a minute. It reproduces both runs' readings, every mark and every residual direction, in all nine layouts. What it changes:

- *S8r's directions*: the balanced pattern that stretches the springs least, the hidden body's channels left free (registered 7 Dec, queued after S9c), instead of S8's pattern nearest the four least-stiff motions;
- *the fit told friction*: with friction $\gamma$ the same for every body, the readings are those of a world without friction shrunk by $e^{-\gamma t/2}$, so $a\,x(t+L)+x(t-L)/a\approx M'x(t)$ holds exactly with $a=e^{\gamma L\Delta t/2}$, $\Delta t$ the tick (0.05 s). This is S9a's damped fit with its one more number told. The friction-blind fit leaves $\tfrac12\,(a-1/a)\,[x(t+L)-x(t-L)]$ in its residual, about 2% of that two-sided difference, in every channel;
- *the hidden body given*: its own readings, as noisy as any sensed body's, in place of the completion: an oracle, which no reading has;
- *four times the runs*: 80 training runs instead of 20, from the same named streams.

In the figure each cell is one layout read one way; the grey number is the pairing's margin, the true pairing's score over the best other pairing's (below 1 the true one wins). The table after it gives the hidden body's two residual directions over the noise, the signal the completion is built from."""


S9C_SAYS = r"""## What this says

**Friction costs the sentinel its reading of the structure, and with it the prediction test; its goals pass, in a world that stills itself.** At 0.1/s it read the structure right in 2 of 9 layouts, against S8's 5 on the same draws without friction. Where it read right it predicted exactly as the graph told the structure (1.000) and kept 99.5% to 100% of LQG's gain, as in S8; where it misread, its prediction failed. Two of the four graded lines hold:

| Registered | S8, no friction | S9c, 0.1/s | |
|---|---|---|---|
| (1) Count, bodies, springs and actuators read exactly, in at least S8's count less one | 6 of 9 | 3 of 9 (5 needed) | fails |
| (2) The hidden body's weaker residual direction at most half S8's (median, over the noise) | 6.32 | 2.77 (at most 3.16) | holds |
| (3) Criterion 1, prediction: scratch's excess over told's, median (at most 1.25) | 1.000, passes | 34.4, fails | fails |
| (3) Criterion 2, goals: share of LQG's gain, the lower goal's median (at least 90%) | 99.6%, passes | 94.8%, passes | holds |
| (3) Criterion 3, transfer as graded | fails | fails | not required |

**Told the structure, the graph carries the damped world.** Its excess over the damped world's exact filter, told the structure, is within 6.2% of S8's in every layout and lower in seven of nine (1.4% to 19.5%), as S9b found with every body sensed. Every failure here is in reading the structure.

**Friction took the signal, as registered, and the count survived it.** The hidden body's two residual directions stand 3.81 and 2.77 times above the noise (medians), against 9.51 and 6.32 without friction: friction drains the swing that carries its pull. The count needs one direction above twice the noise, and it kept one hidden body in all nine layouts.

**What broke was the pairing of channels into bodies.** In 3 of the 5 layouts S8 read right (6·0, 7·0, 8·2) the directions came out right and the bodies wrong, the true pairing scoring 2.6 to 4.4 times the winner; the springs and actuators, named by body, went with them. The directions failed where S8's failed (6·2, 7·2, 8·0, 8·1).

**S8's directions failures were the completion's, and S8r's directions avoid them in both worlds.** Without friction, with the hidden body's own readings in place of its completion, S8's reading reads all nine layouts right, so its four misreads came from the completed channels. S8r's directions leave those channels free: they read all nine layouts right without friction (its registration checked the directions; here the bodies and actuators follow), and the directions right in all nine with friction.

**With friction the pairing needs more evidence about the hidden body.** With S8r's directions the reading is right in 4 of 9 layouts at 0.1/s, and the bodies fail in the other five. Telling the fit friction lifts the hidden body's directions by a quarter (to 4.84 and 3.44) and narrows four of the five failing margins (6·0: 2.87 to 1.75), but turns none. Giving the hidden body turns three (7 of 9); both together read all nine. Four times the runs reads 8 of 9: the signal per tick barely moves (4.23 and 2.97), but its errors average down. Layout 7·0 stays wrong unless the fit is told friction and the hidden body is given. The likely mechanism: the completion rebuilds the hidden body from the tugs it gives the others. Friction quiets the hidden body, its tugs sink toward the noise, and the rebuilt body grows grainy. The fit that includes it then misplaces some of the pull between the sensed bodies, and the pairing starts to mistake neighbours. More runs are more recordings of the same faint tugs; averaged, they sharpen most of them.

**A misread costs less in a world that stills itself.** Misread, the sentinel's prediction ran 95% to 139% over the exact filter (S8: 147% to 234%), and its plans cost 0.35% to 5.8% more than LQG's (S8: 6.5% to 19%), keeping 84% to 98% of LQG's gain over doing nothing (S8: 71% to 87%), so the goals pass with 7 of 9 layouts misread. Doing nothing costs only 1.33 to 1.48 times LQG's for stillness here, against 1.62 to 1.88 without friction: friction does part of the controller's work, and the criterion, set on S8's world, separates less in this one.

**The look before registering misled on the rate.** On seed 5 at 0.1/s, the count, the bodies and the directions came out right in 3 of 3 layouts; on S8's own seeds friction cost 3 of the 5 layouts S8 read right. Three layouts cannot set a rate.

**What this changes.** S8r runs next as registered, without friction, on layouts no stage has seen. On S8's layouts this check finds S8r's reading right in all nine without friction; with friction, from twenty runs, its pairing failed in five. Not registered, for Noah: in a damped world, more runs before reading (four times read 8 of 9) or pushes that keep the hidden body swinging (S7d's pushes in time with the world, aimed at its neighbours); S9a's damped fit in the reading, which narrows most margins but turns no layout alone; or a completion that uses the dynamics, smoothing the hidden body's path with the completed model and fitting again (untested). The goals criterion may need a form for a world that stills itself.

**The limit, up front.** Three seeds, nine layouts, one friction (0.1/s, the same for every body), the main level. The check reads the structure only: the springs need the graph learned and are left out, so a reading it calls right is not yet a prediction. The fit told friction stands in for S9a's damped fit, which would have to fit its one more number; four times the runs was tried with S8r's directions only.

## Next

- **S8r**, the sentinel with S8r's directions on fresh layouts (seeds 12 to 14, no friction), started at 20:26 from the checkout held at `0ac5824`.
- **Possible, not registered:** the sentinel in a damped world with S8r's directions and four times the runs, which the check reads right in 8 of 9 layouts. Noah's call.

## Log

- **7 Dec, S9c**: seeds 6 to 8 from `7451f1c` (the S9 checkout). Seeds 6 and 8 resumed after chunk restarts (15:31, with four of their six settings saved; 19:57, with five), and seed 7 after the container restarted at 16:59, with its first two layouts saved and reused. S9c ended at 20:26.
- **7 Dec, after the run**: `experiments/s9c_reading_check.py` rebuilt every layout's reading nine ways (about half a minute in all) and reproduced both runs' records; from the commit that adds it."""



# --------------------------------------------------------------------------------------------------- S8r

S8R_QUESTION = r"""## The question

**S8's misreads began with the directions, so read them another way and run the test again on layouts never seen.** The directions say which channels carry one direction of motion and which the other. S5's reading, which S8 used, takes the estimated coupling's four least-stiff motions as the free ones (two shifts, the turn and one mechanism) and picks the balanced $\pm1$ pattern $v$ on the sensed channels nearest their span. Where a fifth motion is nearly as soft, the estimated four tilt toward it and a wrong pattern lies nearer: four of S8's nine layouts misread, and there the sentinel failed both prediction and goals.

**The change: score each pattern by the stretch it causes.** With $\hat C$ the completed coupling (the stiffness less its least eigenvalue), $c$ the sensed channels and $h$ the hidden body's two channels, free,

$$\operatorname{score}(v)\;=\;\min_{h}\;\frac{\big\lVert \hat C\,\big[\,v\,;\,h\,\big]\big\rVert}{\lVert v\rVert}.$$

The true pattern stretches nothing in the true coupling, so its score is at most the estimate's error; a wrong pattern pays for each stiff direction it leans into, in proportion to its stiffness. No cut at four, so no gap in the bound. Replayed up to the directions on S8's nine layouts and on seeds 9 to 11, it read all eighteen right, its best pattern at least twice as good as the runner-up in each (`experiments/s8_directions_check.py`). Those layouts chose it, so it runs here on seeds 12 to 14, which no stage has used. Everything else is S8's.

**Expectations, registered before the run** (`PLAN.md`, 7 Dec), over the nine layouts, graded as counts as the audit of 7 Dec recommends, with S8's medians beside them:

1. The directions read right in at least 8 of 9 layouts, and the count, the bodies, the springs and the actuators all exactly in at least 7 of 9.
2. Prediction: scratch's excess within 1.25 times the told graph's in at least 7 of 9 layouts.
3. Goals: at least 90% of LQG's gain over doing nothing, for both goals, in at least 7 of 9 layouts.
4. Transfer is graded as in S8 and is expected to fail as S8's did: on two runs (one fitted) the reading keeps no spring or counts no hidden body, whichever way the directions are read. Reported beside it: the runs scratch needs to match what the carried readout reaches with its first four."""


def s8r():
    return [
        md(f"""# S8r · The sentinel, reading by stiffness
{TAG}

S8 again on layouts no stage has seen, with one change: the directions are read by the stretch each pattern causes, not by S5's cut at four motions, which misread four of S8's nine layouts."""),
        headers("Part 3, S8 again: seeds 12 to 14, the directions read by the stretch they cause.",
                PART2 + " S8: where it read the structure right (5 of 9 layouts) the sentinel predicted and planned as "
                "if told; every misread began with the directions.", SENTINEL,
                "S8's test on new layouts with the stretch-based reading, graded as counts with S8's medians beside "
                "them."),
        setup_cell("s8r", IMPORTS),
        code('F.ledger("s8r")'),
        md(S8R_QUESTION, slide=True),
        code('runs = F.ensure_results("s8r")'),
        md("## The test, layout by layout", slide=True),
        code("F.s8_test(runs);"),
        code("F.s8_table(runs)"),
        md("## Inspection report", slide=True),
        code(S8R_REPORT),
        md(S8R_READING, slide=True),
        code('sys.path.insert(0, str(STUDY / "experiments"))\nimport s8r_reading_check as rc8\n'
             'reading = rc8.check()\nF.s9c_reading(reading, rc8.LABELS, note="Every row reads S8r\'s world (no '
             'friction) on its own layouts.");'),
        md(S8R_SAYS),
        code("F.log(runs)"),
    ]


S8R_REPORT = r"""import numpy as np
crit = F.s8_criteria(runs)
total = int(runs[0]["meta"]["config"][runs[0]["dir"].parent.name]["train_runs"])
rows = [r for _, r in F.s8_rows(runs)]
n = len(rows)
rep = []
st = lambda r: r.get("structure", {})
dirs = sum(bool(st(r).get("directions_right")) for r in rows)
allx = sum(r["count"]["bodies"] == 1 and all(st(r).get(k) for k in F.S8_PARTS.values()) for r in rows)
rep.append({"characteristic": "(1) Directions read right; the count, directions, bodies, springs and actuators all exact",
            "nominal": "≥ 8 of 9; ≥ 7 of 9", "actual": f"{dirs} of {n}; {allx} of {n}", "tolerance": "—",
            "status": "in" if dirs >= 8 and allx >= 7 else "out"})
pr = [r["criterion_prediction"] for r in rows if "criterion_prediction" in r]
ok1 = sum(x <= crit["prediction"] for x in pr)
err = [r["scratch"]["over_exact_partial"] for r in rows if "scratch" in r]
rep.append({"characteristic": "(2) Prediction: layouts with scratch's excess within 1.25 × the told graph's (median; worst; "
                              "error ÷ the exact partial filter)", "nominal": "≥ 7 of 9",
            "actual": f"{ok1} of {n}" + (f" (median {np.median(pr):.3f}; worst {max(pr):.3g}; error {min(err):.3f} to "
                                       f"{max(err):.3f})" if pr else ""), "tolerance": "—",
            "status": "in" if ok1 >= 7 else "out"})
both = [min(r["goals"][g]["share_of_gain"] for g in ("still", "hold")) for r in rows if "goals" in r]
ok2 = sum(x >= crit["goals_share"] for x in both)
rep.append({"characteristic": "(3) Goals: layouts keeping at least 90% of LQG's gain for both goals (worst)",
            "nominal": "≥ 7 of 9", "actual": f"{ok2} of {n}" + (f" (worst {100 * min(both):.1f}%)" if both else ""),
            "tolerance": "—", "status": "in" if ok2 >= 7 else "out"})
v = F.s8_verdicts(runs)
mark = round(min(c["runs"] for _, t in F.s8_transfers(runs) for c in t["curve"]) / crit["transfer"], 1)
w4 = []
for _, t in F.s8_transfers(runs):
    x, exact = F.match_runs(t, "carried", 4, key="over_exact_partial", total=total)
    w4.append(0.0 if x is None else (x if exact else float("inf")))
m4 = float(np.median(w4)) if w4 else float("nan")
show = lambda x: "> 20" if np.isinf(x) else f"{x:.1f}"
rep.append({"characteristic": "(4) Transfer, graded as in S8 (expected to fail): runs scratch needs to match the carried "
                              "readout's first 2 (median); beside it, its first 4", "nominal": f"≥ {mark:g} (reported)",
            "actual": f"{show(v['transfer']['median'])}; first 4: {show(m4)}", "tolerance": "—", "status": None})
rep.append({"characteristic": "The sentinel's test as S8 grades it (medians): prediction; goals, the lower goal",
            "nominal": f"≤ {crit['prediction']}; ≥ {100 * crit['goals_share']:.0f}%",
            "actual": f"{v['prediction']['median']:.3f} ({'holds' if v['prediction']['passes'] else 'fails'}); "
                      f"{100 * v['goals']['median']:.1f}% ({'holds' if v['goals']['passes'] else 'fails'})",
            "tolerance": "—", "status": None})
viz.inspection_report(rep, title="S8r against its registered expectations (counts; S8's medians beside them)")"""

S8R_READING = r"""## Inspection after the run: what turns each miss

**The directions read right in all nine layouts; in two, the channels were paired into the wrong bodies.** The reading has four steps (set out in `experiments/s9c_reading_check.py`): the time-symmetric fit; the hidden body counted and completed from what the fit leaves unexplained; the fit again over the completed channels; and the parts read off its stiffness, first the split of the channels into the two directions of swing, then their pairing into bodies. S8r changed only the split. In 12·1 and 13·2 the split came out right and the pairing wrong, and the springs, named by body, went with it; in 13·2 one actuator did too.

`experiments/s8r_reading_check.py` rebuilds each layout from the same named random streams and reads it as S8r did, then with one thing changed: the hidden body's own readings (noisy as any sensed body's) in place of its completion, an oracle no reading has, which isolates the completion; four times the runs (80 training runs drawn afresh from the same streams, not S8r's twenty and sixty more); and both together. It reproduces the run's marks and residual directions in all nine layouts."""

S8R_SAYS = r"""## What this says

**With its directions read by stiffness, the sentinel passes its three graded expectations, two of them by the narrowest margin the counts allow.** On nine layouts no stage had seen, it read the directions right in all nine (S8: 5 of 9) and the whole structure in 7 (S8: 5). Where it read right, it predicted exactly as the graph told the structure (ratio 1.000) and kept 99.9% to 100% of LQG's gain. Transfer fails, as registered.

| Registered | Needed | S8r | |
|---|---|---|---|
| (1) Directions right; the count, bodies, springs and actuators all exact | ≥ 8 of 9; ≥ 7 of 9 | 9 of 9; 7 of 9 | holds |
| (2) Prediction: scratch's excess within 1.25 times the told graph's | ≥ 7 of 9 | 7 of 9 | holds |
| (3) Goals: at least 90% of LQG's gain for both goals | ≥ 7 of 9 | 9 of 9 (worst 94.6%) | holds |
| (4) Transfer, graded as in S8 | expected to fail | fails (median 0 runs; at least 6 to pass) | as expected |

S8's medians, beside them: prediction 1.000 (S8: 1.000) and goals 99.99% for the lower goal (S8: 99.6%), both holding as in S8.

**The new reading fixed what it was built to fix.** Every misread in S8 began with the directions; here none did. The bodies came out right in 7 of 9, the springs in 7 and the actuators in 8, and the count held at one hidden body in all nine.

**The misses moved one step down the reading, to the pairing, and they have two different causes** (the check above):

- **13·2 is the completion's.** It reads right when the hidden body's own readings replace its completion: the true pairing's margin goes from 1.05 to 0.12 (below 1 the true pairing wins). S8's misreads came from the completion too (S9c's check). Its hidden body's weaker residual direction is the lowest of the nine, 4.93 times the noise.
- **12·1 is a near tie that more evidence settles.** Given the hidden body, it stays at 1.11. With four times the runs it turns, barely, at 0.92.

Both changes together read all nine layouts. Each alone reads 8 of 9; with four times the runs, 13·2's margin grows to 1.66.

**Misread, the sentinel still plans well.** In the two misread layouts it predicted at 2.41 and 2.20 times the exact partial filter's error (S8's misreads: 2.5 to 3.3 times) and kept 94.6% and 96.1% of LQG's gain (S8's: 71% to 87%).

**Told the structure, the graph sometimes predicts less well than it should.** In 12·1 and 14·2 the graph told the structure sat 18.5% and 16.1% above the exact partial filter, as it did in three of S8's layouts (above 17%; there S2a and S3 alone cost 1.1% and 2.0%). Why is still not known.

**Transfer fails as registered.** On two runs (one fitted), the reading counted no hidden body or kept no spring in 6 of 9 layouts. In the other three, the carried readout's error was 7.3 to 5,800 times the exact partial filter's. With four runs, scratch needs a median of 4 to match what the carried readout reaches, so carrying the readout saves nothing.

**What this changes.** The reading is now right wherever S8's directions failed. The next weak link is the pairing, and S8r's check names what turns it: a better completion of the hidden body (13·2) or more evidence (12·1). The same two levers turned S9c's pairing failures with friction. Nothing is registered for them: by Noah's call of 7 Dec, what follows S8r is basic predictive coding (the research plan's Part 4, proposed for his review).

**The limit, up front.** Three seeds, nine layouts, one noise level. 7 of 9 is the narrowest pass the counts allow, so one layout either way changes the verdict on (1) and (2). The check reads the structure only: the springs need the graph learned and are left out. Its four times the runs were drawn afresh rather than S8r's twenty plus sixty more.

## Next

- **Part 4 (proposed): the network runs itself.** Basic predictive coding on S8's band, then sensor ablation toward a narrow band. The design is in the research plan for Noah's review; `experiments/s2a_relax_check.py` checked its inference step on S2a's setting.
- **Possible, not registered:** the pairing's two levers, a completion that uses the dynamics and more runs before reading.

## Log

- **7 to 8 Dec, S8r**: seeds 12 to 14 from `0ac5824` (the S8r checkout), started at 20:26 on 7 Dec after S9c ended. Chunk restarts at 21:30, 23:04 and 00:33 each resumed from the settings already saved. S8r ended at 01:32 on 8 Dec.
- **8 Dec, after the run**: `experiments/s8r_reading_check.py` read every layout four ways (about twenty seconds) and reproduced the run's marks; from the commit that adds it."""

NOTEBOOKS = {"s0_edges": s0, "s1_springs": s1, "s2_hidden": s2, "s2b_learn_hidden": s2b, "s3_pushes": s3,
             "s4_transfer": s4, "s4b_kinds": s4b, "s5_scratch": s5, "s6_narrow": s6, "s7a_sampling": s7a, "s7b_horizons": s7b,
             "s7_goals": s7, "s7d_seek": s7d, "s8_sentinel": s8,
             "s9a_fits": s9a, "s9b_damped": s9b, "s9c_sentinel": s9c, "s8r_sentinel": s8r}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="notebooks to build (default: all)")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--html", action="store_true")
    a = ap.parse_args()
    build(STUDY, NOTEBOOKS, a.names, a.execute, a.html)
