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
        md("<!-- S0_SAYS -->"),
        code("F.log(runs)"),
    ]


S0_HEADLINE = r"""import numpy as np
qs = F.levels(runs)
qm, qq = qs
e = lambda m, q: 100 * float(np.median(F.s0_excess(runs, q, m)))
rat = lambda m, q: float(np.median(F.s0_ratio(runs, q, m)))
fmt = lambda x: viz.fmt(x, 2) + "%"
F.say(f"Over nine layouts, the true axes leave {fmt(e('true', qm))} more error variance than the exact Kalman filter "
      f"at the main level and {fmt(e('true', qq))} at the quietest (medians); Part 1, given the sheaf, "
      f"{fmt(e('part1', qm))} and {fmt(e('part1', qq))}. Learned as in G4: {fmt(e('adam', qm))} and "
      f"{fmt(e('adam', qq))}, {viz.fmt(rat('adam', qm), 2)} and {viz.fmt(rat('adam', qq), 2)} times the true axes "
      f"(median of the per-layout ratios). Refined on the same runs: {viz.fmt(rat('adam_refine', qm), 2)} and "
      f"{viz.fmt(rat('adam_refine', qq), 2)}. Cross-fitted over all 20 runs: {viz.fmt(rat('crossfit', qm), 2)} and "
      f"{viz.fmt(rat('crossfit', qq), 2)}; refined too: {viz.fmt(rat('crossfit_refine', qm), 2)} and "
      f"{viz.fmt(rat('crossfit_refine', qq), 2)}.")"""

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
            "actual": f"{100 * ch:.1f}% ({viz.fmt(rat('adam', qm), 2)} → {viz.fmt(rat('adam_refine', qm), 2)})",
            "tolerance": "—", "status": "in" if ch < 0.10 else "out"})
rep.append({"characteristic": "Cross-fitting: learned ÷ true at the main level (median)", "nominal": "≤ 1.2",
            "actual": viz.fmt(rat("crossfit", qm), 2), "tolerance": "—",
            "status": "in" if rat("crossfit", qm) <= 1.2 else "out"})
chc = abs(rat("crossfit_refine", qm) / rat("crossfit", qm) - 1)
rep.append({"characteristic": "Refining the cross-fitted edges changes learned ÷ true (main, median)",
            "nominal": "little (< 10%, as for G4's)", "actual": f"{100 * chc:.1f}% ({viz.fmt(rat('crossfit', qm), 2)} → "
            f"{viz.fmt(rat('crossfit_refine', qm), 2)})", "tolerance": "—", "status": "in" if chc < 0.10 else "out"})
rep.append({"characteristic": "Cost predicted spring by spring against actual (adam, 18 settings)", "nominal": "r ≥ 0.8",
            "actual": viz.fmt(r_adam, 2), "tolerance": "—", "status": "in" if r_adam >= 0.8 else "out"})
viz.inspection_report(rep, title="S0 against its registered expectations")"""


NOTEBOOKS = {"s0_edges": s0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="notebooks to build (default: all)")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--html", action="store_true")
    a = ap.parse_args()
    build(STUDY, NOTEBOOKS, a.names, a.execute, a.html)
