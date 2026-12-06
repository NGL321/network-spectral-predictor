"""Build the G series' presentation notebooks (Part 2: the predictive graph), then execute and export.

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
TAG = ("*G series of network-spectral-predictor · Part 2, the predictive graph: every vertex and edge a reservoir that "
       "predicts its own next state · actual = generated world, nominal = prediction*")
PART1 = ("Part 1 ended with one designed tank per body and one shared readout looking across the graph through the "
         "sheaf: within 0.6% of the exact Kalman filter's error variance at the main noise level and 4.0% at the "
         "quietest (R1w), up to 64 steps ahead within a few percent (R2), carried to unseen layouts almost free. But "
         "the sheaf was given, not learned, and the graph lived only in the readout. N1 showed ReLU hinges help only "
         "where the world bends.")
IMPORTS = "from nsp import config, viz"

G1_QUESTION = r"""## The question

**The world** is R1's, on R1's layouts and runs (the same named random streams): spherical pendulums on springs that pull only along their own axes, small swings, only the tilts measured with sense noise $\sigma$ (1% of the swing), and random jolts to the rates. The best possible predictor is the exact Kalman filter, and scores are, as in Part 1, error variance on the clean next tilt over the exact filter's.

**The predictive graph.** Every body is a vertex clamped to its reading $y_v(t)$. Every spring is served by edge nodes that read both of its ends. One tick, edges first:

$$\underbrace{s_j=P^a_jy_a+P^b_jy_b}_{\text{project (learned)}}\ \to\ \underbrace{c_j(t)=W_ec_j(t-1)+U_e\operatorname{onoff}(s_j)}_{\text{edge reservoir (fixed)}}\ \to\ \underbrace{\hat s_j(t+1)=R_e^{\top}f_j(t)}_{\text{its own next state}}\ \to\ \underbrace{m_b=\textstyle\sum_jE^b_j\hat s_j}_{\text{embed, sum (learned)}}$$

$$\underbrace{c_v(t)=W_vc_v(t-1)+U_v\operatorname{onoff}\big([y_v;m_v]\big)}_{\text{vertex reservoir (fixed): its reading and its edges' predictions}}\ \to\ \underbrace{\hat y_v(t+1)=R_v^{\top}f_v(t)}_{\text{its own next reading}}$$

with $\operatorname{onoff}(z)=[\max(0,z);\max(0,-z)]$ an ON/OFF pair of ReLUs (it loses nothing: ON − OFF = $z$), $f=[\operatorname{onoff}(c);1]$ what a readout sees, $P$ an edge's projections of its two ends, $E$ its embedding into its target, $R$ a readout. Readouts are solved in closed form on each node's own error; projections and embeddings learn from the vertices' error on held-out training runs, starting from a closed-form conditional fit (the walkthrough of Part 2, Part 6). The walkthrough derives every piece.

**Graphs compared** (all on the true springs unless noted; every reservoir a copy of R1w's designed tank, one readout per family, unless noted):

| Variant | What changes |
| --- | --- |
| vertex | no edges: each vertex's own reading only |
| free | two edge nodes per spring, $u\to v$ and $v\to u$, each writing its target only |
| pair | one edge node per spring, writing both ends, one learned embedding per end |
| tied | as pair, each embedding its end's projection transposed: the sheaf's return path |
| free_bilinear | free, plus a product channel $(Q^ay_a)\odot(Q^by_b)$ per edge |
| free_allpairs | free, on every pair of bodies: do the springs stand out? |
| free_leaky | free, with dense leaky random reservoirs (128 units per vertex, 32 per edge, plus two input taps) |
| free_local | free, every node its own readout instead of one per family |

**References on the same data:** the exact Kalman filter; Part 1's shared tank readout through one and two hops of the given sheaf; and *perfect edges*: the vertex tank fed the true spring pull, $L_{\mathcal F}\,y$, instead of learned messages.

**Decisions made before the run, on seed 9 (which G1 does not use).** With perfect edges, a vertex built on random dense reservoirs left 10 to 14 times the exact filter's error variance (64 units) and 2 to 3 times (256); leaky random reservoirs 8–16% more (main level) and 55–150% more (quietest, erratic between draws); the designed tank 3.9–4.7% and 24–26%. So the default reservoir is the tank, and leaky random is a variant. Per-node readouts paid about 20% for their own fitting noise, so one readout serves each family, and per-node is a variant. An edge must read the difference across its spring: with a shared readout, each body's own spring axes can only arrive through its edges (reading only the source left 58–77% more even along the true axes). With true axes, free, pair and tied edges reached the perfect-edges bound at the main level on seed 9 (the quietest was not checked before the run; G1s measures both on G1's layouts). And the prediction proved sharply sensitive to the edges' axes: a quarter of a degree doubled the excess. Pairwise covariances started the edges at random angles; a joint conditional fit found them to about 0.3°, and gradient refinement to below 0.1°. So learning is a closed-form start, then 60 gradient steps.

**Predictions**, sent before the run (for the architecture as first described; the decisions above came after, on seed 9): every edge configuration beats vertices alone by a wide margin (pass: halves its excess, at both levels); free edges land within 10% of the exact filter at the main level; learned edges align with their springs (pass: median under 5°); bilinear ties lifted in a linear world (pass: within ±25% of its excess); on all pairs, the springs stand out at AUROC ≥ 0.9."""


def g1():
    return [
        md(f"""# G1 · The predictive graph, memory only
{TAG}

Part 2 opens. Every pendulum becomes a vertex clamped to its sense, every spring one or two edge nodes, and every node, vertex or edge, gets a fixed reservoir and a readout that predicts its own next state. The edges' predictions feed the vertices' memories. G1 asks the first question of any rebuild: on the same data, how close does it come to the best possible predictor, and to Part 1?"""),
        headers("Part 2, first rung: the flat model rebuilt as a predictive graph (vertices clamped to their senses, "
                "edges as nodes, a fixed reservoir and a self-predicting readout at every node), on Part 1's linear "
                "world and data, in its memory role only.", PART1,
                "Everything about the graph learned, in an architecture where every node predicts its own next state, "
                "so that it can later sample, be clamped and learn by predictive coding, and bend, at Part 1's "
                "accuracy.",
                "Eight graphs on R1's layouts and runs, against the exact Kalman filter, Part 1's readouts and perfect "
                "edges. Every edge starts from a closed-form conditional fit and is refined by the gradient of the "
                "vertices' error."),
        setup_cell("g1", IMPORTS),
        code('F.ledger("g1")'),
        md(G1_QUESTION, slide=True),
        code('runs = F.ensure_results("g1")\nsigma = runs[0]["metrics"]["sigma"]'),
        md("## The headline", slide=True),
        code("F.g1_gap(runs);"),
        code("F.g1_table(runs)"),
        code(G1_HEADLINE),
        md("## Learning the edges", slide=True),
        code("F.g1_learning(runs);"),
        code("F.g1_axes(runs);"),
        code(G1_LEARNING),
        md("## How precisely the edges must point", slide=True),
        code('sruns = F.ensure_results("g1s")\nF.g1s_sensitivity(sruns);'),
        code(G1_SENS),
        md(REACH_INTRO, slide=True),
        code("F.g1_reach(runs, sruns);"),
        code("F.g1_forms_table(runs, sruns)"),
        code(G1_REACH),
        md("## Wiring every pair", slide=True),
        code("F.g1_graph(runs);"),
        code(G1_GRAPH),
        md("## Gradient refinement", slide=True),
        code("F.g1_curves(runs);"),
        md("## One run, up close", slide=True),
        code("F.g1_example(runs, sigma);"),
        md("## Inspection report", slide=True),
        code(G1_REPORT),
        md(G1_SAYS),
        code("F.log(runs + sruns)"),
    ]


G1_HEADLINE = r"""import numpy as np
qs = F.levels(runs)
qm, qq = (q for q in sorted(qs, reverse=True))
e = lambda m, q: 100 * F.median_excess(runs, q, m)
fmt = lambda x: viz.fmt(x, 2) + "%"
F.say(f"On R1's layouts and runs, free edges leave {fmt(e('free', qm))} more error variance than the exact Kalman filter "
      f"at the main level and {fmt(e('free', qq))} at the quietest (medians over layouts). Part 1's shared tank readout "
      f"leaves {fmt(e('tank_shared1', qm))} and {fmt(e('tank_shared1', qq))} through one hop of the given sheaf, "
      f"{fmt(e('tank_shared2', qm))} and {fmt(e('tank_shared2', qq))} through two. Perfect edges (the true spring pull "
      f"fed to the same vertex tank and readout) leave {fmt(e('oracle_edges', qm))} and {fmt(e('oracle_edges', qq))}: the mark "
      f"for this vertex and readout, one hop per tick. Vertices alone: {fmt(e('vertex', qm))} and {fmt(e('vertex', qq))}.")
F.say("Edge configurations, main and quietest level: " + "; ".join(
      f"{F.NAMES[m]} {fmt(e(m, qm))} and {fmt(e(m, qq))}" for m in ("free", "pair", "tied", "free_bilinear",
                                                                   "free_allpairs", "free_leaky", "free_local")) + ".")"""

G1_LEARNING = r"""start = lambda m, q: 100 * np.median([row["variants"][m]["start_over_exact"] - 1 for row in F.rows(runs, q)])
ang = lambda m, q, key: np.median([row["variants"][m][key]["Pa"]["median"] for row in F.rows(runs, q)])
F.say("What each stage of edge learning gives (free edges, main and quietest level): the closed-form start leaves "
      f"{fmt(start('free', qm))} and {fmt(start('free', qq))}, gradient refinement {fmt(e('free', qm))} and "
      f"{fmt(e('free', qq))}. The source projections sit a median {viz.fmt(ang('free', qm, 'start_axis_error_deg'), 2)}° "
      f"and {viz.fmt(ang('free', qq, 'start_axis_error_deg'), 2)}° off their springs' axes at the start, "
      f"{viz.fmt(ang('free', qm, 'axis_error_deg'), 2)}° and {viz.fmt(ang('free', qq, 'axis_error_deg'), 2)}° after.")"""

G1_SENS = r"""srows = [row for r in sruns for row in r["metrics"]["rows"]]
sq = lambda q: [row for row in srows if float(row["q"]) == float(q)]
at = lambda q, key, deg: 100 * np.median([row[key][row["angles"].index(deg)] for row in sq(q)])
F.say("With free edges along the true axes the graph leaves " + " and ".join(
      f"{fmt(at(q, 'turn_P', 0))} at the {F.level_name(runs, q)} level" for q in (qm, qq)) +
      ". Turning every edge's projections by a quarter of a degree "
      "gives " + " and ".join(fmt(at(q, 'turn_P', 0.25)) for q in (qm, qq)) + "; by one degree, " +
      " and ".join(fmt(at(q, 'turn_P', 1)) for q in (qm, qq)) + "; turning the embeddings instead costs less: " +
      " and ".join(fmt(at(q, 'turn_E', 1)) for q in (qm, qq)) + " at one degree. An edge reading only its source, "
      "along the true axis, leaves " + " and ".join(fmt(100 * np.median([row['source_only'] for row in sq(q)]))
                                                     for q in (qm, qq)) + ".")
F.say("What the edges pass on, along the true axes: their predicted next state (as in G1) leaves " +
      " and ".join(fmt(at(q, 'turn_P', 0)) for q in (qm, qq)) + "; their current state instead, " +
      " and ".join(fmt(100 * np.median([row['current_state'] for row in sq(q)])) for q in (qm, qq)) +
      "; the exact pull (perfect edges), " + " and ".join(fmt(e('oracle_edges', q)) for q in (qm, qq)) + ".")"""

REACH_INTRO = r"""## Reach, and the readout's size

Two things separate G1's graph from Part 1's readout besides learning the edges, and G1s prices both with perfect edges (the true spring pull, as above), so that learning is out of the picture.

**Reach.** While the senses are clamped, an edge reads its ends' readings, so a vertex hears its neighbours and never their neighbours: one hop per tick, and no more. Part 1's best readout looked two hops out. G1s feeds the vertex tank the true pull through one, two and three hops ($L_{\mathcal F}y$, $L_{\mathcal F}^2y$, $L_{\mathcal F}^3y$), and once with the second hop a tick late: how it would arrive if edges also read their ends' memories, which hold those ends' own messages.

**The readout's size.** G1's vertex readout is shared by every vertex, but it sees each vertex whole: both directions' readings and messages, through ON/OFF pairs on the input and on the states, so $2\times(8\text{ channels}\times14\text{ states})+1=225$ features for each of 2 outputs, 450 numbers. Part 1's readout was one weight per tank feature, the same for both directions: 28 numbers through one hop. Every number a readout fits from data costs prediction error, and the best filter's own error is small (a few percent of the sense noise's variance in the quietest world), so the excess over it is where a readout's fitting noise shows. G1s reads the same perfect pulls out four ways: whole vertices or split ones (each vertex as two copies of one column, one per tilt direction, one readout for every direction of every vertex), each with or without the ReLU pairs. Split and linear is Part 1's form."""

G1_REACH = r"""rr = lambda q, key: 100 * np.median([row["reach"][key] for row in sq(q)])
F.say("Perfect edges through G1's readout, main and quietest level (medians over layouts): " + "; ".join(
      f"{F.REACH[k]} {fmt(rr(qm, k))} and {fmt(rr(qq, k))}" for k in ("whole/1", "whole/2", "whole/2late", "whole/3")) +
      f". Part 1's readout on the given sheaf: {fmt(e('tank_shared1', qm))} and {fmt(e('tank_shared1', qq))} through one "
      f"hop, {fmt(e('tank_shared2', qm))} and {fmt(e('tank_shared2', qq))} through two.")
F.say("The same perfect edges read out in Part 1's form (split, no ReLU pairs): " + " and ".join(
      f"{fmt(rr(qm, k))} and {fmt(rr(qq, k))} through {F.REACH[k]}" for k in ("split_linear/1", "split_linear/2")) +
      "; split with the ReLU pairs kept (G1b's form): " + " and ".join(
      f"{fmt(rr(qm, k))} and {fmt(rr(qq, k))} through {F.REACH[k]}" for k in ("split/1", "split/2")) + ".")"""

G1_GRAPH = r"""au ={q: [row["variants"]["free_allpairs"]["auroc"] for row in F.rows(runs, q)] for q in qs}
F.say("With every pair wired, cutting a spring's edges costs the vertices more than cutting a non-spring's at AUROC " +
      " and ".join(f"{np.median(au[q]):.2f} (median; layouts {', '.join(f'{a:.2f}' for a in au[q])}) at the "
                   f"{F.level_name(runs, q)} level" for q in (qm, qq)) +
      ". Part 1's transfer entropy between tanks reached 1.00 conditioned on the rest and 0.75 pairwise (R1).")"""

G1_REPORT = r"""edge_variants = ("free", "pair", "tied", "free_bilinear", "free_allpairs", "free_leaky", "free_local")
halves = {m: all(e(m, q) <= 0.5 * e("vertex", q) for q in qs) for m in edge_variants}
rep = [{"characteristic": "Every edge configuration halves vertices-alone's excess, at both levels",
        "nominal": "all", "actual": f"{sum(halves.values())} of {len(halves)}", "tolerance": "—",
        "status": "in" if all(halves.values()) else "out"},
       {"characteristic": "Free edges over the exact filter, main level (median)", "nominal": "≤ 10%",
        "actual": fmt(e("free", qm)), "tolerance": "10%", "status": "in" if e("free", qm) <= 10 else "out"},
       {"characteristic": "Free edges' source projections off their springs' axes (median, main level)",
        "nominal": "< 5°", "actual": f'{ang("free", qm, "axis_error_deg"):.3f}°', "tolerance": "5°",
        "status": "in" if ang("free", qm, "axis_error_deg") < 5 else "out"}]
ratio = {q: e("free_bilinear", q) / e("free", q) for q in qs}
rep.append({"characteristic": "Bilinear ÷ lifted excess (worst level)", "nominal": "0.8 to 1.25",
            "actual": f"{max(ratio.values(), key=lambda r: abs(np.log(r))):.2f}", "tolerance": "±25%",
            "status": "in" if all(0.8 <= r <= 1.25 for r in ratio.values()) else "out"})
rep.append({"characteristic": "All pairs: springs against the rest (median AUROC, worse level)", "nominal": "≥ 0.9",
            "actual": f"{min(np.median(au[q]) for q in qs):.2f}", "tolerance": "—",
            "status": "in" if min(np.median(au[q]) for q in qs) >= 0.9 else "out"})
viz.inspection_report(rep, title="The predictive graph in its memory role, 1 seed × 3 layouts × 2 levels")"""

G1_SAYS = r"""## What this says

**Correction, 5 December (G3d).** Perfect edges in this notebook, G1's and G1s's, solved their readout with a fixed ridge (10⁻⁸ of the features' mean power), while the learned graphs chose theirs on held-out runs. Given the same choice (G3d, on these layouts and runs), perfect edges into split vertices do better at the quietest level: through two hops 4.5% instead of 6.6%, and in Part 1's readout form 3.3% instead of 5.0%, level with Part 1 itself (3.6%). G1's own readout barely moves (4.1% and 14% through two hops), and at the main level every number stays within a quarter of a point (there the chosen ridge does slightly worse: choosing on four held-out runs costs a little). The text below is kept as it ran; its conclusion grows stronger: fed perfect edges, Part 1's readout form inside Part 2's split vertices matches Part 1.

**The graph works, and it is learned.** Every edge configuration at least halves the excess of vertices alone, which leave 193% and 675% more error variance than the exact filter (main and quietest level). The edges are learned from data, not given: the closed-form conditional fit points them within about 0.6° of their springs, and the gradient of the vertices' error takes them to 0.08° (main) and 0.04° (quietest). Four of the five registered predictions hold; the fifth, finding the springs among all pairs, fails in the quietest world.

**On identical data, Part 2 is behind Part 1.** Free edges leave 8.2% (main) and 39% (quietest); Part 1's readout, with the sheaf given, leaves 1.9% and 20% through one hop, 0.6% and 3.6% through two. G1s takes the gap apart with perfect edges, so that learning is out of the picture:

- *Reach.* Clamped senses give one hop per tick. Through G1's readout a second hop is worth nothing at the main level (3.9% either way) but takes the quietest from 23% to 14%, and arriving a tick late costs nothing. A third hop adds more readout than information.
- *The readout's size.* Through two hops, G1's readout (674 numbers) leaves 3.9% and 14%; split vertices, ReLU pairs kept (169), 1.2% and 6.6%; Part 1's form (43), 0.66% and 5.0%, near Part 1's own 0.6% and 3.6%.
- *What an edge passes on.* G1's edges embed their predicted next state. Along the true axes that leaves 5.2% and 33%, against 3.9% and 23% for the exact pull. Passing their current state instead leaves 4.1% and 23%, as good as the exact pull: a prediction fitted to the edge's own next state filters away part of what its vertex needs, most of all in the quiet world.
- *Learning the axes.* From the true axes to the learned ones costs 5.2% → 8.2% and 33% → 39%. The prediction is that sensitive: turning every edge a quarter of a degree off its spring leaves 10% and 79%.

So nothing in the architecture holds Part 2 below Part 1: with perfect edges reaching two hops and Part 1's readout form, its vertex comes within 1.3 points of Part 1's own numbers. What separates them are choices, each now priced: reach, the readout's size, what an edge passes on, and the precision of the learned axes.

**The configurations.** Tied edges, the sheaf's own return path, do best at both levels (6.4% and 37%) and learn the fewest numbers (32): the symmetric wiring is the most data-efficient. Pair and free follow closely. Bilinear edges tie lifted ones (1.10× and 1.09× the excess), as a linear world says they must. Per-node readouts cost 3.3× and 2.1× the excess of shared ones: copies of one column are what makes the data enough. Leaky random reservoirs cost 1.5× and 2×, and broke down on one of the six settings (5,539%), where the held-out runs chose the smallest ridge on the grid.

**All pairs.** With every pair wired, cutting a spring's edges costs the vertices more than cutting a non-spring's at AUROC 0.93, 1.00 and 1.00 at the main level, but 0.64, 0.70 and 1.00 in the quietest world, where the spring edges end up 20° off their axes (median) and the extra edges cost accuracy (46% and 285%). Part 1's transfer entropy between tanks, conditioned on the rest, found every spring (R1). Learning the edges of a given graph works; finding the graph among all pairs does not yet, in a quiet world.

## Next

- **G1b, split vertices**: G1's graphs with a readout a quarter the size, each vertex two copies of one column (its own notebook).
- **Closing the loop**: edges that also read their ends' memories, which hold those ends' own messages, so a second hop arrives a tick later.
- **What edges pass on**: their current state beside their prediction.
- **All pairs, pruned**: cut the pairs whose edges are worth least, then refit.
- **G2**: the same graph as a sampler (its own notebook).

## Log

- **4 Dec, the only run**: 1 seed × 3 layouts × 2 levels, 81 minutes on 2 cores. After its first setting was seen (layout 0, quietest), and while the rest ran, G1s was extended with reach, the readout's four forms and the current-state check, and G1b was added, its split readout checked on seed 9 first.
- The parameter counts in the table above are counted from the architecture: the run's own counts read a tank's Fourier kernel as its size (fixed in `count_parameters`).
- The true-axes note under *The question* rested on seed 9 at the main level. On G1's layouts, true-axis edges leave more than the exact pull at both levels (G1s)."""

G1B_NOW = ("G1: the predictive graph works and learns its edges from data to within 0.08° of the springs, but on "
           "Part 1's data its free edges leave 8.2% (main) and 39% (quietest) more error variance than the exact "
           "Kalman filter, against Part 1's 0.6% and 3.6% with the sheaf given. G1s priced the difference with perfect "
           "edges: through two hops, G1's readout (674 numbers) leaves 3.9% and 14%, a split one (169) 1.2% and 6.6%.")

G1B_QUESTION = r"""## The question

**What changes: only the vertices' readout.** In G1 each vertex's reservoir reads its whole reading and message, both directions, and one readout shared by every vertex maps its 225 features to both directions' next readings: 450 numbers. Here each vertex is two copies of one column, one per tilt direction $i$:

$$\underbrace{c_{v,i}(t)=W\,c_{v,i}(t-1)+U\operatorname{onoff}\big([\,y_{v,i}(t);\ m_{v,i}(t)\,]\big)}_{\text{copy }(v,i)\text{: direction }i\text{ of its reading and of its message}}\quad\to\quad\underbrace{\hat y_{v,i}(t+1)=R^{\top}\big[\operatorname{onoff}(c_{v,i}(t));\,1\big]}_{\text{one readout }R\text{ for every vertex }v\text{ and direction }i}$$

so the readout has 113 numbers, and every row of every direction of every vertex fits the same weights. The ReLU pairs stay. In the world's frame a pendulum is the same in every direction, so its own dynamics need no terms across directions; what couples the directions (a spring pulls along its own axis) arrives through the message, $m_v=\sum_jE_j\hat s_j$, whose embedding the edge learns. The edges, their closed-form start and their gradient refinement are G1's, and each graph is rebuilt from G1's own random stream, so every score pairs with G1's on the same layout and runs.

**Why.** G1's notebook (*Reach, and the readout's size*) prices the readout with perfect edges: through the same pulls, G1's readout leaves far more than Part 1's form, and most of the difference is its size, not its ReLU pairs.

**Decided before the run.** The split readout was found with perfect edges on G1's layout 0 (no learned edges seen with split vertices), then checked on seed 9, which G1 does not use: through two hops, split vertices with ReLU pairs left 7.9% and 8.0% (quietest level, two layouts) and 1.0% and 1.5% (main level), against 14.6%, 15.9%, 4.1% and 6.0% for G1's readout; Part 1's form (split, no ReLU pairs) gave Part 1's own numbers.

**Predictions**, registered before the run: split free edges cut G1's free-edge excess by at least a quarter at the main level and do no worse at the quietest (medians over layouts); perfect edges into split vertices beat perfect edges into whole ones at both levels."""

G1B_HEADLINE = r"""import numpy as np
qs = F.levels(bruns)
qm, qq = (q for q in sorted(qs, reverse=True))
med = lambda r, q, m: 100 * F.median_excess(r, q, m)
fmt = lambda x: viz.fmt(x, 2) + "%"
F.say("Free edges, main and quietest level (medians over layouts): G1 " + f"{fmt(med(runs, qm, 'free'))} and "
      f"{fmt(med(runs, qq, 'free'))}, split {fmt(med(bruns, qm, 'free_split'))} and {fmt(med(bruns, qq, 'free_split'))}. "
      f"Tied: {fmt(med(runs, qm, 'tied'))} and {fmt(med(runs, qq, 'tied'))}, split {fmt(med(bruns, qm, 'tied_split'))} "
      f"and {fmt(med(bruns, qq, 'tied_split'))}. Perfect edges: {fmt(med(runs, qm, 'oracle_edges'))} and "
      f"{fmt(med(runs, qq, 'oracle_edges'))}, split {fmt(med(bruns, qm, 'oracle_split'))} and "
      f"{fmt(med(bruns, qq, 'oracle_split'))}. Part 1 through one hop: {fmt(med(bruns, qm, 'tank_shared1'))} and "
      f"{fmt(med(bruns, qq, 'tank_shared1'))}; through two: {fmt(med(bruns, qm, 'tank_shared2'))} and "
      f"{fmt(med(bruns, qq, 'tank_shared2'))}.")
ang = lambda r, m, q, key: np.median([row["variants"][m][key]["Pa"]["median"] for row in F.rows(r, q)])
F.say("Where the split free edges point (source projection off the spring's axis, median over edges, then layouts): "
      f"{viz.fmt(ang(bruns, 'free_split', qm, 'start_axis_error_deg'), 2)}° and "
      f"{viz.fmt(ang(bruns, 'free_split', qq, 'start_axis_error_deg'), 2)}° at the closed-form start, "
      f"{viz.fmt(ang(bruns, 'free_split', qm, 'axis_error_deg'), 2)}° and "
      f"{viz.fmt(ang(bruns, 'free_split', qq, 'axis_error_deg'), 2)}° after refinement (G1: "
      f"{viz.fmt(ang(runs, 'free', qm, 'axis_error_deg'), 2)}° and {viz.fmt(ang(runs, 'free', qq, 'axis_error_deg'), 2)}°).")"""

G1B_REPORT = r"""ratio = {q: F.median_excess(bruns, q, "free_split") / F.median_excess(runs, q, "free") for q in qs}
perf = {q: F.median_excess(bruns, q, "oracle_split") / F.median_excess(runs, q, "oracle_edges") for q in qs}
rep = [{"characteristic": "Split free edges ÷ G1's free edges, main level (median excess)", "nominal": "≤ 0.75",
        "actual": f"{ratio[qm]:.2f}", "tolerance": "0.75", "status": "in" if ratio[qm] <= 0.75 else "out"},
       {"characteristic": "Split free edges ÷ G1's free edges, quietest level (median excess)", "nominal": "≤ 1",
        "actual": f"{ratio[qq]:.2f}", "tolerance": "1", "status": "in" if ratio[qq] <= 1 else "out"},
       {"characteristic": "Perfect edges, split ÷ whole vertices (both levels)", "nominal": "< 1",
        "actual": ", ".join(f"{perf[q]:.2f}" for q in (qm, qq)), "tolerance": "1",
        "status": "in" if all(v < 1 for v in perf.values()) else "out"}]
viz.inspection_report(rep, title="Split vertices against whole ones, 1 seed × 3 layouts × 2 levels")"""

G1B_SAYS = r"""## What this says

**Correction, 5 December (G3d).** The perfect edges here solved their readout with a fixed ridge while the learned graphs chose theirs; given the same choice (G3d), perfect edges through one hop leave 2.5% and 21% into split vertices, as here, and 3.9% and 24% into whole ones (23% here), so this notebook's comparisons stand.

**A smaller readout helps wherever reach does not bind.** At the main level, split vertices improve every graph on every layout: free edges from 8.2% to 5.9%, pair from 7.9% to 5.3%, tied from 6.4% to 3.5%, perfect edges from 3.9% to 2.5%. Tied edges with split vertices are now within a factor of two of Part 1's one-hop readout (1.9%). In the quietest world they change almost nothing for learned edges (free 39% → 40%, tied 37% → 37%, each better on two layouts of three and worse on one), while perfect edges improve from 23% to 21%. There one hop is the binding limit: in G1s the split readout's large gain came with the second hop (21% → 6.6%).

**As registered:** free edges at the main level land at 0.73 times G1's excess (pass mark 0.75), perfect edges improve at both levels, and at the quietest level free edges miss "no worse" by 3% (1.03 times G1's), within the spread between layouts.

**Vertices alone get worse when split** (193% → 206%, 675% → 722%). A vertex alone can still use the coupling between its own two directions, which its springs' fixed axes create, and a split vertex cannot see it. With edges that coupling arrives in the messages, as the derivation assumed.

**The edges learn just as well.** The closed-form start and the gradient point the split graphs' edges as precisely as G1's: 0.08° and 0.03° after refinement.

So the split readout is worth keeping. It costs nothing where reach binds, removes a quarter to a half of the excess where it does not, and, by G1s, it is the readout that makes a second hop pay.

## Next

- **G3, the fixes together**: split vertices, edges that pass their current state beside their prediction, and the loop closed so that a second hop arrives a tick later.

## Log

- **4 Dec, the only run**, one thread, 43 minutes. Designed while G1 ran, after G1's first setting and a perfect-edge comparison of readouts on G1's layout 0 (now part of G1s); the split readout was checked on seed 9 before this run."""


def g1b():
    return [
        md(f"""# G1b · Split vertices: one small readout for every direction
{TAG}

G1's graphs, with one change: each vertex becomes two copies of one column, one per tilt direction, so one readout of 113 numbers serves every direction of every vertex, where G1's served whole vertices with 450. Everything else, edges and learning and data, is G1's."""),
        headers("Part 2, first rung, second look: the predictive graph with a readout the size of the data.",
                G1B_NOW,
                "Everything about the graph learned, in an architecture where every node predicts its own next state, "
                "at Part 1's accuracy.",
                "G1's four main graphs (vertices alone, free, tied and pair edges) and perfect edges, rebuilt from G1's "
                "random streams with split vertices, against G1 itself, the exact Kalman filter and Part 1."),
        setup_cell("g1b", IMPORTS),
        code('F.ledger("g1b")'),
        md(G1B_QUESTION, slide=True),
        code('runs = F.ensure_results("g1")\nbruns = F.ensure_results("g1b")'),
        md("## The headline", slide=True),
        code("F.g1b_pairs(runs, bruns);"),
        code("F.g1b_table(runs, bruns)"),
        code(G1B_HEADLINE),
        md("## Inspection report", slide=True),
        code(G1B_REPORT),
        md(G1B_SAYS),
        code("F.log(runs + bruns)"),
    ]


G3_NOW = ("G1 and G1b: learned edges leave 8.2% (free) and 6.4% (tied) more error variance than the exact Kalman filter at "
          "the main level, 5.9% and 3.5% with split vertices, and 37–40% at the quietest either way, against Part 1's 0.6% "
          "and 3.6% with the sheaf given. G1s traced what split vertices leave to reach (a vertex hears its neighbours, "
          "never theirs) and to edges that pass on their prediction rather than their state.")

G3_QUESTION = r"""## The question

**What changes.** Three things G1s and G1b priced, together. Each vertex is split (G1b). Each edge passes on its current state beside its prediction. And each edge also reads, through the same projections, the messages its two ends received a tick earlier from their own springs: a second hop. One tick, for edge $j$ with ends $a$ and $b$:

$$\underbrace{s^{(1)}_j(t)=P^a_jy_a(t)+P^b_jy_b(t)}_{\text{first hop: the readings}}\qquad\underbrace{n_v(t)=\sum_{j\text{ writing }v}E_j\,s^{(1)}_j(t)}_{\text{what vertex }v\text{ hears from its springs now}}\qquad\underbrace{s^{(2)}_j(t)=P^a_j\,n_a(t-1)+P^b_j\,n_b(t-1)}_{\text{second hop: what the ends heard, a tick late}}$$

The edge's reservoir reads both, $s_j=[\,s^{(1)}_j;\ s^{(2)}_j\,]$, and its readout predicts both, $\hat s_j(t+1)$. Each vertex copy $(v,i)$ then reads direction $i$ of its reading and of four messages, the current state and the prediction of each hop, all through the same embedding:

$$\underbrace{c_{v,i}(t)=W\,c_{v,i}(t-1)+U\operatorname{onoff}\Big(\big[\,y_{v,i};\ \underbrace{m^{(1)}_{v,i};\ \hat m^{(1)}_{v,i}}_{\text{first hop: now, next}};\ \underbrace{m^{(2)}_{v,i};\ \hat m^{(2)}_{v,i}}_{\text{second hop: now, next}}\,\big](t)\Big)}_{\text{the split vertex's reservoir, fixed}},\qquad m^{(h)}_v=\sum_jE_j\,s^{(h)}_j(t),\quad \hat m^{(h)}_v=\sum_jE_j\,\hat s^{(h)}_j(t+1)$$

**Why it should work.** For tied edges along the springs' axes ($P^a=n^{\top}/\sqrt2$, $P^b=-n^{\top}/\sqrt2$, $E=P^{\top}$) the first hop sends $\tfrac12L_{\mathcal F}\,y(t)$ and the second $\tfrac14L_{\mathcal F}^2\,y(t-1)$ (tested): the pull, and the pull on the pull, which G1s found worth as much a tick late as on time. Nothing new is learned: the second hop reuses each edge's projection and embedding, and the gradient of the vertices' error flows through both hops.

**Graphs compared** (all split vertices, every reservoir a copy of R1w's tank, closed-form start and gradient refinement as in G1):

| Variant | Edges | Sent | Hops |
| --- | --- | --- | --- |
| tied_both_2 | tied (the sheaf's return path) | current state and prediction | 2 |
| free_both_2 | free (two directed nodes per spring) | current state and prediction | 2 |
| tied_now_2 | tied | current state only | 2 |
| tied_both_1 | tied | current state and prediction | 1 |

**References on the same data:** the exact Kalman filter; Part 1 through one and two hops of the given sheaf; perfect edges into split vertices through one hop, and through two with the second a tick late (the true pulls; G1s's oracle). The last is what this design could do with its edges exact.

**Predictions**, registered before the run: (1) the published pass mark, tied edges with state and prediction through two hops within twice Part 1's two-hop excess at both levels, which we expect to fail, since perfect edges in this design leave about 1.3% and 6.5% (G1s); (2) learning costs at most 1.5 times perfect edges at the main level and 2 times at the quietest; (3) the second hop cuts the quietest excess to at most 0.6 times one hop's; (4) the prediction adds nothing beside the state (state and prediction at least 0.95 times state only, both levels); (5) tied edges do at least as well as free ones, both levels."""

G3_HEADLINE = r"""import numpy as np
qs = F.levels(runs)
qm, qq = (q for q in sorted(qs, reverse=True))
e = lambda m, q: 100 * F.median_excess(runs, q, m)
fmt = lambda x: viz.fmt(x, 2) + "%"
F.say("Medians over layouts, main and quietest level: " + "; ".join(
      f"{F.G3_NAMES[m]} {fmt(e(m, qm))} and {fmt(e(m, qq))}"
      for m in ("tied_both_2", "free_both_2", "tied_now_2", "tied_both_1", "perfect_2late", "perfect_1",
                "tank_shared2", "tank_shared1")) + ".")
ang = lambda m, q, key: np.median([row["variants"][m][key]["Pa"]["median"] for row in F.rows(runs, q)])
F.say("Where the tied edges point (projection off the spring's axis, median over edges, then layouts): "
      f"{viz.fmt(ang('tied_both_2', qm, 'start_axis_error_deg'), 2)}° and "
      f"{viz.fmt(ang('tied_both_2', qq, 'start_axis_error_deg'), 2)}° at the closed-form start, "
      f"{viz.fmt(ang('tied_both_2', qm, 'axis_error_deg'), 2)}° and {viz.fmt(ang('tied_both_2', qq, 'axis_error_deg'), 2)}° "
      "after refinement through both hops.")"""

G3_TRUE_INTRO = r"""## Learning, or the machinery?

Between learned edges and perfect ones sit two things: learning the axes, and the machinery itself (each edge's reservoir and readout, the embedding's scale, what is sent). G3s sets every edge of G3's graphs along its spring's true axis, learns nothing but the readouts, and so measures the machinery alone."""

G3_TRUE = r"""srows = [row for r in sruns for row in r["metrics"]["rows"]]
true = lambda m, q: 100 * np.median([row["true_axes"][m] for row in srows if float(row["q"]) == float(q)])
F.say("Tied edges, state and prediction, two hops, main and quietest level: learned " +
      f"{fmt(e('tied_both_2', qm))} and {fmt(e('tied_both_2', qq))}; along the true axes {fmt(true('tied_both_2', qm))} "
      f"and {fmt(true('tied_both_2', qq))}; perfect edges {fmt(e('perfect_2late', qm))} and "
      f"{fmt(e('perfect_2late', qq))}.")"""

G3_REPORT = r"""mark = {q: 2 * e("tank_shared2", q) for q in qs}
learn = {q: e("tied_both_2", q) / e("perfect_2late", q) for q in qs}
hop = e("tied_both_2", qq) / e("tied_both_1", qq)
pred = {q: e("tied_both_2", q) / e("tied_now_2", q) for q in qs}
rep = [{"characteristic": "Tied, state + prediction, 2 hops ÷ Part 1's two-hop excess (both levels)",
        "nominal": "≤ 2", "actual": ", ".join(f"{e('tied_both_2', q) / e('tank_shared2', q):.1f}" for q in (qm, qq)),
        "tolerance": "2", "status": "in" if all(e("tied_both_2", q) <= mark[q] for q in qs) else "out"},
       {"characteristic": "Learned ÷ perfect edges in the same design (main, quietest)", "nominal": "≤ 1.5, ≤ 2",
        "actual": f"{learn[qm]:.2f}, {learn[qq]:.2f}", "tolerance": "—",
        "status": "in" if learn[qm] <= 1.5 and learn[qq] <= 2 else "out"},
       {"characteristic": "Two hops ÷ one hop, quietest level (tied, state + prediction)", "nominal": "≤ 0.6",
        "actual": f"{hop:.2f}", "tolerance": "0.6", "status": "in" if hop <= 0.6 else "out"},
       {"characteristic": "State + prediction ÷ state only (tied, 2 hops; both levels)", "nominal": "≥ 0.95",
        "actual": ", ".join(f"{pred[q]:.2f}" for q in (qm, qq)), "tolerance": "—",
        "status": "in" if all(v >= 0.95 for v in pred.values()) else "out"},
       {"characteristic": "Tied ÷ free (2 hops, state + prediction; both levels)", "nominal": "≤ 1",
        "actual": ", ".join(f"{e('tied_both_2', q) / e('free_both_2', q):.2f}" for q in (qm, qq)), "tolerance": "1",
        "status": "in" if all(e("tied_both_2", q) <= e("free_both_2", q) for q in qs) else "out"}]
viz.inspection_report(rep, title="The fixes together, 1 seed × 3 layouts × 2 levels")"""

G3_SAYS = r"""## What this says

**Correction, 5 December (G3d).** Perfect edges here solved their readout with a fixed ridge (10⁻⁸ of the features' mean power), while the learned graphs chose theirs on the held-out runs. Given the same choice, perfect edges in this design leave 1.46% (main) and 5.0% (quietest) instead of 1.32% and 6.5%. So the registered ratio of learned to perfect edges is 1.84 and 1.77, not 2.03 and 1.36 (the verdict, out at the main level, stands), and the best learned graph is 1.3 times perfect edges at the quietest rather than level with them. Along the true axes the graph matches perfect edges because, sending its current state, it *is* this design: an edge's own reservoir is not on the vertex's path. G3d also revises *What is left* below. Part 1's readout form, fed perfect edges with the same ridge choice, matches Part 1 (0.60% and 3.3%), so at the main level the gap is the ReLU pairs (perfect edges 1.46% with them, 0.64% without) and learning (2.3% learned, 1.35% along the true axes). The learned edges' cost lies in the angle between each edge's two arms and their length ratio together, not in where they point.

**The second hop is what the quiet world needed.** With one hop, tied edges leave 26% more error variance than the exact filter at the quietest level (G1b's split tied edges: 37%). With the second hop, arriving a tick late, they leave 8.9% sending state and prediction, and 6.5% sending the state alone. At the main level the second hop takes 3.4% to 2.7% (2.3% state only).

**Sending the state is enough; the prediction only adds readout.** State and prediction leave 1.15 times (main) and 1.36 times (quietest) the excess of the state alone. The prediction carries nothing the vertex's own reservoir cannot make from the state, and its extra channels enlarge the vertex readout from 169 numbers to 281.

**As registered,** the published pass mark fails: the G3 graph leaves 2.7% and 8.9%, 4.5 and 2.4 times Part 1's 0.6% and 3.6%, against a mark of 2. Learning costs 2.0 times perfect edges at the main level (mark 1.5) and 1.4 times at the quietest (mark 2). The other three hold: the second hop (0.34 times one hop's excess at the quietest), the prediction's uselessness (1.15 and 1.36) and tied over free (0.64 and 0.54 times).

**The best learned graph,** tied edges sending the state alone through two hops, leaves 2.3% and 6.5%. In the quietest world that is within twice Part 1's excess (6.5% against 7.2%) and as good as perfect edges (6.5%); at the main level it is 3.9 times Part 1.

**What is left is at the main level, and it is two things.** The first is learning. Along the true axes (G3s) the two-hop graphs leave 1.4–1.5% at the main level and 5.0–6.4% at the quietest, so learning costs the tied graphs 1.6 to 1.9 times at the main level and 1.3 to 1.5 times at the quietest. The angle of the learned axes probably explains little of that: they sit 0.04–0.06° off, and in G1's graph turning every edge by 0.1° cost 1.24 times at the main level (G1s). Other things are learned too, among them the lengths of each edge's two projections, which must match for the edge to read the pure difference across its spring (a 1% mismatch leaks as much of one end's motion as a 0.6° turn). Which of them costs is not yet measured. The second is the readout's ReLU pairs. Even with exact axes the design stays at about two and a half times Part 1 at the main level, and G1s puts most of that remainder in the pairs, on the readout's input and on its states, which make it four times the size of Part 1's linear form: perfect edges through two hops leave 1.2% with them and 0.66% without.

**Tied beats free again, by more than before** (2.7% against 4.2%, 8.9% against 16%). Along the true axes the two do the same (1.4% and 6.0% tied, 1.5% and 6.4% free), so the difference is learning: free edges learn three times the numbers (96 against 32). Their source projections learn as well as tied edges' (0.08° and 0.02° off), but their projection of the end they write into does not improve (0.39° to 0.42° at the main level, 0.28° to 0.40° at the quietest), probably because that end's own reading stands in for it and little gradient reaches it.

## Next

- **The Part 2 baseline is now** tied edges, split vertices, the state alone, two hops.
- **Close the learning gap at the main level**: first find what in the learned edges costs it, by putting the true value back one part at a time (each map's angle, each edge's two lengths), then a longer or better-conditioned refinement aimed at that part. This needs the learned edges, which G3 did not keep; the next run saves them.
- **A readout that is linear unless the data says otherwise**: ON/OFF weights held together until the world bends, to remove the ReLU pairs' price in a linear world and keep them for one that bends.
- **Then the same graph where it matters**: in N1's world of large swings, and as a sampler (G2).

## Log

- **4 Dec, the only run**: 68 minutes, one setting at a time on both cores. A first attempt ran two settings at once and one was killed for memory (3.4 GB each against a 6 GB limit); the setting it had finished (layout 0, main level) matched this run exactly. G3s ran afterwards, 3 minutes."""


def g3():
    return [
        md(f"""# G3 · The fixes together: split vertices, current states, a second hop
{TAG}

G1 found the learned graph behind Part 1, and G1s and G1b took the gap apart. G3 puts the fixes together: split vertices, edges that pass on their current state beside their prediction, and a second hop that arrives a tick late, all learned from the data as in G1."""),
        headers("Part 2, first rung, third look: G1's graph with the three fixes G1s and G1b priced, together.",
                G3_NOW,
                "Everything about the graph learned, at Part 1's accuracy: within twice its two-hop excess at both "
                "levels.",
                "Tied and free edges with all three fixes, two ablations (no prediction in the message, no second "
                "hop), and perfect edges in the same design, on G1's layouts and runs."),
        setup_cell("g3", IMPORTS),
        code('F.ledger("g3")'),
        md(G3_QUESTION, slide=True),
        code('runs = F.ensure_results("g3")'),
        md("## The headline", slide=True),
        code("F.g3_gap(runs);"),
        code("F.g3_table(runs)"),
        code(G3_HEADLINE),
        md(G3_TRUE_INTRO, slide=True),
        code('sruns = F.ensure_results("g3s")\nF.g3_true_table(runs, sruns)'),
        code(G3_TRUE),
        md("## Inspection report", slide=True),
        code(G3_REPORT),
        md(G3_SAYS),
        code("F.log(runs + sruns)"),
    ]


G3D_NOW = ("G3: tied edges sending their current state through two hops leave 2.3% (main) and 6.5% (quietest) more "
           "error variance than the exact Kalman filter; the same graph along the true axes (G3s) 1.5% and 5.0%; Part 1, "
           "with the sheaf given, 0.6% and 3.6%. G1s's and G3's perfect edges solved their readout with a fixed ridge, "
           "while every learned graph chose its ridge on held-out runs.")

G3D_QUESTION = r"""## The question

**Two things to measure, on G3's layouts and runs.**

*The footing.* Every learned graph chooses its readouts' ridge on the four held-out training runs, then solves its readouts again on all twenty. G1s's and G3's perfect edges solved theirs once, with a fixed ridge of $10^{-8}$ times the features' mean power. A ridge that suits one set of features need not suit another: if the fixed one was too large for the perfect edges, every comparison with them flattered the learned graphs. Here every perfect-edge reference is solved both ways, with the fixed ridge (reproducing the published numbers) and with its ridge chosen from a finer grid exactly as the graphs choose theirs.

*What learning costs.* A tied edge $j$ on a spring with unit axis $\mathbf n_j$ (at angle $\theta_j$) reads its two ends through two arms,

$$\underbrace{P^a_j=a_j\,\mathbf u(\theta_j+\delta^a_j)}_{\text{arm on end }a},\qquad \underbrace{P^b_j=-\,b_j\,\mathbf u(\theta_j+\delta^b_j)}_{\text{arm on end }b},\qquad \mathbf u(\phi)=\begin{bmatrix}\cos\phi\\ \sin\phi\end{bmatrix}^{\!\top}$$

with $a_j,b_j$ the arms' lengths and $\delta^a_j,\delta^b_j$ their angles off the axis. The edge's overall size is divided out (`nsp.pgraph.projections`), so three numbers per edge remain:

$$\underbrace{\tfrac12(\delta^a_j+\delta^b_j)}_{\text{common angle}},\qquad \underbrace{\delta^a_j-\delta^b_j}_{\text{relative angle}},\qquad \underbrace{a_j/b_j}_{\text{length ratio}}$$

Along the true axes all three are at their true values, $0$, $0$ and $1$, and the edge reads the pure difference across its spring, $\mathbf n_j^{\top}(y_a-y_b)$ up to scale. G3 did not keep its learned edges, so G3d trains G3's best graph again on G3's streams (it reproduces G3's run), keeps the edges, and puts the true value of each part back, alone and in every combination, choosing the ridge afresh each time. All three put back is the true-axis graph.

**Expectations written down before the run** (a diagnosis has no pass mark): (a) with their ridge chosen like the graphs', perfect edges do better at the quietest level, where a quick check on G3's data had already shown it; (b) the length ratio carries most of the learning cost, since a 1% mismatch leaks as much of one end's motion as a 0.6° turn, while the learned angles, 0.04–0.06° off, should cost little by G1s's sensitivity curve (G3's notebook)."""

G4_NOW = ("G3d, every ridge chosen the same way: G3's best learned graph leaves 2.3% (main) and 6.5% (quietest), the "
          "same graph along the true axes 1.35% and 4.8%, perfect edges in G3's design 1.46% and 5.0%, the same perfect "
          "edges read linearly 0.64% and 3.3%, and Part 1 0.60% and 3.6%. At the main level the gap is the readout's ReLU "
          "pairs (about 0.8 points) and learning (about 1.0); the two parts of a learned edge that break a spring's "
          "action and reaction, the angle between its arms and their length ratio, carry about four fifths of the "
          "learning cost there.")

G4_QUESTION = r"""## The question

**Two changes, from G3d's diagnosis, priced alone and together.**

*A readout linear unless the world bends.* A tank fed an ON/OFF pair holds, per state, its response $S^+$ to the ON half of its input and $S^-$ to the OFF half. The readout's features are rewritten in a basis that puts the linear part first (walkthrough Part 3), and the two blocks get their own ridges:

$$\underbrace{\big[\,S^+-S^-,\ 1\,\big]}_{f_{\text{lin}}:\ \text{ridge }\lambda}\qquad\underbrace{\big[\,S^++S^-,\ |S^+|,\ |S^-|\,\big]}_{f_{\text{bend}}:\ \text{ridge }\mu}\qquad\mu\in\{10^{-8},10^{-6},10^{-4},10^{-2},1,\infty\}$$

Both are chosen together on the held-out training runs; at $\mu=\infty$ the readout is linear. Every readout of a graph (vertices and edges) is built this way. It can express exactly what G3's readout can; only the price of bending changes.

*Difference edges.* A tied edge whose two ends share one map, $P^b_j=-P^a_j$: it reads only the difference across its spring, as the sheaf's coboundary does, so a uniform shift of both ends sends nothing (action and reaction), with half a tied edge's numbers (16 for the 8 springs, against 32). It starts from the same closed-form edges as a tied one (whose start already reads the difference) and keeps that symmetry while it learns.

**Compared, on G3's layouts and runs** (split vertices, the state alone, two hops; every ridge chosen on the held-out runs from the same grid):

| | G3's readout (ReLU pairs) | linear | linear by default |
| --- | --- | --- | --- |
| perfect edges (G3's design) | ✓ | ✓ | ✓ |
| tied edges along the true axes | ✓ | ✓ | ✓ |
| G3's learned tied edges, read afresh | ✓ | ✓ | ✓ |
| tied edges, learned with this readout | ✓ |  | ✓ |
| difference edges, learned with this readout | ✓ |  | ✓ |

Learning is G3's (closed-form start on G3's stream, then 60 gradient steps, G3's ridge grid while training); the first learned graph is G3's own run once more. **And in a world that bends:** N1's large swings, 0.1, 0.3 and 0.5 rod lengths, on N1's two layouts and runs, where N1 found nonlinear readouts paying one step ahead (0.85–0.90 of a linear readout's error with a trained network). There perfect edges are read all three ways; there is no exact filter there, so scores are against the linear readout.

**Predictions**, registered before the run (after a two-minute smoke run on one setting, layout 0 at the main level, with two gradient steps):
1. With fixed edges in this linear world, perfect and along the true axes, the default readout leaves within 10% of the linear readout's excess (medians, both levels).
2. Tied edges learned with the default readout leave at most 1.6% (main) and 5.5% (quietest).
3. Difference edges learn at least as well as tied ones, with either readout, at both levels (medians).
4. The best learned graph meets G3's mark: within twice Part 1's excess at both levels (1.19% and 7.24%).
5. In the world of large swings, the default readout keeps a finite nonlinear ridge in most layouts at swings 0.3 and 0.5, and does within 5% of the better of G3's readout and the linear one at every swing (median error ratios)."""

G3D_REFS_SAY = r"""import numpy as np
qs = F.levels(druns)
qm, qq = qs
e = lambda m, q: 100 * F.median_excess(druns, q, m)
fmt = lambda x: viz.fmt(x, 2) + "%"
both = lambda m: f"{fmt(e(m, qm))} and {fmt(e(m, qq))}"
F.say("Medians over layouts, main and quietest level. Perfect edges in G3's design: " +
      f"{both('perfect[split/2late]_fixed')} with the fixed ridge, {both('perfect[split/2late]')} with it chosen. "
      f"Part 1's readout form: {both('perfect[split_linear/2]_fixed')}, then {both('perfect[split_linear/2]')}. "
      f"Part 1 itself: {both('part1')}.")"""

G3D_PUT_SAY = r"""g3runs = F.ensure_results("g3")
F.say("G3's graph trained again: " + both("g3") + "; G3's own run: " +
      f"{fmt(100 * F.median_excess(g3runs, qm, 'tied_now_2'))} and {fmt(100 * F.median_excess(g3runs, qq, 'tied_now_2'))}. "
      f"With every ridge chosen from the finer grid: {both('learned')}. All three parts put back (the true axes): "
      f"{both('learned+common+relative+ratio')}; the relative angle and the length ratio put back: "
      f"{both('learned+relative+ratio')}.")"""

G3D_SAYS = r"""## What this says

**The footing was uneven in the quiet world.** With the fixed ridge, perfect edges into split vertices were held back at the quietest level: G3's design 6.5% instead of 5.0%, Part 1's readout form 5.0% instead of 3.3%. At the main level the fixed ridge happened to suit them (1.32% against 1.46% chosen: with four held-out runs, choosing a ridge costs a little), and G1's whole-vertex readout barely moves either way. So:

- *Part 2's architecture adds no gap of its own.* Part 1's readout form, fed perfect edges through split vertices and given the same ridge choice, leaves 0.60% and 3.3%; Part 1 itself leaves 0.60% and 3.6%. The remainder G1s found between the two was the ridge.
- *The ReLU pairs cost more than G1s said.* Perfect edges in G3's design leave 1.46% and 5.0% with them, 0.64% and 3.3% without: 2.3 and 1.5 times, where G1s's fixed ridge said 2.0 and 1.3.
- *G3's registered ratio of learned to perfect edges* is 1.84 (main) and 1.77 (quietest), not 2.03 and 1.36. Its verdict, out at the main level, stands.
- *An explanation of mine was wrong.* Along the true axes G3's graph does as well as perfect edges in its design (1.35% and 4.8% against 1.46% and 5.0%) because it is that design: sending its current state, an edge passes on its reading, and its own reservoir is not on the vertex's path. The difference I had put down to the edge's reservoir was the ridge.

**Learning costs 1.7 times at the main level and 1.4 times at the quietest** (2.33% and 6.53% against 1.35% and 4.76%), from edges that end very close to the truth: at the main level each edge's arms point 0.01–0.03° off its spring together, 0.06–0.08° apart from each other, and differ in length by 0.08–0.25% (medians per layout; less at the quietest). The closed-form start reads the exact difference across each spring, its arms equal and opposite, 0.4–0.7° off the axis together; the gradient turns them onto the axis and, on the way, pulls the two arms slightly apart. No single part carries the cost. At the main level, putting back the common angle alone recovers nothing (2.35%), the relative angle about a third of the cost (2.02%), the length ratio two fifths (1.93%), and those two together four fifths (1.56%); with all three back the graph is the true-axis one. At the quietest the same two recover two fifths (5.78%). The parts interact, and differently on each layout. The expectation registered before the run, that the length ratio would carry most of the cost, held only in part.

**What it points to.** The two parts that matter together are exactly what a difference edge removes. An edge whose two ends share one map, $P^b=-P^a$, reads only the difference across its spring, so a uniform shift of both ends sends nothing (action and reaction), and it keeps one free number per spring, its angle, where a tied edge keeps three. The learned errors are small and different on every layout, as a fit to the four held-out runs the edges learn from would be; fewer free numbers should resist that.

## Next

- **G4**: difference edges, and a readout linear unless the world bends.
- **More data for the edges**: they learn from the vertices' error on four held-out runs; cross-fitting over all twenty would give them five times as much.
- **One footing from here on**: every reference chooses its ridge as the graphs do, from G3d's finer grid.

## Log

- **5 Dec, the only run**: 21 minutes, one setting at a time on both cores. G3's run reproduced to every digit printed."""


def g3d():
    return [
        md(f"""# G3d · What learning costs, with every predictor on the same footing
{TAG}

G3 left its best learned graph at 2.3% and 6.5% more error variance than the exact Kalman filter, and G3s put the same graph along the true axes at 1.5% and 5.0%. G3d takes the difference apart, after first checking that every comparison stands on one footing."""),
        headers("Part 2, first rung: a diagnosis of G3's best graph.", G3D_NOW,
                "Every gap between the learned graph and Part 1 measured on one footing, each with a named cause.",
                "Every perfect-edge reference solved again with its ridge chosen like the graphs'; G3's best graph "
                "trained again, its edges kept, and their true parts put back one at a time and together."),
        setup_cell("g3d", IMPORTS),
        code('F.ledger("g3d")'),
        md(G3D_QUESTION, slide=True),
        code('druns = F.ensure_results("g3d")'),
        md("## The footing", slide=True),
        code("F.g3d_refs(druns);"),
        code("F.g3d_refs_table(druns)"),
        code(G3D_REFS_SAY),
        md("## What learning costs", slide=True),
        code("F.g3d_putback(druns);"),
        code("F.g3d_putback_table(druns)"),
        code(G3D_PUT_SAY),
        md(G3D_SAYS),
        code("F.log(druns + g3runs)"),
    ]


G4_FIXED_SAY = r"""import numpy as np
qs = F.levels(g0)
qm, qq = qs
e = lambda m, q: 100 * F.median_excess(g0, q, m)
fmt = lambda x: viz.fmt(x, 2) + "%"
both = lambda m: f"{fmt(e(m, qm))} and {fmt(e(m, qq))}"
F.say("Medians over layouts, main and quietest level. " + " ".join(
      f"{F.G4_EDGES[edge][0].upper() + F.G4_EDGES[edge][1:]}: G3's readout {both(edge + '_relu')}, linear "
      f"{both(edge + '_linear')}, linear by default {both(edge + '_default')}." for edge in F.G4_EDGES) +
      f" Part 1: {both('part1')}.")"""

G4_LEARNED_SAY = r"""F.say("Learned, main and quietest level: " + "; ".join(f"{F.G4_LEARNED[m]} {both(m)}" for m in F.G4_LEARNED) +
      f". G3's run, once more: {both('tied_now_2_relu')}.")
arm = lambda m, q, key: np.median([row["learned"][m]["arms"][key]["median"] for row in F.rows(g0, q)])
F.say("Where the learned edges end (median over edges, then layouts; main, quietest): " + "; ".join(
      f"{F.G4_LEARNED[m]}: common angle {arm(m, qm, 'common_deg'):.3f}° and {arm(m, qq, 'common_deg'):.3f}°, "
      f"relative angle {arm(m, qm, 'relative_deg'):.3f}° and {arm(m, qq, 'relative_deg'):.3f}°, length mismatch "
      f"{arm(m, qm, 'ratio_pct'):.3f}% and {arm(m, qq, 'ratio_pct'):.3f}%" for m in F.G4_LEARNED) + ".")"""

G4_SWING_SAY = r"""amps = sorted({float(row["swing"]) for row in F.swing_rows(g0)})
ratio = lambda m, a: float(np.median([row["over_linear"][m] for row in F.swing_rows(g0, a)]))
F.say("Clean one-step error over the linear readout's (median over layouts): " + "; ".join(
      f"swing {a:g}: G3's readout {ratio('perfect_relu', a):.3f}, linear by default {ratio('perfect_default', a):.3f}, "
      f"Part 1 {ratio('part1', a):.3f}" for a in amps) + ".")"""

G4_REPORT = r"""mark = {q: 2 * e("part1", q) for q in qs}
near = {edge: [e(f"{edge}_default", q) / e(f"{edge}_linear", q) for q in (qm, qq)] for edge in ("perfect", "true")}
best = min(F.G4_LEARNED, key=lambda m: max(e(m, q) / mark[q] for q in qs))
finite = [not F.stays_linear(row["ridges"]["perfect_default"][1]) for row in F.swing_rows(g0)
          if float(row["swing"]) >= 0.3]
swing_ok = all(ratio("perfect_default", a) <= 1.05 * min(ratio("perfect_relu", a), 1.0) for a in amps)
rep = [{"characteristic": "Default ÷ linear readout, fixed edges: perfect, true axes (main, quietest)", "nominal": "≤ 1.1",
        "actual": "; ".join(", ".join(f"{v:.2f}" for v in near[k]) for k in near), "tolerance": "1.1",
        "status": "in" if all(v <= 1.1 for vs in near.values() for v in vs) else "out"},
       {"characteristic": "Tied edges learned with the default readout (main, quietest)", "nominal": "≤ 1.6%, ≤ 5.5%",
        "actual": f"{e('tied_now_2_default', qm):.2f}%, {e('tied_now_2_default', qq):.2f}%", "tolerance": "—",
        "status": "in" if e("tied_now_2_default", qm) <= 1.6 and e("tied_now_2_default", qq) <= 5.5 else "out"},
       {"characteristic": "Difference ÷ tied edges, same readout (G3's, default; main, quietest)", "nominal": "≤ 1",
        "actual": "; ".join(", ".join(f"{e(f'diff_now_2_{r}', q) / e(f'tied_now_2_{r}', q):.2f}" for q in (qm, qq))
                            for r in ("relu", "default")), "tolerance": "1",
        "status": "in" if all(e(f"diff_now_2_{r}", q) <= e(f"tied_now_2_{r}", q) for r in ("relu", "default")
                              for q in qs) else "out"},
       {"characteristic": f"Best learned graph ({F.G4_LEARNED[best]}) ÷ Part 1's excess (main, quietest)",
        "nominal": "≤ 2", "actual": ", ".join(f"{e(best, q) / e('part1', q):.2f}" for q in (qm, qq)), "tolerance": "2",
        "status": "in" if all(e(best, q) <= mark[q] for q in qs) else "out"},
       {"characteristic": "Swings: finite nonlinear ridge at 0.3 and 0.5; default within 5% of the better readout",
        "nominal": "≥ 3 of 4; ≤ 1.05", "actual": f"{sum(finite)} of {len(finite)}; " + ", ".join(
            f"{ratio('perfect_default', a) / min(ratio('perfect_relu', a), 1.0):.3f}" for a in amps),
        "tolerance": "—", "status": "in" if sum(finite) >= 3 and swing_ok else "out"}]
viz.inspection_report(rep, title="A readout linear by default, and difference edges, 1 seed × 3 layouts × 2 levels")"""

G4_SEEDS_QUESTION = r"""## Two more seeds

Everything above is seed 0: three layouts, each with its own runs. Its best graph was 0.96 to 1.23 times Part 1's excess layout by layout, so G4 runs again on seeds 1 and 2, six new layouts with their own runs (R1's streams, and N1's for the large swings), with no change to the code or the settings.

**Expectations, registered before seeds 1 and 2 ran** (medians over the six new layouts unless said otherwise):
1. Difference edges with the default readout stay within twice Part 1's excess at both levels (G3's mark), and within 1.25 times over all nine layouts.
2. They beat both single changes, tied edges with the default readout and difference edges with G3's readout, at both levels.
3. With fixed edges (perfect, and along the true axes) the default readout stays within 10% of the linear readout's excess at both levels.
4. In the large swings the default readout keeps a finite nonlinear ridge in at least 5 of the 8 new settings at swings of 0.3 and 0.5, and stays within 5% of the better readout at every swing."""

G4_SEEDS_REPORT = r"""new = [r for r in gruns if F.seed_of(r) != 0]
en = lambda m, q: 100 * F.median_excess(new, q, m)
ea = lambda m, q: 100 * F.median_excess(gruns, q, m)
sw_new = [row for r in new for row in r["metrics"]["swings"]]
sratio = lambda m, a: float(np.median([row["over_linear"][m] for row in sw_new if float(row["swing"]) == a]))
amps_new = sorted({float(row["swing"]) for row in sw_new})
fin = sum(not F.stays_linear(row["ridges"]["perfect_default"][1]) for row in sw_new if float(row["swing"]) >= 0.3)
n_big = sum(1 for row in sw_new if float(row["swing"]) >= 0.3)
rep = [{"characteristic": "Best graph ÷ Part 1's excess: six new layouts; all nine (main, quietest)",
        "nominal": "≤ 2; ≤ 1.25", "actual": ", ".join(f"{en('diff_now_2_default', q) / en('part1', q):.2f}" for q in (qm, qq))
        + "; " + ", ".join(f"{ea('diff_now_2_default', q) / ea('part1', q):.2f}" for q in (qm, qq)), "tolerance": "—",
        "status": "in" if all(en("diff_now_2_default", q) <= 2 * en("part1", q) and
                              ea("diff_now_2_default", q) <= 1.25 * ea("part1", q) for q in qs) else "out"},
       {"characteristic": "Best graph against tied + default, and difference + G3's readout (main, quietest)",
        "nominal": "lower", "actual": "; ".join(", ".join(f"{en('diff_now_2_default', q):.2f}% vs {en(m, q):.2f}%"
                                                         for q in (qm, qq)) for m in ("tied_now_2_default", "diff_now_2_relu")),
        "tolerance": "—", "status": "in" if all(en("diff_now_2_default", q) < en(m, q) for m in
                                                ("tied_now_2_default", "diff_now_2_relu") for q in qs) else "out"},
       {"characteristic": "Default ÷ linear readout, fixed edges: perfect, true axes (main, quietest)", "nominal": "≤ 1.1",
        "actual": "; ".join(", ".join(f"{en(f'{e}_default', q) / en(f'{e}_linear', q):.2f}" for q in (qm, qq))
                            for e in ("perfect", "true")), "tolerance": "1.1",
        "status": "in" if all(en(f"{e}_default", q) <= 1.1 * en(f"{e}_linear", q) for e in ("perfect", "true")
                              for q in qs) else "out"},
       {"characteristic": "Swings: finite nonlinear ridge at 0.3 and 0.5; default ÷ the better readout",
        "nominal": "≥ 5 of 8; ≤ 1.05", "actual": f"{fin} of {n_big}; " + ", ".join(
            f"{sratio('perfect_default', a) / min(sratio('perfect_relu', a), 1.0):.3f}" for a in amps_new),
        "tolerance": "—", "status": "in" if fin >= 5 and all(sratio("perfect_default", a) <= 1.05 * min(
            sratio("perfect_relu", a), 1.0) for a in amps_new) else "out"}]
viz.inspection_report(rep, title="Two more seeds: G4 replicated on six new layouts")"""

G4_SEEDS_SAYS = r"""### What the seeds say

**The two changes replicate; "level with Part 1" does not, at the main level.** Over all nine layouts, difference edges with the default readout leave 1.0% (main) and 4.7% (quietest) more error variance than the exact filter; Part 1, given the sheaf, leaves 0.60% and 4.3%: 1.7 and 1.1 times its excess (ratios of the medians). Layout by layout the ratio runs from 0.96 to 2.55 at the main level (median 1.5) and from 0.99 to 1.55 at the quietest (median 1.1). Seed 0's three layouts were the most favorable at the main level: on the six new ones the best graph is 1.8 times Part 1's excess there.

**As registered** (six new layouts), three of the four expectations hold. Within twice Part 1 at both levels: yes (1.8 and 1.1 times); within 1.25 times over all nine: no, at the main level (1.7). Better than either change alone, at both levels: yes (1.07% against 1.74% and 1.78%; 5.0% against 6.7% and 6.9%). The default readout within 10% of a linear one with fixed edges: yes (1.00 to 1.07 times). In the large swings it kept a finite nonlinear ridge in all 8 new settings at swings of 0.3 and 0.5, and did what G3's readout does.

**What is left is learning the axes, at the main level.** Given the true axes, the design matches Part 1 everywhere: over all nine layouts it leaves 0.65% and 4.3% with the default readout, against Part 1's 0.60% and 4.3%. Learned, the difference edges cost 1.5 times that at the main level (median over layouts; 0.88 to 3.7) and 1.2 times at the quietest (0.99 to 1.6). Their axes sit 0.015–0.05° off the springs at the main level, but how much that costs varies widely by layout, and the median angle explains little of it (correlation 0.35 across the nine): some springs' errors matter far more than others'.

**What this changes.** Part 2 remains the main line: on every seed each change helps, and given the axes it matches Part 1. But with its axes learned it does not yet match Part 1 at the main noise level, and seed 0 alone overstated how close it was. Next is the edges' learning: they learn from the vertices' error on four held-out runs, and cross-fitting over all twenty would give them five times the data."""

G4_SAYS = r"""## What this says, from seed 0

**Part 2 now matches Part 1, with everything learned.** Difference edges and a readout linear by default leave 0.66% (main) and 3.6% (quietest) more error variance than the exact Kalman filter; Part 1, with the sheaf given, leaves 0.60% and 3.6%. G3's graph left 2.3% and 6.5%. Here the springs' axes are learned from the data and every readout's ridges are chosen on it; Part 1 was handed the sheaf.

**Each change pays on its own, and together they pay more.** At the main level the readout takes G3's 2.33% to 1.41%, and difference edges take it to 1.57%; together, 0.66%. At the quietest, 6.5% becomes 5.5% and 5.3%; together, 3.6%, more than the two apart.

**The readout.** In this linear world it stayed linear or nearly so. For every learned or true-axis graph it chose $\mu=\infty$ in 4 of the 6 settings (perfect edges: 3 of 6), and otherwise a nonlinear ridge of 0.01 or 1, and it does what the linear readout does, within 1% in every median. Where it stays linear it has 101 numbers instead of 395. Read with it, G3's own learned edges leave 1.36% and 5.0% instead of 2.33% and 6.5%: about half of G3's main-level gap to Part 1 was the ReLU pairs fitting noise. Training tied edges with this readout gains nothing over reading G3's edges with it (1.41% and 5.5%, against 1.36% and 5.0%).

**Difference edges.** One map per spring, $P^b=-P^a$, keeps a spring's action and reaction while the edge learns, with 16 numbers learned by gradient instead of 32. Their arms point 0.01–0.025° off the springs, as the tied edges' do, but cannot pull apart. With them, learning costs 1.04 times the true axes' excess at the main level and 1.17 times at the quietest (0.66% against 0.64%, 3.6% against 3.07%, both with the default readout); with tied edges, 2.2 and 1.8 times.

**As registered,** four of the five predictions hold: with fixed edges the default readout is within 10% of the linear one (1.00 and 1.01); difference edges do no worse than tied ones with either readout at both levels; the best learned graph is within twice Part 1's excess (1.11 and 0.99 times: G3's mark, met); and in the world of large swings the default readout keeps a finite nonlinear ridge in all four settings at swings of 0.3 and 0.5, within 5% of the better readout. Tied edges learned with the default readout miss their quietest mark narrowly (5.53% against 5.5%; their 1.41% at the main level is in).

**A world that bends, weakly.** In N1's large swings the default readout kept its nonlinear block every time (ridge $10^{-8}$ or $10^{-6}$) and did what G3's readout does: 2–4% less one-step error than the linear readout (0.98, 0.96 and 0.98 at swings of 0.1, 0.3 and 0.5 rod lengths). One step ahead that gain is small (N1's trained networks found 10–15%), so the evidence that this readout keeps its bend where the world bends rests on a small effect; sixteen steps ahead, where N1 found 30–40%, would test it properly.

**Caveats.** One seed, three layouts: per layout the best learned graph is 0.96 to 1.23 times Part 1's excess at the main level and 0.99 to 1.26 times at the quietest. On one layout (layout 2, main level) difference edges with G3's readout did slightly worse than tied ones (1.57% against 1.50%). Ridges are chosen on four held-out runs.

## Next

- **The Part 2 baseline is now** difference edges, split vertices, the state alone, two hops, and a readout linear by default.
- **Finding the graph.** G1's search among all pairs failed in the quiet world. Difference edges give a false edge less to fit, and edges whose axes come from the bodies' positions would give it less still: around any loop of springs the displacements sum to zero, so all fifteen candidate axes of six bodies come from nine numbers.
- **Sampling with the new graph** (G2 again), and **sixteen steps ahead** in the world of large swings.
- **More seeds** before any of this is called settled.

## Log

- **5 Dec, the only run**: 37 minutes, one setting at a time on both cores, after a two-minute smoke run on one setting. The first learned graph is G3's run once more, reproduced to every digit printed."""


def g4():
    return [
        md(f"""# G4 · A readout linear unless the world bends, and difference edges
{TAG}

G3d found what stands between G3's best learned graph and Part 1 at the main level: the readout's ReLU pairs, and learning, most of whose cost lies in the two parts of an edge that break a spring's action and reaction. G4 changes both: a readout that stays linear unless the data pay for bending, and edges whose two ends share one map."""),
        headers("Part 2, first rung, fourth look: G3's graph with G3d's two remedies.", G4_NOW,
                "Everything about the graph learned, at Part 1's accuracy: within twice its excess at both levels, "
                "with a readout that still bends where the world does.",
                "Fixed edges read three ways; tied and difference edges learned with G3's readout and with one linear "
                "by default; perfect edges in N1's world of large swings."),
        setup_cell("g4", IMPORTS),
        code('F.ledger("g4")'),
        md(G4_QUESTION, slide=True),
        code('gruns = F.ensure_results("g4")\ng0 = F.by_seed(gruns, 0)   # the registered run; seeds 1 and 2 replicate it below'),
        md("## The same edges, read three ways (seed 0)", slide=True),
        code("F.g4_readouts(g0);"),
        code(G4_FIXED_SAY),
        md("## Learned graphs (seed 0)", slide=True),
        code("F.g4_learned(g0);"),
        code("F.g4_table(g0)"),
        code(G4_LEARNED_SAY),
        md("## A world that bends (seed 0)", slide=True),
        code("F.g4_swing(g0);"),
        code(G4_SWING_SAY),
        md("## Inspection report (seed 0)", slide=True),
        code(G4_REPORT),
        md(G4_SAYS),
        md(G4_SEEDS_QUESTION, slide=True),
        code("F.g4_seeds(gruns);"),
        code("F.g4_seeds_table(gruns)"),
        code(G4_SEEDS_REPORT),
        md(G4_SEEDS_SAYS),
        code("F.log(gruns)"),
    ]


G2_SAYS = r"""## What this says

**As a sampler, the graph is already good.** One step ahead, the free graph's Gaussian finds the next reading only 0.005 (main) and 0.009 (quietest) nats per tilt less likely than the exact filter's predictive distribution does, and its 90% intervals hold 89.9% and 89.8% of readings. Run on its own for 20 seconds, its prediction plus noise becoming the next reading, it matches the real runs' spectrum and the springs' coupling about as closely as the world's own dynamics do. Vertices alone, with the same kind of noise, get the coupling 16 and 47 times more wrong: the coupling is what the edges carry.

**Why one step ahead looks so close.** The next reading's spread is mostly sense noise: the exact filter's own error on the clean tilt is 13% (main) and 4% (quietest) of the sense noise's variance. The free graph's 8% and 39% more clean error widen the predictive variance by only about 1% and 1.5%, which is 0.005 and 0.009 nats per tilt. Part 1's two-hop readout is closer still (+0.0006 and +0.0010). The log-likelihood tests calibration well and accuracy weakly; G1's clean-tilt score is the sharp test.

**Noise in the reservoirs.** With the senses keeping only their own white noise, the reservoirs had to supply 11% (main) and 5% (quietest) of the one-step spread: about 3×10⁻⁵ and 1.5×10⁻⁵ per unit per tick. At the quietest level that sampler does as well as noise at the senses (spectrum 1.04 times the world's own distance, coupling error 0.003). At the main level it misses the registered mark, 2.3 times the world's own distance against 2. All samplers' spectra stay within 0.08 log₁₀ units of the real one at every frequency, though, and the world's own distance varies twofold between layouts, so with ten test runs this measure separates little but vertices alone.

**Free runs test the dynamics more than the noise.** Every sampler starts at the end of the burn-in, where the swing is already set, and over twenty seconds a lightly damped world changes little: in the example above the generated runs lie on top of the real one. So variance (every sampler, vertices alone included, within 1% of the real runs'), spectrum and coupling mostly say whether a model's own dynamics carry the swing correctly; what they do show clearly is that without edges the springs' coupling is lost. Runs from rest, or minutes long, would test the noise itself.

## Next

- **Noise shaped like the world's**: in the reservoirs' fast modes, or along the directions the readout uses, rather than every unit alike.
- **Longer free runs, from rest**, so that variance and drift can tell samplers apart.
- **Sampling with split vertices and with the loop closed**, once those are in place.

## Log

- **4 Dec, the only run.** Before it, the reservoir sampler was changed to keep the senses' own white noise (above about 0.05 cycles per tick the readings' spectrum is sense noise). G1's graphs were rebuilt from G1's streams on one thread instead of two, so their numbers can differ from G1's in the last digits."""


def g2():
    return [
        md(f"""# G2 · The predictive graph as a sampler
{TAG}

G1 used each node's readout for its mean. In your design each reservoir stands in for what cannot be measured, so that sampling it through the readout should look like sampling the senses. G2 tests that, in short order after G1, while the memory role is fresh: one step ahead as a distribution, and running on its own."""),
        headers("Part 2, second rung: G1's graph in its sampling role, beside the memory role.",
                "G1: see its notebook. " + PART1,
                "A predictive graph whose prediction, plus its own noise, can stand in for the senses: the same "
                "distribution one step ahead, and runs that look like the world's when it runs on its own.",
                "G1's free graph and vertices alone (rebuilt from G1's streams) and Part 1's best readout, each turned "
                "into a Gaussian one step ahead and a free-running generator, against the exact filter's predictive "
                "distribution and the world's own dynamics. Noise enters at the senses or in the reservoirs."),
        setup_cell("g2", IMPORTS),
        code('F.ledger("g2")'),
        md(G2_QUESTION, slide=True),
        code('runs = F.ensure_results("g2")'),
        md("## One step ahead, as a distribution", slide=True),
        code("F.g2_one_step(runs);"),
        code(G2_ONE),
        md("## Running on its own", slide=True),
        code("F.g2_free_run(runs);"),
        code("F.g2_example(runs, world.dt);"),
        code(G2_FREE),
        md("## Inspection report", slide=True),
        code(G2_REPORT),
        md(G2_SAYS),
        code("F.log(runs)"),
    ]


G2_QUESTION = r"""## The question

**One step ahead.** Each model's prediction becomes the mean of a Gaussian over the next readings of all $2n$ tilts, with the model's own one-step error covariance $\Sigma$ on the training runs as its spread:

$$p\big(y(t+1)\,\big|\,y(\le t)\big)=\mathcal N\big(\hat y(t+1),\,\Sigma\big)\qquad\text{against the best possible:}\qquad\mathcal N\big(C\hat x(t+1|t),\ \underbrace{CP(t+1|t)C^{\top}+\sigma^2I}_{\text{the exact filter's predictive covariance}}\big)$$

with $\hat x(t+1|t)$ and $P(t+1|t)$ the exact Kalman filter's prediction and its covariance, $C$ picking the tilts out of the state. Scored by the negative log-likelihood of the actual next reading (nats per tilt, over the exact filter's), and by how often each reading falls in its central 90% interval.

**Running on its own.** From the end of the burn-in each model runs the rest of the run on its own: its prediction plus noise becomes the next reading (`Stepper`, walkthrough Part 8). Noise enters

- *at the senses:* a draw from $\mathcal N(0,\Sigma)$ added to each prediction; or
- *mostly in the reservoirs:* the senses keep only their own white noise ($\sigma^2$ per tilt, known), and Gaussian noise added to every vertex reservoir unit each tick supplies the rest of $\Sigma$, the part the unmeasured world adds: it is scaled so that, teacher-forced on the training runs, it adds $\operatorname{tr}\Sigma/2n-\sigma^2$ of variance per tilt to the predictions. This is the sampler the design asks for: the reservoirs stand in for what cannot be measured, and their own fluctuations, carried by the readout, should look like the world's.

The runs each sampler generates are compared with the real test runs over the same span: variance (ratio), spectrum (RMS distance of log₁₀ power up to 0.1 cycles per tick; the pendulums sit near 0.016), and how strongly each spring's two ends move together along its axis (error in their correlation). The world's own dynamics, started from the exact filter's estimate, is the best possible sampler: its distance from the real runs is the sampling noise.

**Samplers:** G1's free graph (noise at the senses, and in the reservoirs), G1's vertices alone (noise at the senses), Part 1's two-hop tank readout stepped in closed loop (noise at the senses), and the world's own dynamics.

**Decided before the run, from the world's noise alone:** the senses' white noise ($\sigma^2$ per tilt, flat) is the readings' whole spectrum above about 0.05 cycles per tick, where the swings' power falls below it. A reservoir sampler that emitted bare predictions would sit about 0.75 log₁₀ units off there however right its dynamics, so the senses keep their own noise in every sampler, and the reservoirs supply only the rest.

**Predictions**, registered before the run: one step ahead, the free graph's distribution sits within 0.05 nats per tilt of the exact filter's at both levels, and its 90% intervals hold 88–92% of readings; running on its own with noise at the senses, its variance is within 25% of the real runs' and its spectrum distance within twice the world's own (the sampling-noise floor); noise in the reservoirs does as well; vertices alone get the springs' coupling worse than the free graph."""

G2_ONE = r"""import numpy as np
qs = F.levels(runs)
qm, qq = (q for q in sorted(qs, reverse=True))
med = lambda q, m, key: np.median([row["one_step"][m][key] for row in F.rows(runs, q)])
F.say("One step ahead, extra nats per tilt over the exact filter (medians over layouts, main and quietest level): " +
      "; ".join(f"{F.G2_NAMES[m]} {med(qm, m, 'excess_nll'):+.3f} and {med(qq, m, 'excess_nll'):+.3f}"
                for m in ("free", "tank_shared2", "vertex")) + ". Share of readings inside the 90% interval: " +
      "; ".join(f"{F.G2_NAMES[m]} {100 * med(qm, m, 'coverage'):.1f}% and {100 * med(qq, m, 'coverage'):.1f}%"
                for m in ("exact", "free", "tank_shared2", "vertex")) + ".")"""

G2_FREE = r"""fr = lambda q, m, key: np.median([row["free_run"][m][key] for row in F.rows(runs, q)])
names = ("true_model", "free_sense", "free_reservoir", "tank_shared2", "vertex_sense")
F.say("Running on their own (medians over layouts, main and quietest level). Variance over the real runs': " +
      "; ".join(f"{F.G2_NAMES[m]} {fr(qm, m, 'var_ratio'):.2f} and {fr(qq, m, 'var_ratio'):.2f}" for m in names) +
      ". Spectrum distance: " + "; ".join(f"{F.G2_NAMES[m]} {fr(qm, m, 'spectrum_distance'):.3f} and "
                                          f"{fr(qq, m, 'spectrum_distance'):.3f}" for m in names) +
      ". Error in the springs' coupling: " + "; ".join(f"{F.G2_NAMES[m]} {fr(qm, m, 'coupling_error'):.3f} and "
                                                      f"{fr(qq, m, 'coupling_error'):.3f}" for m in names) + ".")
share = lambda q: 100 * np.median([row["reservoir_share"] for row in F.rows(runs, q)])
scale = lambda q: np.median([row["reservoir_noise_scale"] for row in F.rows(runs, q)])
F.say(f"Noise in the reservoirs supplied {share(qm):.0f}% (main) and {share(qq):.0f}% (quietest) of the one-step spread, the "
      f"senses' own white noise the rest: {viz.fmt(scale(qm), 2)} and {viz.fmt(scale(qq), 2)} per unit per tick (medians "
      f"over layouts), against tilts of about 0.1.")"""

G2_REPORT = r"""worst = lambda m, key, f=max: f(med(q, m, key) for q in qs)
rep = [{"characteristic": "Free graph: extra nats per tilt over the exact filter (worse level)", "nominal": "≤ 0.05",
        "actual": f'{worst("free", "excess_nll"):.4f}', "tolerance": "0.05",
        "status": "in" if worst("free", "excess_nll") <= 0.05 else "out"},
       {"characteristic": "Free graph: share inside the 90% interval (both levels)", "nominal": "88–92%",
        "actual": f"{100 * med(qm, 'free', 'coverage'):.1f}%, {100 * med(qq, 'free', 'coverage'):.1f}%",
        "tolerance": "±2 points",
        "status": "in" if all(0.88 <= med(q, "free", "coverage") <= 0.92 for q in qs) else "out"}]
for m, label in (("free_sense", "noise at the senses"), ("free_reservoir", "noise in the reservoirs")):
    vr = [fr(q, m, "var_ratio") for q in qs]
    sd = [fr(q, m, "spectrum_distance") / fr(q, "true_model", "spectrum_distance") for q in qs]
    rep.append({"characteristic": f"Free graph, {label}: variance ÷ real (both levels)", "nominal": "0.75 to 1.25",
                "actual": ", ".join(f"{v:.2f}" for v in vr), "tolerance": "±25%",
                "status": "in" if all(0.75 <= v <= 1.25 for v in vr) else "out"})
    rep.append({"characteristic": f"Free graph, {label}: spectrum distance ÷ the world's own (both levels)",
                "nominal": "≤ 2", "actual": ", ".join(f"{v:.2f}" for v in sd), "tolerance": "2",
                "status": "in" if all(v <= 2 for v in sd) else "out"})
ce = [(fr(q, "vertex_sense", "coupling_error"), fr(q, "free_sense", "coupling_error")) for q in qs]
rep.append({"characteristic": "Vertices alone get the coupling worse than the free graph (both levels)",
            "nominal": "worse", "actual": ", ".join(f"{a:.3f} vs {b:.3f}" for a, b in ce), "tolerance": "—",
            "status": "in" if all(a > b for a, b in ce) else "out"})
viz.inspection_report(rep, title="The predictive graph as a sampler, 1 seed × 3 layouts × 2 levels")"""

NOTEBOOKS = {"g1_memory": g1, "g1b_split": g1b, "g3_closed": g3, "g3d_learning": g3d, "g4_readout": g4,
             "g2_sampling": g2}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--html", action="store_true")
    args = ap.parse_args()
    build(STUDY, NOTEBOOKS, args.names, args.execute, args.html)
