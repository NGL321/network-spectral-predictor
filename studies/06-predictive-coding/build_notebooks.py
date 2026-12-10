"""Build the P series' presentation notebooks (Part 4: the network runs itself), then execute and export.

    python build_notebooks.py                     # write the .ipynb files
    python build_notebooks.py --execute --html    # ... run them and export code-free HTML to notebooks/html/
    python build_notebooks.py p0 --execute --html # one notebook

Notebooks only display and trigger: the machinery is in `nsp`, the experiment scripts and `figures.py`.
Every number in a finding is computed from the results when the notebook runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nsp.study import build, code, headers, md, setup_cell

STUDY = Path(__file__).resolve().parent
TAG = ("*P series of network-spectral-predictor · Part 4, the network runs itself: predictive coding's own dynamics "
       "in place of each closed-form piece, one learner at a time · actual = generated world, nominal = prediction*")
IMPORTS = "from nsp import config, viz"
PART3 = ("Part 3 built every piece of the sentinel in closed form: inference is a Kalman filter, learning a solved "
         "readout plus Adam over a batch of twenty runs, planning a linear-quadratic solve. Given the structure, the "
         "graph predicts within about 1% of the best possible and plans as the best controller does; read from "
         "scratch, the structure came out right in 7 of 9 fresh layouts (S8r).")
GOAL = ("A network that runs itself: three learners on three clocks (the states relaxing every tick, the readouts "
        "learning by local rules online, the restriction maps learning at the graph's level), each judged against the "
        "closed form it replaces (`PLAN.md`).")


def p0():
    return [
        md(f"""# P0 · The readouts run themselves
{TAG}

With every body sensed and the restriction maps told, can the vertices' readouts be learned by local rules, one tick at a time, as well as in closed form? And what does predicting a path, rather than the next tick, give a readout on a fixed reservoir?"""),
        headers("Part 4's first stage: the readouts alone, every body sensed, the maps told (S0's true axes).",
                PART3, GOAL,
                "Each way of learning the readout against the closed form on S0's nine layouts, and the path's "
                "columns (forward, backward, tied) against the one-step readout rolled forward."),
        setup_cell("p0", IMPORTS),
        code('F.ledger("p0")'),
        md(P0_QUESTION, slide=True),
        code('runs = F.ensure_results("p0")'),
        md("## Learning the readout one tick at a time", slide=True),
        code("F.p0_learning(runs);"),
        md("## The path", slide=True),
        code("F.p0_horizons(runs);"),
        md("## Inspection report", slide=True),
        code('viz.inspection_report(F.p0_expectations(runs), "P0 against its registered expectations")'),
        md(P0_SAYS),
        code("F.log(runs)"),
    ]


P0_QUESTION = r"""## The question

Every copy $q$ (one body's tilt in one direction) runs a fixed tank on three inputs, its own reading and two hops of its neighbours' messages, and a readout predicts its next reading:

$$
\underbrace{\mathbf z_q(t)}_{\text{tank state, fixed dynamics}} = \mathbf W\,\mathbf z_q(t-1) + \mathbf u\,\big(\text{input}_q(t)\big),
\qquad
\hat x_q(t+1) = \underbrace{\mathbf r}_{\text{readout, learned}}\cdot\mathbf z_q(t) + r_0
$$

With every body sensed (its sensor edge at infinite precision), the tank states do not depend on the readout, so learning the readout is one regression, solved here five ways:

- **closed form**: S0's ridge readout, the reference;
- **delta rule**: after each tick, $\mathbf r \leftarrow \mathbf r + \eta\, e_q\,\mathbf z_q/\lVert\mathbf z\rVert^2$, with $e_q = x_q(t+1) - \hat x_q(t+1)$ the copy's error. This is predictive coding's update, local to the synapse. It runs shared across vertices or per vertex, and scaled (each input divided by its running RMS);
- **recursive least squares**: the delta rule preconditioned by the inverse of the inputs' covariance, kept by each vertex (an anti-Hebbian lateral matrix). After one pass it is the closed form.

And the path, each column its own readout, or one readout learning from its own path:

- **forward**: $x(t+k)$ read from $\mathbf z(t)$ for $k = 1 \dots 8$;
- **backward**: $x(t-k)$, how much of its own past the tank holds;
- **tied**: one readout learned from the errors of each vertex's own 8-tick path, its neighbours pinned to their readings."""

P0_SAYS = r"""## What this says

**All seven expectations hold at both levels: learned one tick at a time, the predictive-coding update stalls far above the closed form, and the vertex-local second-order rule is the closed form.** On S0's nine layouts:

| Registered | Needed | Main | Quietest | |
|---|---|---|---|---|
| (1) The rebuilt tanks reproduce the graph | 9 of 9 | 9 | 9 | holds |
| (2) Recursive least squares, one pass, is the closed form | 9 of 9 | 9 (weights within 5 × 10⁻⁶) | 9 (2 × 10⁻⁵) | holds |
| (3) The delta rule stalls; condition number above 10¹⁰ | ≥ 7 each; 9 | 9, 9, 9; 9 | 9, 9, 9; 9 | holds |
| (4) Per vertex worse than shared, closed form | ≥ 7 of 9 | 9 | 9 | holds |
| (5) Untied forward readouts within 1% of one step rolled (k = 1, 2, 4, 8) | ≥ 7 of 9 | 9 | 9 | holds |
| (6) The past recovered better with the lag, below 0.3 σ² at 8 | ≥ 7 of 9 | 9 | 9 | holds |
| (7) The tied path moves the readout by less than 0.2% / 0.5% | ≥ 7 of 9 | 9 | 8 | holds |

**The update is right; the geometry is wrong for it.** After five passes through the twenty training runs, the delta rule sat at 2.76 to 3.05 times the exact filter's error at the main level (closed form: 1.003 to 1.008) and 7.9 to 8.8 times at the quietest (closed form: 1.024 to 1.060). Its fault is not the rule but the 43 inputs it reads: their second-moment matrix has a condition number of 2.6 × 10¹² to 1.0 × 10¹³, and 2.4 × 10¹¹ to 6.2 × 10¹¹ with every input scaled to unit RMS. A rule that steps along the error's gradient resolves the directions of small variance at a rate set by that ratio, so it would need on the order of 10¹² ticks; a pass is twenty runs of 656. Scaling each input by its own running RMS does not fix it (main: 1.9 to 11 times; quietest: 8.4 to 139), because the tank's channels are collinear with each other, not merely of unequal size. Per vertex, each readout sees a twelfth of the data and does worse still (main median 12.4 times).

**Recursive least squares divides the collinearity out and lands on the closed form in one pass,** to within 5 × 10⁻⁶ of its weights at the main level. It is local to the vertex, not to the synapse: each vertex keeps a 43 × 43 matrix, the inverse of its inputs' covariance, which an anti-Hebbian lateral rule can maintain. That is the price of a reservoir whose states are nearly collinear.

**On a fixed reservoir, the path adds nothing to the readout.** Untied, a readout for each tick ahead does as well as the one-step readout rolled forward (within 0.77% at the main level and 0.88% at the quietest, where they fall a little behind as k grows; S7b found them far worse 64 ticks ahead). The registration said every k from 1 to 8; the rolled readout was scored at 1, 2, 4 and 8 only, so those four are graded. Tied, one readout learning from each vertex's own 8-tick path left the energy at 0.99997 of where it began and the readout where it was: the one-tick ratio moved by −0.07% to +0.33%, the 64-tick rolled ratio by −0.16% to +0.11%. The one miss of the 0.2% bound (0·0, quietest, +0.33%) sits inside the counts. A model this close to the world's form already predicts its path as well as it predicts one tick.

**The tank holds its past, and that is what a centered path needs.** Read backward, the tank recovers the clean tilt one tick back at 0.97 to 1.00 of the sense noise (no better than the reading) and eight ticks back at 0.15 to 0.17, the same in every layout and at both levels: later readings denoise an earlier tilt about sixfold. A readout that learns from the path has the information to do so; on a fixed, well-specified model it has nothing to correct.

**What this changes.** P1 learns no readout and goes ahead. Before the readouts are relearned with inference in the loop (P1b, with sensor edges of finite precision), their local learner is Noah's call: (a) recursive least squares at each vertex (exact in one pass; a lateral matrix per vertex), (b) a reservoir whose states are decorrelated by construction (changes the tank), or (c) a local whitening layer learned by anti-Hebbian lateral weights feeding the delta rule (the classic local answer; slower, approximate). The path's value moves to where the model is wrong: P1b, with readouts that must absorb what inference gets wrong, and P2, with the restriction maps learned.

**The limit, up front.** Three seeds, nine layouts, the true axes told and every body sensed: the easiest setting there is. The delta rule's step was set on one development layout (0.3, the best of 0.01 to 1 after five passes); a schedule that anneals it was not tried. The tied path ran from the closed form, not from scratch, so it says the closed form is a fixed point of the path, not that the path would find it."""



def p1():
    return [
        md(f"""# P1a · The states run themselves
{TAG}

Told its structure and readouts, can the graph infer a body it never senses by relaxing its own energy over a window of recent ticks, as its Kalman filter does in closed form? And how short can the window be, and how few steps of relaxation will do?"""),
        headers("Part 4's second stage: inference by relaxation, one or two bodies hidden, the model and readout told.",
                PART3, GOAL,
                "Each window and form of relaxation against the graph's own Kalman filter, on S2's nine layouts at "
                "S2's three settings."),
        setup_cell("p1", IMPORTS),
        code('F.ledger("p1")'),
        md(P1_QUESTION, slide=True),
        code('runs = F.ensure_results("p1")'),
        md("## The window", slide=True),
        code("F.p1_windows(runs);"),
        md("## Relaxing in K steps, and the hidden body's own estimate", slide=True),
        code("F.p1_relaxation(runs);"),
        md("## Inspection report", slide=True),
        code('viz.inspection_report(F.p1_expectations(runs), "P1a against its registered expectations")'),
        md(P1_SAYS),
        code("F.log(runs)"),
    ]


P1_QUESTION = r"""## The question

A hidden copy has no reading. Its state $x_h(\tau)$ is a value unit, free to move; every copy's prediction is a fixed linear function of the states before it (the tanks and readouts are linear), so the graph's energy over the last $L+1$ ticks,

$$
E \;=\; \sum_{t=T-L}^{T}\;\sum_{q}\; \underbrace{w(t)}_{1/\text{innovations' variance}}\,\big(\underbrace{x_q(t) - \hat x_q(t)}_{\varepsilon_q(t),\ \text{the error unit}}\big)^2,
$$

is a quadratic in the hidden states. A hidden state at $\tau$ moves copy $q$'s prediction at $\tau+1+k$ by $H_{qh}[k]$, the graph's impulse response; so its gradient is its own error and every later error it caused, returned along the edges and back through the tanks' memory:

$$
\frac{\partial E}{\partial x_h(\tau)} \;=\; 2w(\tau)\,\varepsilon_h(\tau) \;-\; 2\sum_{k\ge 0}\sum_q w(\tau+1+k)\,H_{qh}[k]\,\varepsilon_q(\tau+1+k).
$$

- **The window's minimum** (solved): the best any relaxation over $L$ ticks can do. As $L$ grows it becomes the Kalman filter's estimate; $L = 0$ is one-step temporal predictive coding (Millidge et al. 2024), in which the newest hidden state enters no error but its own and stays at its prediction.
- **Error units, $K$ steps**: descend on the hidden copies' own errors, the states following. The same minimum, much better conditioned.
- **Value units, $K$ steps**: descend on the states directly.

Sensed copies' sensor edges have infinite precision here: a sensed copy's state is its reading. Finite precision waits for P1b, where the readouts are relearned with inference in the loop (they were fitted to readings)."""

P1_SAYS = r"""## What this says

**Relaxing its own energy over the last 256 ticks, the graph tracks a hidden body as its Kalman filter does; one-step predictive coding cannot track it at all; and ten steps a tick on the error units are not enough where the hidden body is hard to see.** Eighteen of the twenty-one counts hold; expectation (4) fails in all three settings.

| Registered | Needed | Main, 1 hidden | Quietest, 1 hidden | Main, 2 hidden | |
|---|---|---|---|---|---|
| (1) One step at least 10 times the best possible | 9 of 9 | 9 (median 99×) | 9 (798×) | 9 (221×) | holds |
| (2) The window's minimum falls as L grows | ≥ 8 of 9 | 9 | 9 | 9 | holds |
| (3) L = 256 within 1%, 2%, 10% of the Kalman filter | ≥ 7 of 9 | 8 | 8 | 8 | holds |
| (4) Error units, 10 steps a tick, reach their window's minimum | ≥ 7 of 9 | 4 | 6 | 0 | **fails** |
| (5) Value units worse than error units at L = 128 | ≥ 7 of 9 | 9 | 8 | 9 | holds |
| (6) The hidden body's estimate at L = 256 near the Kalman filter's | ≥ 7 of 9 | 8 | 8 | 9 | holds |
| (7) Error units' hidden estimate at least twice the window's | ≥ 7 of 9 | 9 (median 54×) | 9 (5.2×) | 9 (18×) | holds |

**The window is inference.** At L = 256 the window's minimum matched the graph's own Kalman filter to 0.1% in 15 of 18 settings with one body hidden, and the hidden body's own estimate with it (median 1.000 times the filter's error at the main level); with two hidden, to 0.4% in 5 of 9. Shorter windows fall short in proportion to how slowly the hidden body shows itself: at the main level with one hidden, L = 128 sat at a median of 1.015 times the best possible and L = 64 at 1.057, with layout 1·1 at 1.43 and 3.89. The misses at L = 256 are the layouts where the hidden body is hardest to see: 1·1 (the Kalman filter's own estimate of it is 34 times the sense noise at the main level, against about 1 elsewhere) and, with two hidden, 1·2 and 2·0 (364 and 307 times). There the filter's memory is longer than 256 ticks.

**One step cannot see a hidden body.** One-step temporal predictive coding sat at 34 to 1,411 times the best possible error. The newest hidden state enters no error but its own, so it stays at its prediction; its evidence reaches the sensed bodies through the springs over the following ticks, which one step never looks at.

**Ten steps of error units are enough where the window is well conditioned, and not otherwise.** At L = 128 with one hidden body at the main level, they reached their window's minimum to within 0.06% in 8 of 9 layouts (1·1: 19% short). At L = 256 the window grows and its slow directions with it: 4 of 9 within 1% (median 1.1% short). With two bodies hidden they fell short at both windows (median 14% at L = 128, up to 60%; 1.2% at L = 256, up to 23%). The registered two-hidden form of (4) expected the shortfall only at L = 256, and it came at L = 128 too. Value units (states descending directly, 30 steps) were worse still in 26 of 27.

**Predicting well is not inferring well.** Where the error units came close on the sensed bodies' next tilt, they still left the hidden body's own estimate far from the window's (median 54 times its error at the main level, 3 to 110 across layouts). The directions relaxation reaches last barely move the next tick's sensed prediction, but they are where the hidden state lives. At L = 128 their hidden estimate stays near the window's (the figure's right panel); it is the longer window's slow directions that ten steps miss. A readout or map that learns from that estimate would learn from a poor one.

**What this changes.** The window at L = 256 is the inference the following stages can build on where every hidden body is reasonably visible. Its relaxation needs more than ten plain steps a tick: more steps, a preconditioner (each unit's own curvature, its precision, is local), or a learned start (hybrid predictive coding). In the variational reading of 9 December, ten steps stop short of the mode, and the shortfall lands on the hidden states. P1b, which keeps every body sensed, does not depend on it.

**The limit, up front.** Three seeds and nine layouts, the model and its readout told. The hidden-estimate scores rest on the window's latest tick, the least settled; the committed estimates, L ticks late, are better and were not scored. The step size of each relaxation is set by the window's largest curvature, as in the check of 7 December; nothing else was tuned."""



def p1b():
    return [
        md(f"""# P1b · Sensor edges of finite precision
{TAG}

With every body sensed, give each sense a sensor edge of finite precision instead of clamping its vertex to the reading, and relearn the readout with inference in the loop. Does the graph then predict better where the clamped graph sits furthest from the best possible, the quietest level?"""),
        headers("Part 4's third stage: the senses as sensor edges of finite precision, every body sensed, the readout "
                "relearned in the loop by recursive least squares.",
                PART3, GOAL,
                "Learning in the loop at three windows and precisions against the clamped graph, with two ways of "
                "learning the pilot found unstable kept as contrasts."),
        setup_cell("p1b", IMPORTS),
        code('F.ledger("p1b")'),
        md(P1B_QUESTION, slide=True),
        code('runs = F.ensure_results("p1b")'),
        md("## Pass by pass", slide=True),
        code("F.p1b_passes(runs);"),
        md("## Inspection report", slide=True),
        code('viz.inspection_report(F.p1b_expectations(runs), "P1b against its registered expectations")'),
        md(P1B_SAYS),
        code("F.log(runs)"),
    ]


P1B_QUESTION = r"""## The question

Clamped, a sensed copy's state is its reading $y_q$. With a sensor edge of precision $\pi_s$ it becomes a value unit, pulled toward the reading and toward the graph's prediction:

$$
E \;=\; \sum_{\tau=T-L}^{T}\sum_q\;\underbrace{\pi_{\text{dyn}}(\tau)\,\big(x_q(\tau)-\hat x_q(\tau)\big)^2}_{\text{the dynamics' error unit}} \;+\; \underbrace{\pi_s\,\big(y_q(\tau)-x_q(\tau)\big)^2}_{\text{the sensor edge's error unit}},
\qquad \pi_s = \frac{1}{\sigma^2}\ \text{(the sense noise, told)}
$$

and the tanks run on the states. A tank fed noisy readings must average them over a long memory to filter; fed states the graph has already denoised, it needs only the dynamics' short memory. At the quietest level, where the filter's memory is longest, the clamped graph sits 4% over the best possible.

The readout was fitted to readings, so it is relearned in the loop by recursive least squares (Noah's call after P0), pass by pass: each pair is the tank state a prediction was read from and the committed state it predicted. The precisions stay fixed ($\pi_{\text{dyn}}$: the clamped graph's innovations, its variance scaled by $c$); the pilot showed why precision cannot yet be learned from point errors."""

P1B_SAYS = r"""## What this says

**Given finite precision and a readout relearned in the loop, the sensed bodies' vertices filter their own readings, and at the quietest level the graph closes about half of the clamped graph's excess.** Ten of the eleven counts hold; (3b), the size of the gain at (32, 0.6), misses by one layout.

| Registered | Needed | Main | Quietest | |
|---|---|---|---|---|
| (1) The check reproduces the clamped graph | 9 of 9 | 9 | 9 | holds |
| (2) Inference alone is worse than the clamped graph | 9 of 9 | 9 (median 1.088) | 9 (1.135) | holds |
| (3a) Learning in the loop beats the clamped graph, each (L, c) | ≥ 7 of 9 each | | 9, 9, 9 | holds |
| (3b) At (32, 0.6), at most three quarters of the clamped excess | ≥ 7 of 9 | | 6 (median 52%) | **fails** |
| (4) At the main level, (32, 1) within 0.5% of the clamped graph | ≥ 7 of 9 | 9 (median +0.07%) | | holds |
| (5) Converged: the last two passes within 0.2% | ≥ 7 of 9 | 9 | 7 | holds |
| (6) Learning from the committed states is worse than from the live tank states | ≥ 7 of 9 | | 9 (1.154 against 1.018) | holds |
| (7) Precision re-measured from point errors runs away | ≥ 7 of 9 | | 9 (median 4.87 after three passes) | holds |

**At the quietest level, the gain is about half the gap.** The clamped graph sat at a median of 1.043 times the exact filter (1.024 to 1.060). Learned in the loop it reached 1.017 to 1.021 at the three windows and precisions (medians), better than clamped in all 27 of 27 pairs; the median share of the clamped graph's excess that remains is 52 to 58%. The registered bound for (3b), three quarters, held in 6 layouts: 0·0 (77%), 2·0 (76%) and 2·1 (93%) kept more. Window and precision barely mattered: L = 16 did as well as L = 32, and c = 0.6 as well as c = 1. A tank fed readings must average them over a long memory to filter; fed states its vertex has already denoised, it no longer has to.

**At the main level, nothing gained and nothing lost:** a median of +0.07% against the clamped graph, at worst +0.25%. There the clamped graph is already within 0.5% of the best possible.

**Inference alone hurts.** Fed denoised states, the readout fitted to readings was 1.088 (main) and 1.135 (quietest) times the exact filter: the readout and the inference have to be fitted to each other.

**The two ways of learning that fail are the two terms the mean-field reading of 9 December says are missing.**

- *Learning from the committed states* (the smoothed path, re-run through the tanks) drifted at both levels: after three passes 1.154 at the quietest (against 1.018 learned from the live tank states) and 1.111 at the main. Its regression uses the smoothed means alone; the expected statistics also carry the posterior's covariance of the tank's inputs.
- *Re-measuring the dynamics' precision from point errors* ran away in every layout: its variance fell from 1.05 to 0.27, 0.047 and 0.002 times σ² at the quietest level, and the error rose to a median of 4.87 times the exact filter after three passes (1.29 at the main level). Point errors leave out the posterior's two-time covariance, the term that keeps a learned precision at its fixed point (the worked example of 9 December, `experiments/mf_precision_check.py`).

**What this changes.** Sensor edges of finite precision become the default where the graph learns in the loop: they halve the quietest level's gap and cost nothing at the main level. The readout learns from the tank states as the predictions saw them. P1c puts back the dropped covariance terms, exactly and non-locally for now (Noah, 9 Dec): with them, the committed path should stop drifting, and the precision should be learnable rather than told.

**The limit, up front.** Three seeds and nine layouts, every body sensed, the restriction maps told, the sense noise's precision told. The window was solved, not relaxed, so this is the ceiling of any relaxation; P1a showed ten plain steps fall short where the window is ill-conditioned. Two quietest layouts (2·0, 2·1) were still moving by more than 0.2% between the last two passes."""



def p1c():
    return [
        md(f"""# P1c · The covariance terms put back
{TAG}

P1b's two failing learners dropped the posterior's covariance. With the terms the mean-field frame names put back, exactly (the Kalman filter and smoother on the graph's own linear model), does learning in the loop stop drifting and running away, and how close to the best possible does it bring the graph?"""),
        headers("Part 4's fourth stage: EM on the graph's own linear model, every body sensed through sensor edges, "
                "the covariance terms exact and non-local (Noah, 9 Dec).",
                PART3, GOAL,
                "The full two-time covariance against each tick's own covariance and against smoothed means alone, "
                "and the sense noise told against learned, on P1b's nine layouts."),
        setup_cell("p1c", IMPORTS),
        code('F.ledger("p1c")'),
        md(P1C_QUESTION, slide=True),
        code('runs = F.ensure_results("p1c")'),
        md("## Evaluation by evaluation", slide=True),
        code("F.p1c_evals(runs);"),
        md("## Inspection report", slide=True),
        code('viz.inspection_report(F.p1c_expectations(runs), "P1c against its registered expectations")'),
        md(P1C_SAYS),
        code("F.log(runs)"),
    ]


P1C_QUESTION = r"""## The question

With sensor edges of finite precision the graph is a linear state-space model in its tanks and states, $\mathbf s(t) = [\mathbf z(t);\,\mathbf x(t)]$:

$$
\underbrace{\mathbf x(t{+}1) = \mathbf R\,\mathbf z(t) + r_0 + \mathbf w}_{\text{the readout predicts; } \mathbf w \sim \mathcal N(0,\ s_{\text{dyn}})},
\qquad
\underbrace{\mathbf z(t{+}1) = \mathbf A\,\mathbf z(t) + \mathbf B_1\,\mathbf x(t{+}1) + \mathbf B_2\,\mathbf x(t)}_{\text{the tanks, fixed}},
\qquad
\underbrace{\mathbf y(t) = \mathbf x(t) + \mathbf v}_{\text{sensor edges; } \mathbf v \sim \mathcal N(0,\ s_{\text{obs}})}
$$

The states' factor is the posterior over the whole path, a Gaussian process; the Kalman filter and smoother on $\mathbf s$ compute it exactly, and $\mathbf s$'s lag-one cross-covariance carries every two-time term through the tank's memory. The slow factors' updates are EM's:

$$
\mathbf r \leftarrow \Big(\sum_t \underbrace{\mathbb E[\mathbf z\mathbf z^\top]}_{\bar{\mathbf z}\bar{\mathbf z}^\top + \operatorname{Cov}\mathbf z}\Big)^{-1}\sum_t \underbrace{\mathbb E[\mathbf z\,x(t{+}1)]}_{\bar{\mathbf z}\,\bar x + \operatorname{Cov}(\mathbf z,\,x(t+1))},
\qquad
s_{\text{dyn}} \leftarrow \big\langle \mathbb E\big[(x(t{+}1) - \mathbf r^\top\mathbf z(t) - r_0)^2\big]\big\rangle
$$

in three forms: every term (**full**), the cross-time term dropped (**own**, a static mean field), and smoothed means alone (**point**, P1b's failing learners)."""

P1C_SAYS = r"""## What this says

**Put back exactly, the covariance terms stop both of P1b's failures, and learning in the loop beats clamping at the quietest level in 8 of 9 layouts. But at thirty evaluations exact EM closes less of the gap than registered, and no more than P1b's simpler learner did.** Five of the eight counts hold.

| Registered | Needed | Main | Quietest | |
|---|---|---|---|---|
| (1) Full EM beats the clamped graph | ≥ 8 of 9 | | 8 (median 1.0245 against 1.0434) | holds |
| (2) Full EM beats P1b's arm learned in the loop (32, 0.6) | ≥ 7 of 9 | | 4 (P1b's median 1.0208) | **fails** |
| (3) Full EM keeps at most a quarter of the clamped graph's excess | ≥ 7 of 9 | | 1 (median share 56%) | **fails** |
| (4) Full EM within 0.5% of the clamped graph | ≥ 7 of 9 | 7 (median +0.31%) | | holds |
| (5) No runaway: the dynamics' variance above σ²/100 throughout | 18 of 18 | 9 | 9 (lowest 0.073 σ²) | holds |
| (6) The sense noise, learned, settles at 0.3 to 0.9 σ² and predicts worse than told | ≥ 7 of 9 each | | 9 (median 0.57 σ²); 4 | **fails** |
| (7) The cross-time term dropped: worse than full EM and than the clamped graph | ≥ 14 of 18 | 9 | 8 | holds |
| (8) Point errors collapse | ≥ 14 of 18 | 8 | 9 | holds |

**What the exact terms fix.** Smoothed means alone, P1b's two failing learners exactly, collapsed as before: the dynamics' variance fell at every evaluation, to 0.0016 to 0.0028 σ² by the fourth, and the error rose to 1.18 to 1.34 times the exact filter's at the main level and 3.5 to 7.2 at the quietest. With every term, the variance never fell below 0.073 σ² (18 of 18) and nothing drifted. Keeping each tick's own covariance but dropping the cross-time term (a static mean field) did not run away either; it biased the readout instead and ended at 1.04 to 1.16 (17 of 18 worse than both full EM and the clamped graph; the exception, 1·2 at the quietest level, 1.044 against the clamped graph's 1.049).

**What they do not buy, at thirty evaluations.** At the quietest level full EM ended at a median 1.0245 against the clamped graph's 1.0434: it kept a median 56% of the clamped graph's excess, about what P1b's simpler learner kept (52% at (32, 0.6): the readout relearned on live tank states, the precision told), and it beat that learner in only 4 of 9. At the main level it ended slightly behind the clamped graph (median +0.31%; 0·0 at +0.81% and 2·0 at +0.56%).

**The sense noise, learned, helps rather than hurts.** It settled at 0.56 to 0.58 σ² in every layout, below the truth as registered, while the dynamics' variance settled near 0.46 σ²: the two noises trade against each other. But prediction was better than with the truth told in 5 of 9 (median 1.0206 against 1.0245).

**A check after the run (not graded): EM is slow here, and the likelihood wants far more dynamics noise than the one-tick residual.** On 0·0, where full EM ended behind the clamped graph at both levels:

- continued to 90 evaluations it reached 1.0442 (quietest) and 1.0103 (main), against the clamped graph's 1.0307 and 1.0051, its dynamics' variance still falling (0.048 and 0.031 σ²);
- with that variance held fixed and the readout alone learned by EM, a smaller variance gave both a higher likelihood and a better prediction (quietest: 1.0419 at 0.03 σ², 1.0509 at 1; main: 1.0106 at 0.03, 1.0368 at 1);
- yet the readout fit to the clean tilts, whose one-tick residual is tiny and white (0.00003 σ² at the quietest level), is a poor model of whole trajectories: with that residual as its dynamics' variance its log-likelihood is −161 per reading (EM's: +5.1) and it predicts at 2.62. The pendulums never damp, so a nearly deterministic model has no room for small errors in its frequencies.

Where EM's fixed point sits, and whether it beats the clamped graph there, stays open (`experiments/p1c_likelihood_check.py`).

**What this changes.** Under the registered decision, the local versions of the covariance terms (sampling, each unit's own curvature) have no reference worth matching yet. The precision rung goes back to Noah with three options (the plan's questions): leave the precisions told and move on, precision returning with the structure rung (recommended, as his 9 December call placed them); locate EM's fixed point; or give the noise room for the model's own errors (generalized coordinates of motion, as dynamic expectation maximization does). P2a, the maps with the senses clamped, does not depend on this and runs next.

**The limit, up front.** Three seeds and nine layouts, every body sensed, the restriction maps told. The thirty evaluations were set on one development layout where EM moved fast (1.003 there); on the graded layouts it was still moving. The run hit the 2-hour limit after seed 1, and seed 2 resumed from the same commit."""


def p2a():
    return [
        md(f"""# P2a · The restriction maps learned one tick at a time
{TAG}

Each spring's axis sets its restriction map. With every body sensed and the readout learning beside it, can each axis learn online from the errors near it alone, and does it land where Part 3's batch learner did?"""),
        headers("Part 4's fifth stage: the slow rung, today's maps (one axis per spring) learned locally and online, "
                "every body sensed and clamped.",
                PART3, GOAL,
                "Each spring's own Gauss-Newton step with its eligibility trace, from S0's start and from 20 to 40 "
                "degrees off, and the plain gradient, against S0's learned angles and the true axes, on the nine "
                "layouts."),
        setup_cell("p2a", IMPORTS),
        code('F.ledger("p2a")'),
        md(P2A_QUESTION, slide=True),
        code('runs = F.ensure_results("p2a")'),
        md("## Pass by pass", slide=True),
        code("F.p2a_curves(runs);"),
        md("## Spring by spring, against Part 3's learner", slide=True),
        code("F.p2a_springs(runs);"),
        md("## Inspection report", slide=True),
        code('viz.inspection_report(F.p2a_expectations(runs), "P2a against its registered expectations")'),
        md(P2A_SAYS),
        code("F.log(runs)"),
    ]


P2A_QUESTION = r"""## The question

Each spring $e$ has one free number, its axis $\theta_e$. Its restriction map reads the difference of its two bodies' tilts along $\mathbf n_e = (\cos\theta_e,\ \sin\theta_e)$, and the maps build the operator the tanks read:

$$
\mathbf K(\boldsymbol\theta) = \sum_e \underbrace{\mathbf v_e \mathbf v_e^\top}_{\mathbf v_e = \frac{1}{\sqrt2}[\,\mathbf n_e;\ -\mathbf n_e\,] \text{ at the spring's bodies}},
\qquad
\underbrace{\big[\ x_q(t),\ \ (\mathbf K\mathbf x)_q(t),\ \ (\mathbf K^2\mathbf x)_q(t{-}1)\ \big]}_{\text{copy } q\text{'s three tank inputs}}
$$

Per tick, after the senses arrive, every copy $q$ has an error, and every spring keeps an eligibility trace: how its axis has moved the copy's tank state, run forward through the same fixed tank (real-time recurrent learning; exact while the axes hold still):

$$
\underbrace{\varepsilon_q(t) = x_q(t) - \mathbf r^\top\mathbf z_q(t{-}1) - r_0}_{\text{copy } q\text{'s error}},
\qquad
\underbrace{\mathbf g_{qe}(t) = \mathbf W\,\mathbf g_{qe}(t{-}1) + \mathbf u \otimes \frac{\partial\,\text{inputs}_q(t)}{\partial \theta_e}}_{\text{the trace: zero beyond the spring's bodies and their neighbours}},
\qquad
\psi_{qe} = \mathbf r^\top\mathbf g_{qe}(t{-}1)
$$

Each spring then takes its own Gauss-Newton step, its curvature remembered over about one pass:

$$
\underbrace{H_e \leftarrow \lambda_\theta H_e + \sum_q \psi_{qe}^2}_{\text{the spring's own curvature}},
\qquad
\theta_e \leftarrow \theta_e + \frac{\sum_q \varepsilon_q\,\psi_{qe}}{H_e}
$$

The sums run over the copies the spring's messages reach and the 20 training runs streamed in parallel. The readout learns beside it by recursive least squares with a shorter memory (about half a pass): two rungs of the ladder on two clocks. The plain gradient replaces $1/H_e$ by a fixed step."""

P2A_SAYS = r"""## What this says

**The restriction maps learn locally and online to the batch learner's quality.** Each spring takes its own Gauss-Newton step from the errors of the bodies its messages reach, and the readout learns beside it. From S0's start, the angles land where Part 3's batch learner put them, and the graph predicts as well as with the true axes told. All eight counts hold.

| Registered | Needed | Main | Quietest | |
|---|---|---|---|---|
| (1) From S0's start, the median angle error at most twice S0's learned angles' | ≥ 7 of 9 each | 9 (0.013° against 0.010°) | 9 (0.005° against 0.006°) | holds |
| (2) One tick within 0.5% (main), 1% (quietest) of the told graph's | ≥ 7 of 9 each | 9 (median +0.05%) | 9 (+0.23%) | holds |
| (3) And within 0.5% of S0's learned angles' | ≥ 7 of 9 each | 9 (−0.02%) | 9 (−0.09%) | holds |
| (4) Every spring within 0.01° of its final angle by pass 8 | ≥ 8 of 9 each | 8 | 8 | holds |
| (5) From 20 to 40 degrees off, every spring within 0.01° of where it lands from S0's start | ≥ 7 of 9 each | 9 | 8 | holds |
| (6) The plain gradient: worse at the quietest level, within 0.3% at the main | ≥ 7 of 9 each | 9 (+0.00%) | 8 (1.0452 against 1.0433) | holds |
| (7) The online readout as it stands within 0.5% of the closed one | ≥ 7 of 9 each | 9 (+0.08%) | 7 (+0.16%) | holds |
| (8) Every trace exactly zero beyond its spring's bodies and their neighbours | 54 of 54 | | | holds |

**From S0's start, S0's precision.** S0's start, the closed-form Granger-style fit, sat 0.11 to 0.65 degrees off (median 0.38), and its one tick was 1.08 to 3.01 times the exact filter's error: a fraction of a degree costs a lot. From there the local rule ended at a median 0.013 degrees off at the main level and 0.005 at the quietest. S0's learned angles (Adam on the energy cross-fitted over the twenty runs) sat at 0.010 and 0.006; S0's plain Adam arm at 0.025 and 0.012. Spring by spring the two learners scatter about the same line (the figure above). With the readout re-solved at the learned angles, the one tick sat a median +0.05% (main) and +0.23% (quietest) from the told graph's, and −0.02% and −0.09% from S0's learned angles'.

**It settles in a few passes.** Every spring was within 0.01° of its final angle by pass 8 in 16 of 18 settings. After that the passes replay the same data, so the rule sits at a fixed point of the pass.

**From far off, the same place, with one exception.** From 20 to 40 degrees off, at random signs, it landed exactly where it lands from S0's start in 17 of 18. The exception, 1·2 at the quietest level, slid the other way: its springs drifted from a median 31 to 43 degrees off, toward the perpendicular, while its error fell slowly, from 7.8 to 7.4 times the exact filter's. That is a second basin, reachable from a start that far off. (Before the run, a development check found two far starts wandering because their first steps used a curvature summed over only a few ticks. Each spring now fills its curvature memory during the readout's first pass; see the plan's changes.)

**Each spring's own curvature matters where the errors are small.** The plain gradient (a fixed step, set on the development seed at the main level) matched the Gauss-Newton step there (median +0.00%) and fell short at the quietest level in 8 of 9 (1.0452 against 1.0433). Its step does not scale with the curvature, which shrinks with the noise.

**What this changes.** The slow rung no longer needs a batch: each spring keeps one number (its curvature, summed from its own trace) and reads only the errors of the bodies its messages reach, two hops at most. This is the rule P2b's directed maps start from, once Noah has answered P2b's questions.

**The limit, up front.** Every body sensed and clamped, the structure told (which pairs have springs), one axis per spring, twenty runs replayed for forty passes. The far start sometimes finds the second basin."""

NOTEBOOKS = {"p0_readouts": p0, "p1_states": p1, "p1b_sensors": p1b, "p1c_em": p1c, "p2a_maps": p2a}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="notebooks to build (default: all)")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--html", action="store_true")
    a = ap.parse_args()
    build(STUDY, NOTEBOOKS, a.names, a.execute, a.html)
