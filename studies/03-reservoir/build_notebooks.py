"""Build the R series' presentation notebooks (reservoirs as tanks), then execute and export.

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
TAG = ("*R series of network-spectral-predictor · reservoirs as tanks: the same memory for every body, the graph only "
       "in the readout · actual = generated world, nominal = prediction*")
NOW = ("Stage 1.5, part A: the sheaf model transfers learned maps through each spring's axis, finds the wiring and "
       "learns the axes (A1–A6). Step 2's H1 inferred hidden rates from measured angles with step 1's maps frozen; the "
       "best filter there, the Kalman filter, needs noise settings that H2 still has to learn.")
IMPORTS = "from nsp import config, sheaf, viz, reservoir as rs"


def r1():
    return [
        md(f"""# R1 · Tanks: the same memory for every body, the graph only in the readout
{TAG}

Every body gets its own sealed tank, and all tanks are alike: a fixed bank of fading traces of the body's own readings. Nothing crosses between tanks. The only learned part is the readout, which predicts each body's next reading from its own tank and from its neighbours' tanks seen through lenses: the sheaf's restriction maps. How close does that get to the best possible predictor?"""),
        headers("The R series, first rung: reservoirs as the flat model's memory, with the graph and the sheaf living "
                "only in the readout. Rerun on 3 Dec against a corrected yardstick.", NOW,
                "A memory that needs no model of its own: one tank design for every body and every task, all learning "
                "linear and local in the readout, predicting as well as the best filter that knows the true model.",
                "Only tilts are measured, with sense noise, while random jolts disturb the rates. Identical diffusive "
                "tanks feed one shared readout through the lenses. We compare it with the oracle Kalman filter (true "
                "model, true noise), a dense random reservoir of the same size and a three-number physics-shaped model, "
                "and ask whether transfer entropy between tanks can see the springs. The first run's yardstick "
                "flattered the tanks; both versions are shown."),
        setup_cell("r1", IMPORTS),
        code('F.ledger("r1")'),
        md(r"""## The question

The world is stage 1.5's: spherical pendulums on springs that pull only along their own axes, small swings. Now only the tilts are measured, and unmodelled forces jolt the rates:

$$\underbrace{\ddot q}_{2n\text{ tilts}}=-\Big(\underbrace{\omega_0^2 I}_{\text{each pendulum}}+\underbrace{\kappa L_{\mathcal F}}_{\text{springs, along their axes}}\Big)\,q+\underbrace{\eta}_{\text{rate jolts}},\qquad\underbrace{y_v(t)}_{\text{measured}}=q_v(t)+\underbrace{\epsilon_v(t)}_{\text{sense noise}}$$

with $q$ every body's two tilts, $L_{\mathcal F}$ the sheaf Laplacian (A2), $\eta$ random jolts to the rates of variance $q_\eta$ per step, and $\epsilon$ sense noise of size $\sigma$ (1% of the swing). The rates are hidden, so a predictor must remember.

**The tank.** Each body's readings are first rotated into its own frame, the principal axes of its springs ($R_v$), then fed to a bank of fading traces, the same for every body and both directions:

$$\tilde y_v=R_v^{\top}y_v,\qquad z_{v,k}(t)=\underbrace{\mu_k}_{e^{-1/\tau_k}}\,z_{v,k}(t-1)+(1-\mu_k)\,\tilde y_v(t-1),\qquad \tau_k=\underbrace{1,\,2,\,4,\,\dots,\,64}_{\text{octaves}}\text{ ticks}$$

so body $v$'s tank holds $f_v(t)=\big[\tilde y_v(t),\,z_{v,1}(t),\dots,z_{v,7}(t)\big]$: 8 numbers per direction.

**The shared readout.** One set of 16 numbers for every body, fitted by least squares on the one-step error:

$$\hat{\tilde y}_v(t+1)=\sum_{k=0}^{7}\underbrace{a_k\,f_{v,k}(t)}_{\text{own tank}}+\sum_{k=0}^{7}\underbrace{c_k\,\big(\tilde L_{\mathcal F}\,f_k(t)\big)_v}_{\substack{\text{neighbours' tanks,}\\ \text{through the lenses}}},\qquad\tilde L_{\mathcal F}=R^{\top}L_{\mathcal F}R$$

with $R=\operatorname{blockdiag}(R_v)$, so $\tilde L_{\mathcal F}$ is the sheaf Laplacian written in body frames: each lens carries a neighbour's frame into the body's own, through the spring's axis. The weights are scalars times vectors, so the readout cannot tell one orientation from another, and the frames should change nothing.

**The yardstick.** The oracle knows the true model and both noise levels. As first registered it was the steady-state Kalman filter started from zero, and the score was the one-step error against the measured next tilt. After the first run, two corrections (see *The yardstick, corrected*): the oracle is now the exact Kalman filter, started from the true prior on the initial state, the best any predictor can do at every step; and the error is measured against the clean next tilt. For any predictor $\hat y$ built from the readings up to $t$,

$$\underbrace{\mathbb E\,\big\|y(t+1)-\hat y(t+1)\big\|^2}_{\text{one-step error, as registered}}=\underbrace{\mathbb E\,\big\|q(t+1)-\hat y(t+1)\big\|^2}_{\substack{\text{against the clean next tilt:}\\ \text{the predictor's part}}}+\underbrace{2n\,\sigma^2}_{\substack{\text{the next reading's}\\ \text{sense noise}}}$$

because the next reading's noise is independent of everything the predictor has seen. Only the middle term depends on the predictor, so gaps are compared there, as ratios of error variance.

Also compared: each body its own full readout on its own and its neighbours' tanks; each body a full readout on every tank; one dense random reservoir of the same total size driven by every body (its spectral radius chosen on held-out runs); and $q(t+1)=a\,q(t)+b\,q(t-1)+c\,(L_{\mathcal F}q)(t)$, three numbers with one step of memory.

**Prediction.** With a delay line and no noise the shared readout is exact to first order (checked in `tests/test_reservoir.py`), and a spread of fading traces is a filter bank, so with noise it should approach the oracle filter. Conditioning on the other tanks should let transfer entropy see the springs; without conditioning, indirect paths should blur it.
**Pass if** (as registered) the shared readout is within 5% of the oracle's one-step error at every rate-jolt level; transfer entropy conditioned on the other tanks separates springs from the rest at AUROC ≥ 0.9; and the frames change the shared readout's predictions by less than $10^{-9}\sigma$. The corrected comparison came after the first run, so it carries no pass mark: it is reported beside the registered one.""", slide=True),
        code('runs = F.ensure_results("r1")'),
        md("## What a tank remembers", slide=True),
        code("F.tank_kernels(runs[0], world.dt);"),
        md("## The yardstick, corrected", slide=True),
        code("F.r1_oracle(runs);"),
        code("""import numpy as np
levels = list(runs[0]["metrics"]["summary"]["clean"])
q = F.main_q(runs)
ratio = lambda m, qq=q: F.per_layout(runs, lambda row: row["clean"][qq][m] / row["clean"][qq]["exact"])
g = lambda m, qq=q: ratio(m, qq) - 1
reg = lambda m, qq=q: F.per_layout(runs, lambda row: row["errors"][qq][m] / row["errors"][qq]["kalman"] - 1)
emp = lambda qq: F.per_layout(runs, lambda row: row["clean"][qq]["exact"] / row["exact_clean_theory"][qq])
share = lambda qq: F.per_layout(runs, lambda row: 1 / (1 + row["clean"][qq]["exact"]))
agree = max(np.abs(ratio("kalman", qq) - 1).max() for qq in levels[1:])
F.say(f"Started from zero, the steady-state filter has not settled when scoring starts in the quietest world: over the "
      f"scored window its error variance on the clean next tilt is {F.spread(ratio('kalman', levels[0]))}× the exact "
      f"filter's. At the other two levels the two agree to within {viz.pct(agree, 2)} on every layout. The exact filter "
      "matches its own expectation (empirical ÷ expected: " + ", ".join(F.spread(emp(qq)) for qq in levels) + ").")
F.say("Sense noise is " + ", ".join(viz.pct(share(qq).mean()) for qq in levels) + " of the exact filter's one-step "
      "error variance at the three levels. Measured on the total, a gap shrinks to the clean part's share of it, and "
      f"roughly halves again as an RMS: the registered {viz.pct(reg('shared1').mean())} above the oracle at the main "
      f"level is {viz.pct(g('shared1').mean())} more error variance on the clean next tilt.")"""),
        md("## Prediction one step ahead", slide=True),
        code("F.r1_errors(runs);"),
        code("""n = runs[0]["metrics"]["learned_numbers_layout0"]
F.say(f"At the main rate-jolt level the shared tank readout, {n['shared1']} learned numbers, has "
      f"{viz.pct(g('shared1').mean())} more error variance on the clean next tilt than the exact oracle (worst layout "
      f"{viz.pct(g('shared1').max())}); two hops, {viz.pct(g('shared2').mean())}. Per-body readouts with {n['local']:,} "
      f"and {n['all']:,} numbers: {viz.pct(g('local').mean())} and {viz.pct(g('all').mean())}; the dense reservoir of "
      f"the same size, {viz.pct(g('dense').mean())}; the physics-shaped model, with one step of memory, "
      f"{F.spread(ratio('physics'))}×.")"""),
        code("""mem = lambda qq, k: F.per_layout(runs, lambda row: row["oracle_memory"][qq][k])
F.say("The gap grows as the world gets quieter: " + ", ".join(f"{viz.pct(g('shared1', qq).mean())} at q = {float(qq):.0e}"
      for qq in levels) + " (two hops: " + ", ".join(viz.pct(g('shared2', qq).mean()) for qq in levels) + "). The "
      "quieter the world, the longer the best filter remembers: once settled, its slowest mode fades over "
      + ", ".join(viz.fmt(mem(qq, 'slowest_ticks').mean()) for qq in levels) + " ticks at the three levels, ringing "
      f"with a period of about {viz.fmt(mem(levels[0], 'slowest_period_ticks').mean())} ticks in the quietest world. "
      "Seven octave-spaced decays can follow a short memory, but not a long, ringing one.")
worst = max(reg("shared1", qq).max() for qq in levels)
F.say(f"As registered (RMS one-step error against the measured tilt, over the steady-state filter), the shared readout "
      f"is {viz.pct(reg('shared1').mean())} above it at the main level and at most {viz.pct(worst)} anywhere: inside "
      "the 5% pass mark.")"""),
        md("## How much data it takes", slide=True),
        code("F.r1_curves(runs);"),
        code("""m0 = runs[0]["metrics"]
rel = (np.concatenate([r["arrays"]["curves_clean"] for r in runs])
       / F.per_layout(runs, lambda row: row["clean"][q]["exact"])[:, None, None])
med = {m: np.median(rel[:, i], 0) - 1 for i, m in enumerate(m0["curve_models"])}
sizes = m0["curve_sizes"]
F.say(f"With {sizes[0]} training steps ({sizes[0] * world.dt:g} s of data) the shared readout has "
      f"{viz.pct(med['shared1'][0])} more error variance than the oracle; by {sizes[4]} steps, "
      f"{viz.pct(med['shared1'][4])}; at {sizes[-1]:,}, {viz.pct(med['shared1'][-1])}. Past a few hundred steps more "
      "data barely helps: what remains is the tank's coarseness, not a shortage of data. At "
      f"{sizes[-1]:,} steps the per-body readouts are still {viz.pct(med['local'][-1])} (neighbours) and "
      f"{viz.pct(med['all'][-1])} (all tanks) above the oracle, and the dense reservoir is at "
      f"{viz.fmt(med['dense'][-1] + 1)}× its error variance.")"""),
        md("## Recovering the hidden state", slide=True),
        code("F.r1_state(runs);"),
        code("""se = lambda k, part: F.per_layout(runs, lambda row: row["state_vs_oracle"][k][part])
ks = {k: np.mean([r["metrics"]["summary"]["oracle_state_error"][k] for r in runs])
      for k in ("positions_over_sigma", "rates_over_sigma_omega0")}
F.say(f"The exact oracle's filtered tilts are off by {viz.fmt(ks['positions_over_sigma'])}σ and its rates by "
      f"{viz.fmt(ks['rates_over_sigma_omega0'])}σω₀. Read from all tanks with shared weights (two hops), the state "
      f"comes back with {F.spread(se('tanks_shared', 'positions'))}× the oracle's error variance for tilts and "
      f"{F.spread(se('tanks_shared', 'rates'))}× for rates. With each body's own full weights on every tank it comes "
      f"back worse, {F.spread(se('tanks_all', 'positions'))}× and {F.spread(se('tanks_all', 'rates'))}×: many weights "
      "fitted on smooth, strongly correlated rows. One body's own tank alone misses its own rate badly "
      f"({F.spread(se('tanks_own', 'rates'))}×): its neighbours' pulls are part of its motion. The dense reservoir: "
      f"{F.spread(se('dense', 'positions'))}× and {F.spread(se('dense', 'rates'))}×.")"""),
        md("## What transfer entropy between tanks sees", slide=True),
        code("F.r1_te(runs);"),
        code("""te = lambda kind: F.per_layout(runs, lambda row: row["te_auroc"][kind])
F.say(f"Conditioned on every other tank, transfer entropy from tank u to body v's next reading separates springs from "
      f"the rest at AUROC {F.spread(te('conditional'))} over {len(te('conditional'))} layouts. Conditioned only on v's own "
      f"tank it scores {F.spread(te('pairwise'))}: a body two springs away still helps, through the body between.")"""),
        md("## One body, one stretch", slide=True),
        code("F.r1_example(runs[0], world.dt);"),
        md("## Do the frames change anything?"),
        code("""fd = max(r["metrics"]["summary"]["frames_max_diff"] for r in runs)
F.say(f"Fitting the shared readout without the frames changes its predictions by at most {viz.fmt(fd, 2)}σ: rotation "
      "commutes with a tank that treats both directions alike and with scalar weights. The frames will matter once the "
      "tanks are nonlinear.")"""),
        md("## Inspection report", slide=True),
        code("""rows = [
    {"characteristic": "As registered: shared readout ÷ steady-state oracle, RMS one-step error, main level",
     "nominal": 1.0, "actual": float(1 + reg("shared1").mean()), "deviation": float(reg("shared1").mean()),
     "tolerance": 0.05},
    {"characteristic": "As registered: the same, worst layout and level", "nominal": 1.0, "actual": float(1 + worst),
     "deviation": float(worst), "tolerance": 0.05},
    {"characteristic": "Transfer entropy AUROC, conditioned on the other tanks", "nominal": float(te("conditional").mean()),
     "tolerance": "≥ 0.9", "status": "in" if te("conditional").min() >= 0.9 else "out"},
    {"characteristic": "Frames on vs off, max change (÷ σ)", "nominal": 0.0, "actual": fd, "deviation": fd,
     "tolerance": 1e-9},
]
for qq in levels:
    v = ratio("shared1", qq)
    rows.append({"characteristic": f"Corrected: shared readout ÷ exact oracle, error variance on the clean next tilt, "
                                   f"q = {float(qq):.0e}", "nominal": 1.0, "actual": float(v.mean()),
                 "deviation": float(v.mean() - 1), "tolerance": "none registered", "status": "reported"})
viz.inspection_report(rows, title="Tanks against the oracle, 3 seeds × 4 layouts")"""),
        md(r"""## What the correction changes

As registered, R1 passes. On the corrected yardstick the octave tank is visibly coarse at the main level and far off in the quietest world, where the best filter keeps ringing for long. The registered result was not wrong, but it was measured on a scale made mostly of sense noise, against an oracle that in the quietest world had not settled. R1w asks what closes the gap.

## Next

- **R1w** (redone on this yardstick): what closes the gap, more numbers or ringing modes tuned to the data's band.
- **R2**: several horizons from the same tanks, with reach growing with the horizon, transferred unchanged to layouts never seen.
- **R3**: rewiring, with the graph selected from data (transfer entropy is the candidate rule) and the readout's lenses switched.
- **Nonlinear swings**: nonlinear tanks, the frames doing real work, and edge tanks fed by the difference across each spring."""),
        md(r"""## Log

- **3 Dec, first run.** Scored the RMS one-step error against the measured next tilt, over the steady-state Kalman filter started from zero. The shared readout came within 0.6% at the main level and passed.
- **3 Dec, rerun.** Checking the numbers turned up two problems. Sense noise is most of the one-step error, so the total hides the gaps. And in the quietest world the steady-state filter, started from zero, had not settled when scoring began, so the yardstick itself was off. The rerun adds the exact Kalman filter (`nsp.reservoir.kalman_exact`, from the true prior) and scores against the clean next tilt, with the registered numbers kept beside it. Also new: random streams named per layout and run (tanks of any size see the same data, so every number moved slightly from the first run), the state read with shared weights, and the settled filter's own memory."""),
        code("F.log(runs)"),
    ]


def r1w():
    return [
        md(f"""# R1w · When does ringing water beat settling water?
{TAG}

R1's tanks settle: every trace is a plain decay. Water can also ring: a ringing mode carries phase, so it might hold an oscillating system's state with fewer numbers. Same layouts, same runs and the same oracle as R1; only the tank changes."""),
        headers("The R series, first rung, second test: R1's comparison with wave-like tanks, redone on 3 Dec with "
                "R1's corrected yardstick.",
                "R1, on the corrected yardstick: identical octave tanks feeding one shared readout of 16 numbers "
                "recover the hidden state well and find every spring by transfer entropy, but leave a clear gap to the "
                "exact Kalman filter on the clean next tilt, largest in the quietest world, where the best filter "
                "keeps ringing for long.",
                "A memory that needs no model of its own: one tank design for every body and every task, all learning "
                "linear and local in the readout, predicting as well as the best filter that knows the true model.",
                "Seven tanks on R1's exact layouts and runs. At R1's size (8 numbers per direction): R1's tank and two "
                "that trade its slow decays for ringing modes. At 14: R1's tank plus six numbers, as denser decays, as "
                "three ringing modes tuned to the band of the training data's spectrum, or as three tuned to twice or "
                "half that band."),
        setup_cell("r1w", IMPORTS),
        code('F.ledger("r1w")'),
        md(r"""## The question

A ringing mode turns as it fades. For body $v$'s reading in its own frame, $\tilde y_v$:

$$z_{v,k}(t)=\underbrace{e^{-1/\tau_k}}_{\text{fades}}\;\underbrace{e^{\,i\,2\pi/T_k}}_{\text{turns per tick}}\;z_{v,k}(t-1)+\big(1-e^{-1/\tau_k}\big)\,\tilde y_v(t-1),\qquad\text{features: }\operatorname{Re}z_{v,k},\ \operatorname{Im}z_{v,k}$$

with $\tau_k$ its decay time and $T_k$ its period, both in ticks (20 ticks = 1 s). A ringing mode costs two numbers, a decay ($T_k=\infty$) one.

**Why ringing might matter.** The best filter is itself a bank of modes. Once settled, the Kalman filter updates its estimate of the state as

$$\hat x(t\,|\,t)=\underbrace{(I-KC)\,\Phi}_{\text{its own memory}}\;\hat x(t-1\,|\,t-1)+\underbrace{K}_{\text{gain}}\;y(t)$$

with $\Phi$ the true one-step map, $C$ picking the tilts out of the state and $K$ the settled gain. The eigenvalues of $(I-KC)\,\Phi$ are complex: the filter remembers by ringing near the networks' own frequencies, and the fewer the jolts, the longer it rings. A bank of real decays has to imitate that ringing; a ringing mode in the right band does it directly.

**Tuning from data.** The band is read off the training runs, not the model: the power-weighted 20, 50 and 80% quantiles of the readings' frequencies give three periods $T_1<T_2<T_3$. The tanks:

| Tank | Numbers per direction | Decays (ticks) | Ringing modes (decay time; period), ticks |
| --- | --- | --- | --- |
| R1's octave decays | 8 | 1, 2, 4, 8, 16, 32, 64 | none |
| fast decays + ringing off the band | 8 | 1, 2, 4 | (16; 32), (64; 128) |
| fast decays + ringing near the pendulum | 8 | 1, 2, 4 | (16; 32), (64; 64) |
| half-octave decays | 14 | 1, 1.4, 2, 2.8, …, 64 | none |
| R1's + 3 ringing in the data's band | 14 | R1's seven | (32; $T_1$), (32; $T_2$), (32; $T_3$) |
| R1's + 3 ringing at 2× the band | 14 | R1's seven | (32; $2T_1$), (32; $2T_2$), (32; $2T_3$) |
| R1's + 3 ringing at ½× the band | 14 | R1's seven | (32; $T_1/2$), (32; $T_2/2$), (32; $T_3/2$) |

The shared readout learns 2 numbers per tank feature on one hop and 3 on two hops: 16 and 24 for the small tanks, 28 and 42 for the large ones.

**Reading the result.** Exploratory, no pass mark. Scored as R1 now is: error variance on the clean next tilt over the exact Kalman filter's.""", slide=True),
        code('runs = F.ensure_results("r1w")'),
        md("## What each tank remembers", slide=True),
        code("F.r1w_kernels(runs[0]);"),
        md("## The gap at each noise level", slide=True),
        code("F.r1w_gap(runs);"),
        code("""import numpy as np
names = F.variants(runs)
levels = list(runs[0]["metrics"]["variants"]["diffusive"]["summary"]["clean"])
quiet, q = levels[0], str(cfg["r1w"]["q"])
G = lambda v, qq, m="shared2": F.gap(runs, v, qq, m)
short = lambda v: F.VNAMES[v].rsplit(" (", 1)[0]
F.say("At R1's size, on two hops, from the quietest level to the most jolted: " + "; ".join(
    f"{short(v)}, " + ", ".join(viz.pct(G(v, qq).mean()) for qq in levels) for v in names[:3]) + ". Trading slow "
    "decays for ringing helps a little at the main level only when a mode rings near the pendulum's period, and costs "
    "in the quietest world.")
F.say("At 14 numbers the main level closes whatever the six extra numbers are: " + ", ".join(
    f"{viz.pct(G(v, q).mean())} ({short(v)})" for v in names[3:]) + f", against {viz.pct(G('diffusive', q).mean())} "
    "for R1's tank. The octave ladder was too coarse.")
F.say(f"The quietest world separates them. On two hops, ringing in the data's band leaves "
      f"{viz.pct(G('ring_band', quiet).mean())} (worst layout {viz.pct(G('ring_band', quiet).max())}), against "
      f"{viz.pct(G('half_octave', quiet).mean())} for denser decays and {viz.pct(G('ring_slow', quiet).mean())} and "
      f"{viz.pct(G('ring_fast', quiet).mean())} for ringing at twice and half the band. On one hop it leaves "
      f"{viz.pct(G('ring_band', quiet, 'shared1').mean())} (denser decays: "
      f"{viz.pct(G('half_octave', quiet, 'shared1').mean())}): the band needs the second hop too.")
d = G("ring_band", quiet) - G("half_octave", quiet)
F.say(f"Paired on the same layouts and runs, ringing in the band beats denser decays in the quietest world on "
      f"{int((d < 0).sum())} of {len(d)} layouts, by {viz.pct(-d.mean())} of the oracle's error variance on average.")"""),
        md("## Where the band comes from"),
        code("""per = {qq: np.array([p[qq] for r in runs for p in r["metrics"]["variants"]["ring_band"]["ring_periods"]])
       for qq in levels}
drift = max(np.abs(per[qq].mean(0) - per[q].mean(0)).max() for qq in levels)
modes = np.array([p for r in runs for p in r["metrics"]["mode_periods"]])
lone = 2 * np.pi / (cfg["world"]["omega0"] * cfg["world"]["dt"])
mem = lambda qq, k: np.array([m[qq][k] for r in runs for m in r["metrics"]["oracle_memory"]])
F.say(f"From the training runs alone, the band's three periods come out at "
      f"{', '.join(viz.fmt(x) for x in per[q].mean(0))} ticks on average at the main level, and within "
      f"{viz.fmt(drift, 2)} ticks of that at every level. The networks' own modes, from the true model, run from "
      f"{viz.fmt(modes.min())} to {viz.fmt(modes.max())} ticks, and {viz.pct(np.isclose(modes, lone, rtol=1e-3).mean())} "
      f"of them sit at the lone pendulum's {viz.fmt(lone)}: motions that stretch no spring, the sheaf's global sections.")
F.say("Once settled, the Kalman filter's slowest mode fades over " + ", ".join(
    f"{viz.fmt(mem(qq, 'slowest_ticks').mean())} ticks at q = {float(qq):.0e}" for qq in levels) + ". In the "
    f"quietest world it rings with a period of about {viz.fmt(mem(quiet, 'slowest_period_ticks').mean())} ticks "
    f"(band found from the data: {viz.fmt(per[quiet].mean(0)[0])} to {viz.fmt(per[quiet].mean(0)[-1])}).")"""),
        md("## Hidden state", slide=True),
        code("F.r1w_state(runs);"),
        code("""st = lambda v, part, k="tanks_shared": F.per_variant_layout(runs, v, lambda e, c, s: s[k][part])
big = names[3:]
rng_ = lambda part: (f"{viz.pct(min(st(v, part).mean() for v in big) - 1)} to "
                     f"{viz.pct(max(st(v, part).mean() for v in big) - 1)}")
F.say(f"Read with shared weights from all tanks, the 14-number tanks recover the hidden state with {rng_('positions')} "
      f"more error variance than the oracle for tilts and {rng_('rates')} for rates, against "
      f"{viz.pct(st('diffusive', 'positions').mean() - 1)} and {viz.pct(st('diffusive', 'rates').mean() - 1)} for R1's tank. "
      f"Read with each body's own full weights instead, the bigger tanks do worse: rates at "
      f"{viz.fmt(st('ring_band', 'rates', 'tanks_all').mean())}× for ringing in the band, against "
      f"{viz.fmt(st('diffusive', 'rates', 'tanks_all').mean())}× for R1's tank. The extra weights cost more than the "
      "extra features give.")"""),
        md("## Inspection report", slide=True),
        code("""rows = []
for v in names:
    for qq in (quiet, q):
        x = G(v, qq)
        rows.append({"characteristic": f"{F.VNAMES[v]}: two hops, q = {float(qq):.0e}", "nominal": 0.0,
                     "actual": float(x.mean()), "deviation": float(x.mean()), "tolerance": 0.05})
viz.inspection_report(rows, title="Extra error variance over the exact oracle on the clean next tilt, against a 5% "
                                  "reference band (not a registered pass mark), 3 seeds × 4 layouts")"""),
        md(r"""## What this says

Ringing water earns its place where the best filter itself rings for long: a quiet world, where it carries the networks' oscillations over many periods. There, three ringing modes tuned to the data's band close what six more decays cannot. Where jolts are frequent, memory is short, and any fine enough ladder of decays will do. The tuning comes from the spectrum of what is measured, not from the model: one uniform tank per world, tuned once from its data.

The first R1w called ringing a tie. At equal size and on the main level that is roughly still true; what it could not see was the octave ladder's coarseness and the quiet world's gap, both hidden by the registered yardstick.

**Default from here:** R1's octave decays plus three ringing modes in the data's band (14 numbers per direction), read on two hops. Places where ringing should matter more still: long horizons (R2), gaps in the readings, and nonlinear swings.

## Log

- **3 Dec, first R1w.** Five tanks at 8 numbers per direction, scored like the first R1 (RMS one-step error against the measured tilt, over the steady-state filter). Two tanks with no fast decays lost by one to two points; trading the slow half for ringing was a tie within half a point. Conclusion then: short memory decides, ringing ties.
- **3 Dec, redone.** On R1's corrected yardstick, with tanks of 14 numbers added (denser decays; ringing tuned to the data's band, and to twice and half of it), the shared readout on two hops, and the state read with shared weights. The two tanks without fast decays were not rerun."""),
        code("F.log(runs)"),
    ]


NOTEBOOKS = {"r1_tanks": r1, "r1w_waves": r1w}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--html", action="store_true")
    args = ap.parse_args()
    build(STUDY, NOTEBOOKS, args.names, args.execute, args.html)
