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


def r2():
    return [
        md(f"""# R2 · Horizons: how far ahead, how far across, and onto layouts never seen
{TAG}

R1 and R1w asked how well identical tanks predict one step ahead. R2 asks three more things of the same tanks: how the error grows with the horizon, how far through the graph the readout has to look to predict that far ahead, and whether one readout fitted on some layouts predicts others it has never seen."""),
        headers("The R series, second rung: prediction many steps ahead from the same identical tanks, and transfer "
                "across layouts.",
                "R1w: identical tanks of octave decays plus three ringing modes in the data's band, read by one shared "
                "readout on two hops (42 numbers), come within 0.6% of the exact Kalman filter's one-step error "
                "variance at the main noise level and 4% in the quietest world.",
                "A memory that needs no model of its own: one tank design for every body and every task, all learning "
                "linear and local in the readout, predicting as well as the best filter that knows the true model.",
                "The same tanks predict 1, 4, 16 and 64 steps ahead through readouts reaching 1, 2, 3 and 5 hops into "
                "the graph, fitted on the layout itself or on the seed's other layouts, and are scored against the "
                "exact Kalman filter's prediction the same number of steps ahead."),
        setup_cell("r2", IMPORTS),
        code('F.ledger("r2")'),
        md(r"""## The question

**The light cone.** For small swings and no jolts, the tilts obey a three-term recurrence, and running it forward $h$ steps gives a polynomial in the one-step map:

$$q(t+1)=2X\,q(t)-q(t-1)\quad\Longrightarrow\quad q(t+h)=\underbrace{U_{h-1}(X)}_{\text{degree }h-1\text{ in }X}\,q(t+1)-U_{h-2}(X)\,q(t),\qquad X=\cos(\Delta t\,\Omega),\quad\Omega^2=\underbrace{\omega_0^2 I}_{\text{pendulums}}+\underbrace{\kappa L_{\mathcal F}}_{\text{springs}}$$

with $q$ every body's two tilts, $U_k$ the Chebyshev polynomials of the second kind ($U_0=1$, $U_1=2X$, $U_{k+1}=2X\,U_k-U_{k-1}$), $\Delta t$ the sampling step, $\omega_0$ a lone pendulum's frequency, $\kappa$ the spring stiffness and $L_{\mathcal F}$ the sheaf Laplacian. Each power of $X$ brings in more powers of $L_{\mathcal F}$, and each power of $L_{\mathcal F}$ reaches one spring further. So the further ahead, the further through the graph a predictor must look.

**The readout.** One readout per horizon $h$, shared by every body and both directions, on the tanks' features $f_k(t)$ in body frames:

$$\hat{\tilde y}_v(t+h)=\sum_{j=0}^{r}\;\sum_{k}\;\underbrace{w^{(h)}_{jk}}_{\text{learned}}\;\big(\hat L^{\,j}f_k(t)\big)_v,\qquad\hat L=\tfrac14\,\tilde L_{\mathcal F}$$

with $r$ the **reach** (the highest power of the lens, so the number of hops the readout sees), $\tilde L_{\mathcal F}$ the sheaf Laplacian in body frames and $\tfrac14$ one fixed scale for every layout (about its largest eigenvalue; it only helps the fit's conditioning). Two tanks: R1's octave decays (8 numbers per direction) and R1w's default, the octave decays plus three ringing modes in the training data's band (14). The readout learns $(r+1)\times$ that many numbers.

**Transfer.** The weights $w^{(h)}_{jk}$ belong to lens powers and tank features, not to bodies or springs, so the same numbers apply to any layout: its own frames and its own lens carry its geometry. Each layout is predicted by a readout fitted on the seed's other three layouts and applied unchanged, with the ringing tank's band read off those other layouts too. To keep the comparison fair, that fit gets as many training runs in all as the home fit (20, split 7, 7 and 6); a second transfer fit gets all 60.

**The yardstick.** The exact Kalman filter's state carried $h$ steps by the true map, $\hat q(t+h)=C\,\Phi^h\,\hat x(t\,|\,t)$, with $\Phi$ the one-step map and $C$ picking the tilts out of the state. Errors are measured on the clean tilts $h$ steps ahead, over the same stretch of every run for every horizon.

**Prediction.** The best reach grows with the horizon. Transfer costs little, because nothing in the readout belongs to a particular layout. Ringing keeps its edge at long horizons.
**Pass if** (registered before the run) with the same amount of training data, a readout applied unchanged to an unseen layout stays within 1.2× of the home fit's error variance at every horizon (default tank, reach 5, mean over layouts); and the best reach grows with the horizon, reaching at least 3 hops at 64 steps ahead.""", slide=True),
        code('runs = F.ensure_results("r2")'),
        md("## How predictable the world is, and how close the tanks get", slide=True),
        code("F.r2_horizon(runs);"),
        code("""import numpy as np
m0 = runs[0]["metrics"]
rows = F.r2_rows(runs)
H, reaches, levels = m0["horizons"], m0["reaches"], m0["q_levels"]
quiet, main = levels[0], levels[-1]
sel = lambda q, tank: [r for r in rows if r["q"] == q and r["tank"] == tank]
orc = lambda q, h: np.mean([r["oracle"][str(h)] for r in sel(q, "octave")])
left = lambda q, h: np.mean([r["oracle"][str(h)] / r["signal"] for r in sel(q, "octave")])
best = lambda q, tank, h: np.median([F.r2_best(r, "home", h, reaches) for r in sel(q, tank)])
F.say(f"The exact Kalman filter's error variance on the clean tilts grows from {viz.fmt(orc(main, H[0]))}σ² one step "
      f"ahead to {viz.fmt(orc(main, H[-1]))}σ² {H[-1]} steps ahead at the main level, and from {viz.fmt(orc(quiet, H[0]))}"
      f" to {viz.fmt(orc(quiet, H[-1]))}σ² in the quietest world: the jolts pile up. Against the swing itself this world "
      f"stays very predictable: {H[-1]} steps ahead the oracle leaves {viz.pct(left(main, H[-1]))} of the tilts' variance "
      "unexplained at the main level.")
F.say("At its best reach the ringing tank stays close to the oracle at every horizon (" + ", ".join(map(str, H)) +
      " steps ahead, medians over layouts): " + ", ".join(viz.pct(best(main, "ringing", h)) for h in H) +
      " more error variance at the main level, " + ", ".join(viz.pct(best(quiet, "ringing", h)) for h in H) +
      " in the quietest world. R1's octave tank: " + ", ".join(viz.pct(best(main, "octave", h)) for h in H) + " and " +
      ", ".join(viz.pct(best(quiet, "octave", h)) for h in H) + ". The gap does not grow with the horizon; the octave "
      "tank's even shrinks, as the jolts that nothing can predict take a larger share of every predictor's error.")"""),
        md("## The light cone", slide=True),
        code("F.r2_reach(runs);"),
        code("""counts = lambda q, tank, h: np.bincount([int(np.argmin([r["home"][f"{h}/{rr}"] for rr in reaches]))
                                         for r in sel(q, tank)], minlength=len(reaches))
mode_reach = lambda q, tank, h: reaches[int(np.argmax(counts(q, tank, h)))]
F.say("The best reach grows with the horizon. Over the 12 layouts at the main level, the reach that predicts best is "
      "most often " + ", ".join(f"{mode_reach(main, 'ringing', h)} at {h} step{'s' if h > 1 else ''}" for h in H) + " for the ringing tank, and "
      + ", ".join(f"{mode_reach(main, 'octave', h)}" for h in H) + " for the octave tank. At "
      f"{H[-1]} steps the whole graph (5 hops) is best in {int(counts(main, 'ringing', H[-1])[-1])} of 12 layouts at the "
      f"main level and {int(counts(quiet, 'ringing', H[-1])[-1])} of 12 in the quietest world.")
g = lambda q, tank, h, r: np.median([F.r2_gap(x, "home", h, r) for x in sel(q, tank)])
F.say(f"How much the reach matters, ringing tank, quietest world: {H[-1]} steps ahead, " + ", ".join(
      f"{viz.pct(g(quiet, 'ringing', H[-1], r))} with {r} hop{'s' if r > 1 else ''}" for r in reaches) + "; one step "
      "ahead, " + ", ".join(viz.pct(g(quiet, "ringing", H[0], r)) for r in reaches) + ".")"""),
        md("## Layouts never seen", slide=True),
        code("F.r2_transfer(runs);"),
        code("""rmax = max(reaches)
ratio = lambda q, tank, h, mode="transfer_equal": np.array([x[mode][f"{h}/{rmax}"] / x["home"][f"{h}/{rmax}"]
                                                          for x in sel(q, tank)])
worst = max(ratio(q, "ringing", h).max() for q in levels for h in H)
F.say(f"Fitted on the seed's other layouts with as many training runs as the home fit, then applied unchanged, the "
      f"ringing tank's readout (reach {rmax}) has " + ", ".join(f"{viz.fmt(ratio(main, 'ringing', h).mean())}×" for h in H)
      + " the home fit's error variance at the main level and " + ", ".join(f"{viz.fmt(ratio(quiet, 'ringing', h).mean())}×"
      for h in H) + f" in the quietest world (means over 12 layouts; worst layout {viz.fmt(worst)}×). R1's octave tank: at "
      f"most {viz.fmt(max(ratio(q, 'octave', h).mean() for q in levels for h in H))}× on average.")
more = [ratio(q, t, h, "transfer").mean() for q in levels for t in m0["tanks"] for h in H]
band = np.array([np.abs(np.array(x["band_transfer"]) - np.array(x["band_home"])).max()
                 for x in rows if x["tank"] == "ringing"])
F.say(f"Given all three other layouts' runs (three times the data), the transfer fit does as well as or better than the "
      f"home fit: {viz.fmt(min(more))}× to {viz.fmt(max(more))}× its error variance. The band read off other layouts "
      f"lands within {viz.fmt(band.mean())} ticks of the layout's own on average (at most {viz.fmt(band.max())}).")"""),
        md("## Inspection report", slide=True),
        code("""rep = []
for q in levels:
    for h in H:
        v = ratio(q, "ringing", h).mean()
        rep.append({"characteristic": f"Unseen layout ÷ home fit, same data, {h} step{'s' if h > 1 else ''} ahead, q = {float(q):.0e}",
                    "nominal": 1.0, "actual": float(v), "deviation": float(v - 1), "tolerance": 0.2})
rep.append({"characteristic": "The same, worst single layout (reported)", "nominal": 1.0, "actual": float(worst),
            "deviation": float(worst - 1), "tolerance": "none registered", "status": "reported"})
grows = all(mode_reach(q, "ringing", a) <= mode_reach(q, "ringing", b) for q in levels for a, b in zip(H, H[1:]))
far = min(min(reaches[int(np.argmin([x["home"][f"{H[-1]}/{rr}"] for rr in reaches]))] for x in sel(q, "ringing"))
          for q in levels)
rep.append({"characteristic": "Best reach grows with the horizon (most common, both levels)", "nominal": "grows",
            "actual": "grows" if grows else "does not", "tolerance": "—", "status": "in" if grows else "out"})
rep.append({"characteristic": f"Best reach at {H[-1]} steps, smallest over all layouts (hops)", "nominal": "≥ 3",
            "actual": float(far), "tolerance": "≥ 3", "status": "in" if far >= 3 else "out"})
viz.inspection_report(rep, title="Horizons, reach and transfer: ringing tank, 3 seeds × 4 layouts")"""),
        md(r"""## What this says

One readout per horizon, with numbers attached to lens powers and tank features rather than to any body, predicts up to 64 steps (3.2 s) ahead within a few percent of the best possible filter, and carries to layouts it never saw at almost no cost. The light cone is real: one step ahead, two hops of the graph are enough; 64 steps ahead the readout needs the whole graph.

**Limits of this test.** Six bodies, so five hops is already the whole graph: how the needed reach scales with graph size is still open. Each horizon has its own readout, fitted directly; rolling the one-step readout forward is a different test. The world is linear and the swings small.

## Next

- **N1**: ReLU readouts in a world of large swings.
- **R2b**: gaps in the readings.
- **Bigger graphs** (12 to 20 bodies), to measure the light cone's slope.
- **R3**: rewiring, with transfer entropy choosing the graph."""),
        md("## Log\n\n- **4 Dec, first run.** As registered."),
        code("F.log(runs)"),
    ]


def n1():
    return [
        md(f"""# N1 · Hinges: ReLU readouts in a world that bends
{TAG}

Everything so far has been linear: linear tanks, linear readouts, and a world of small swings. N1 adds the standard nonlinearity of neural networks, the rectified linear unit, to the readout, and asks where it helps: in a linear world it cannot, and in a world of large swings, by how much?"""),
        headers("The R series, first nonlinear rung: ReLU and leaky ReLU readouts on the same identical tanks, in a "
                "linear world and in worlds of growing swings.",
                "R2: the tanks' shared linear readout predicts up to 64 steps ahead within a few percent of the exact "
                "Kalman filter and carries to unseen layouts almost free, reaching further through the graph the "
                "further ahead it predicts. All of it in a linear world of small swings.",
                "A memory that needs no model of its own: one tank design for every body and every task, all learning "
                "linear and local in the readout, predicting as well as the best filter that knows the true model.",
                "The same tanks and lens feed six readouts: two linear, two with fixed random hinges fitted by least "
                "squares, two with trained hinges. They are scored in R1's linear world, where nothing nonlinear can "
                "help, and in three worlds of large swings simulated exactly, one and sixteen steps ahead."),
        setup_cell("n1", IMPORTS),
        code('F.ledger("n1")'),
        md(r"""## The question

**Where the nonlinearity is.** For small swings every smooth coordinate is linear to first order ($\sin\theta\approx\theta$), so measuring the bobs' positions instead of their angles changes nothing; the tilts we measure already are positions. The nonlinearity that matters is in the dynamics at large swings: a pendulum's period lengthens with its amplitude, a spherical pendulum's swing plane precesses, and each spring's axis turns with its bobs. The swing's scale $A$ is the dial: tilts drawn at $A = 0.1$, $0.3$ and $0.5$ rod lengths (about 6°, 17° and 30°), simulated exactly (RATTLE, as in A4), with sense noise at 1% of the swing and no jolts.

**A bound from first principles.** In a linear world with Gaussian noise the best predictor of any kind is the conditional mean, and that is linear in the readings:

$$\underbrace{\mathbb E\big[q(t+h)\,\big|\,y(0),\dots,y(t)\big]}_{\text{the best predictor of any kind}}=\underbrace{C\,\Phi^h\,\hat x(t\,|\,t)}_{\text{the Kalman filter: linear in the readings}}$$

with $\Phi$ the one-step map, $C$ picking the tilts out of the state and $\hat x(t\,|\,t)$ the filter's estimate. So in R1's world a nonlinear readout can at best tie a linear one; whatever it adds is estimation noise. That world is the control.

**The readouts.** Body $v$'s input is its tank and its neighbours' through the lens at two hops, both directions together: $z_v=\big[f_v,\;(\hat Lf)_v,\;(\hat L^2f)_v\big]$, 84 numbers. Every readout is shared by every body and predicts the body's two tilts $h$ steps ahead in its spring frame:

$$\underbrace{\hat y_v=Wz_v+c}_{\text{linear}},\qquad\underbrace{\hat y_v=Wz_v+\sum_{j=1}^{1024}a_j\,\phi\big(u_j\!\cdot\tilde z_v+b_j\big)+c}_{\substack{\text{fixed hinges: }u_j,\,b_j\text{ random,}\\ W,\,a,\,c\text{ by least squares}}},\qquad\underbrace{\hat y_v=Wz_v+c+V\phi\big(U\tilde z_v+\beta\big)+\gamma}_{\substack{\text{trained hinges: }U,\,\beta,\,V,\,\gamma\text{ by Adam}\\ \text{on what the linear map misses}}}$$

with $\tilde z_v$ the input standardized on the training rows and $\phi$ the hinge: ReLU, $\phi(x)=\max(0,x)$, or leaky ReLU, $\phi(x)=\max(0.01x,\,x)$. A hinge whose input is negative on every row is dead: ReLU gives it no gradient, so it never learns again, while leaky ReLU keeps a trickle. The trained network has 128 hinges and stops when 15 passes in a row bring no improvement on four held-out training runs. Now the frames do real work: a hinge acts on each component separately, and in a body's spring frame the components mean the same thing in every body.

| Readout | Numbers learned | Nonlinearity | How it is fitted |
| --- | --- | --- | --- |
| linear, shared scalars (R1w's) | 42 | none | least squares |
| linear, full | 170 | none | least squares |
| fixed ReLU or leaky hinges | 2,218 | 1,024 random hinges, fixed | least squares |
| trained ReLU or leaky network | about 11,000 | 128 hinges, learned | Adam, on the linear map's residual |

**Prediction** (sent before the run). No gain in the linear world. A gain that grows with the swing, more sixteen steps ahead than one. The fixed hinges capture most of what the trained network gains. Exploratory: no pass mark.""", slide=True),
        code('runs = F.ensure_results("n1")'),
        md("## Where the hinges help", slide=True),
        code("F.n1_gain(runs);"),
        code("""import numpy as np
m0 = runs[0]["metrics"]
rows = F.n1_rows(runs)
worlds, H = m0["worlds"], m0["horizons"]
swings, big = worlds[1:], worlds[-1]
r = lambda wd, h, m: np.median(F.n1_ratio(rows, wd, h, m))
NL = ("relu_fixed", "leaky_fixed", "relu_trained", "leaky_trained")
orc = {h: np.median([x["oracle"] / x["clean"]["lin_full"] for x in rows if x["world"] == "linear" and x["h"] == h])
       for h in H}
F.say("In R1's linear world nothing beats the linear readout. Over the full linear readout's error variance (medians "
      "over layouts), fixed ReLU, fixed leaky, trained ReLU and trained leaky reach " + "; ".join(
      f"{', '.join(viz.fmt(r('linear', h, m), 3) + '×' for m in NL)} {h} step{'s' if h > 1 else ''} ahead" for h in H)
      + ". The exact Kalman filter, the best possible, sits at " + " and ".join(f"{viz.fmt(orc[h], 3)}×" for h in H)
      + ", so the linear readout was already close and there was nothing for the hinges to find.")
F.say("With large swings the hinges help. Sixteen steps ahead the trained ReLU network leaves " + ", ".join(
      f"{viz.fmt(r(wd, H[-1], 'relu_trained'), 2)}×" for wd in swings) + " the linear readout's error variance at swings "
      "of " + ", ".join(wd.split("_")[1] for wd in swings) + ", and the fixed ReLU hinges " + ", ".join(
      f"{viz.fmt(r(wd, H[-1], 'relu_fixed'), 2)}×" for wd in swings) + ". One step ahead: " + ", ".join(
      f"{viz.fmt(r(wd, H[0], 'relu_trained'), 2)}×" for wd in swings) + " (trained) and " + ", ".join(
      f"{viz.fmt(r(wd, H[0], 'relu_fixed'), 2)}×" for wd in swings) + " (fixed).")
share = (1 - r(big, H[-1], "relu_fixed")) / (1 - r(big, H[-1], "relu_trained"))
shares = {wd: (1 - r(wd, H[-1], "relu_fixed")) / (1 - r(wd, H[-1], "relu_trained")) for wd in swings}
F.say("Sixteen steps ahead the fixed hinges capture " + ", ".join(f"{viz.pct(shares[wd])}" for wd in swings) +
      " of the trained network's gain at the three swings (predicted: most of it). The harder the world bends, the more "
      "it matters to learn where the hinges go, not only to have them.")
worst = {m: max(F.n1_ratio(rows, wd, h, m).max() for wd in worlds for h in H) for m in NL}
F.say(f"Medians hide how fragile the fixed hinges are. In their worst layout they reach {viz.fmt(worst['relu_fixed'], 3)}× "
      f"(ReLU) and {viz.fmt(worst['leaky_fixed'], 3)}× (leaky) the linear readout's error variance, while the trained "
      f"networks never pass {viz.fmt(max(worst['relu_trained'], worst['leaky_trained']), 3)}×. Least squares on a thousand "
      "hinges that nearly repeat one another builds large weights that cancel on the training rows and not off them; "
      "leaky hinges suffer most, since below the kink each still passes a hundredth of its input and so nearly repeats "
      "the linear inputs. The trained network, stopped early on held-out runs, never does this.")
lsh = {wd: r(wd, H[-1], "lin_shared") for wd in worlds}
F.say("The two linear readouts: R1w's shared scalars (42 numbers) against the full linear map (170), sixteen steps "
      "ahead: " + ", ".join(f"{viz.fmt(lsh[wd], 3)}× ({wd.replace('_', ' ')})" for wd in worlds) + ". Tying both "
      "directions to the same weights costs little or nothing even when the world bends.")"""),
        md("## Dead hinges", slide=True),
        code("F.n1_dead(runs);"),
        code("""dead = lambda m, wds=worlds: 100 * np.array([x["never_active"][m] for x in rows if x["world"] in wds])
gap = max(abs(r(wd, h, "relu_trained") / r(wd, h, "leaky_trained") - 1) for wd in worlds for h in H)
F.say(f"Trained ReLU networks end with {viz.fmt(dead('relu_trained').mean(), 2)}% of their hinges dead on average "
      f"(at most {viz.fmt(dead('relu_trained').max(), 2)}% in one fit); trained leaky networks have "
      f"{viz.fmt(dead('leaky_trained').mean(), 2)}% never switched on, but those still learn. Fixed hinges: "
      f"{viz.fmt(dead('relu_fixed').mean(), 2)}% never switch on, by the luck of the draw. Plain and leaky trained "
      f"networks end within {viz.pct(gap)} of each other's error variance everywhere: here the dead hinges cost little.")"""),
        md("## One run, sixteen steps ahead", slide=True),
        code("F.n1_example(runs[0], world.dt);"),
        md("## Every number"),
        code("""from IPython.display import Markdown
lines = ["| World | Steps ahead | " + " | ".join(F.NMOD[m] for m in m0["models"]) + " | exact Kalman |",
         "| --- | --- | " + " | ".join("---" for _ in m0["models"]) + " | --- |"]
for wd in worlds:
    for h in H:
        sel = [x for x in rows if x["world"] == wd and x["h"] == h]
        cells = [viz.fmt(np.median([x["clean"][m] for x in sel]), 3) for m in m0["models"]]
        o = viz.fmt(np.median([x["oracle"] for x in sel]), 3) if "oracle" in sel[0] else "—"
        lines.append(f"| {wd.replace('_', ' ')} | {h} | " + " | ".join(cells) + f" | {o} |")
Markdown("Error variance on the clean tilts h steps ahead, over sense noise squared (median over "
         f"{len([x for x in rows if x['world'] == worlds[0] and x['h'] == H[0]])} layouts):\\n\\n" + "\\n".join(lines))"""),
        md("## Inspection report", slide=True),
        code("""best_lin = {h: min(r("linear", h, m) for m in NL) for h in H}
grows = all(r(a, H[-1], "relu_trained") > r(b, H[-1], "relu_trained") for a, b in zip(swings, swings[1:]))
rep = [{"characteristic": f"Linear world: best nonlinear readout ÷ linear, {h} step{'s' if h > 1 else ''} ahead",
        "nominal": "≥ 1 (no gain)", "actual": float(best_lin[h]), "tolerance": "—",
        "status": "in" if best_lin[h] >= 0.99 else "out"} for h in H]
rep.append({"characteristic": "Gain grows with the swing (trained ReLU, 16 steps ahead)", "nominal": "grows",
            "actual": "grows" if grows else "does not", "tolerance": "—", "status": "in" if grows else "out"})
rep.append({"characteristic": "Largest swing, trained ReLU ÷ linear, 16 steps ahead", "nominal": "< 1",
            "actual": float(r(big, H[-1], "relu_trained")), "tolerance": "—",
            "status": "in" if r(big, H[-1], "relu_trained") < 1 else "out"})
share = shares[big]
rep.append({"characteristic": "Share of the trained gain the fixed hinges capture (largest swing, 16 ahead)",
            "nominal": "most (> 50%)", "actual": float(share), "tolerance": "—", "status": "in" if share > 0.5 else "out"})
rep.append({"characteristic": "Dead hinges, trained ReLU (mean %)", "nominal": "some", "actual": float(dead("relu_trained").mean()),
            "tolerance": "—", "status": "reported"})
viz.inspection_report(rep, title="Hinges in a linear and a bending world, 3 seeds × 2 layouts per world (exploratory)")"""),
        md(r"""## What this says

**Hinges help only where the world bends.** In R1's linear world they find nothing to learn: the trained networks tie the linear readout and the fixed hinges lose to estimation noise, as the bound above says they must. With large swings the trained networks cut the error, most sixteen steps ahead, where the bending has time to add up. The gain is already there at the smallest swing, because springs at their natural length bend the world at first order in swing over spacing (A4), and it levels off above it.

**Learning where the hinges go matters.** At the largest swing the fixed hinges, with the learning kept linear, catch under half of what the trained network gains, and in a few layouts they fail badly. Keeping the learning linear has a price once the world bends hard, unless the fixed nonlinearity is better chosen or held in check (a ridge).

**Dead hinges are real here, but cheap.** They appear where little is left to learn: one step ahead, and most of all in the linear world. Leaky ReLU keeps them alive without changing the error.

**On coordinates.** The tilts we measure are already Euclidean positions, and at small swings positions and angles agree to first order, so switching coordinates changes nothing. The nonlinearity comes from the size of the swing.

**In network terms.** With trained hinges this is a small graph neural network: the lens passes messages between neighbours, the tanks are a fixed recurrent memory, and one network shared by every body reads them.

## Next

- **A nonlinear yardstick**: an unscented Kalman filter on the true model, to see how much of the gap the hinges close.
- **Hinges where the physics bends**: inside the tanks (rectified readings), or across each spring, fed by the difference between its two bobs (edge tanks).
- **At equal size**: trained hinges against A4's rotation invariants, and fixed hinges with a ridge.
- **Deeper**: PyTorch, to train back through the tanks themselves.

## Log

- **4 Dec, first run.** Before it, a trial at the largest swing showed the first training budget (batches of 1,024, at most 40 passes, stopping after 5 without improvement) stopped after about 100 Adam steps having learned nothing; it was raised to batches of 256, up to 150 passes and 15 without improvement, with a step size of 3e-3 (1e-3 did slightly worse). 256 fixed hinges barely helped in the same trial, so the fixed layer has 1,024."""),
        code("F.log(runs)"),
    ]


NOTEBOOKS = {"r1_tanks": r1, "r1w_waves": r1w, "r2_horizons": r2, "n1_relu": n1}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--html", action="store_true")
    args = ap.parse_args()
    build(STUDY, NOTEBOOKS, args.names, args.execute, args.html)
