# Part 3: the road to the sentinel

*Agreed 5 December 2026. Registered before any of its experiments ran; changes are added below with their date, never
written over.*

## The sentinel

An active predictive coding model built from this architecture: a narrow sensory band and a narrow actuator band, one
cost and one predictive function across the whole graph, able to learn new environments and action policies at a flat
level. The hierarchy and the rest come after it.

One energy, one predictor; vertices differ only in what sets their state:

$$
E \;=\; \underbrace{\sum_{t}\sum_{v\in V}\big\lVert x_v(t{+}1)-\hat x_v(t{+}1)\big\rVert^{2}_{\Pi_v}}_{\text{every vertex's one-step error}}
\;+\;
\underbrace{\sum_{t>\text{now}}\;\sum_{g\in\mathcal G}\big\lVert x_g(t)-x_g^{\star}\big\rVert^{2}_{\Pi^{\star}}}_{\text{goals: priors on future senses (S7 on)}}
$$

$$
\hat x_v(t{+}1) = R_{c(v)}^{\top}\,\phi\big(h_v(t)\big),\qquad
h_v(t) = \operatorname{tank}\Big(\underbrace{x_v(\le t)}_{\text{own history}},\;\underbrace{\textstyle\sum_{e\ni v} E_e\,s_e(\le t)}_{\text{edges' messages}}\Big)
$$

$x_v(t)$ is vertex $v$'s state (a body's two tilts, or an actuator's command) and $\hat x_v$ the graph's prediction of it;
$\Pi_v$ its precision; $h_v$ its tank's state and $\phi$ the features (linear by default); $R_{c(v)}$ the readout shared
by its family $c(v)$; $s_e$ and $E_e$ an edge's state and embedding; $\mathcal G$, $x^\star_g$ and $\Pi^\star$ the goal
vertices, their preferred values and how much goals weigh.

| Vertex | Its state $x_v$ | Set by |
|---|---|---|
| sensed | a reading | the world (clamped) |
| hidden | an estimate | inference: whatever makes $E$ smallest |
| motor | a command | inference under the goal term; the world then carries it out |

Learning stays as it is: after inference settles, readouts, projections and embeddings move to lower $E$. An action is
a predicted command that the body makes true (Adams, Shipp and Friston 2013); the "action network" of active predictive
coding (Rao 2024) is the motor vertices' ordinary predictor, trained on commands that inference found.

## The stages

| Stage | Question | New piece | Measured against |
|---|---|---|---|
| S0 · close the gap | Can learned axes match the true ones at the main level? | cross-fitted energy (all 20 training runs); L-BFGS over the angles; what each spring's error costs | the true axes |
| S1 · find the springs | Which pairs are springs? | edges on all pairs; a penalty that zeroes whole edges; axes from learned positions | AUROC; prediction against the known-spring learner |
| S2 · hidden bodies | Can the graph track bodies it doesn't sense? | latent vertices, inferred tick by tick | the Kalman filter given the same partial readings |
| S3 · actuators | Can it learn what its pushes do, and do pushes help it learn? | torques in the world; commands as clamped senses | the Kalman filter with known inputs; spring finding with and without random pushes |
| S4 · transfer, gating | Does it reuse what it knows, and choose among stored kinds? | new layouts first; then mixed bodies and springs, a gate among stored readouts | data to reach the target, against learning from scratch |
| S5 · from scratch | How many bodies, and which channels belong to which? | a fixed pool of vertex slots | slots used against bodies; grouping; prediction |
| S6 · scratch, narrow band | How many hidden bodies? | idle slots recruited as hidden vertices | the Kalman filter (true model); subspace identification |
| S7 · action selection | Can it reach goals with its own model? | goals as priors; planning by minimizing $E$ over future commands; habits; pushes chosen for information | LQG; information-seeking against random pushes |
| S8 · the sentinel | All of it, in a new world | | the test below |
| S9 · the damped world | Does it hold when the world loses energy? | friction in every pendulum; a fit that allows for it | the undamped world as baseline; the exact filter and LQG of the damped world |

The stages run in order. Sampling with the new graph and predicting many steps ahead at large swings (queued at the end
of Part 2) move to just before S7, which needs the model rolled forward.

## Defaults for the open choices

- A narrow sensory band is a subset of the bodies, sensed; a sensor that mixes several bodies belongs with S5-S6.
- Actuators push bodies; a band that moves comes in S7.
- Goals are priors on the senses; information-seeking comes in S7.

## The sentinel's test (registered; the numbers are placeholders for Noah to set)

On a new world with unknown bodies and springs, k of n bodies sensed and m pushed:

1. the sensed channels' one-step prediction is within 1.25 times the excess (over the exact filter given the same band)
   of the same graph told the structure;
2. its goals keep at least 90% of LQG's gain over doing nothing (median over layouts; LQG is the Kalman filter plus
   the linear-quadratic regulator, with the true model: optimal for quadratic goals in a linear world, by the
   separation principle). First registered as goal costs within 1.25 times LQG's; switched by Noah on 6 Dec, before
   S8 ran (see Changes);
3. a new layout takes at most a third of the data that learning from scratch takes. Registered as the runs each
   learner needs to come within 1.25 times the scratch graph's excess on all twenty runs; adjusted by Noah on 6 Dec,
   before S8 ran, to match S4a's data: graded as the runs scratch needs to match what the carried readout reaches
   with its first two, at least six, the registered form reported beside it. This adjusts the test to the data; it
   is not the test as first described, passed (see Changes, 6 Dec, for the trace).

## Registered expectations

**S0** (5 Dec, before the run). Arms: G4's learning reproduced (`adam`), then refined by L-BFGS over the angles
(`adam_refine`); the same 60 Adam steps on the energy cross-fitted over all 20 training runs (`crossfit`), then refined
(`crossfit_refine`); the true axes. Over G4's nine layouts (three seeds):

1. `adam` reproduces G4's learned graph (the same excess, to 10⁻⁹ relative).
2. At the main level the learned edges fit their own held-out runs better than the true axes do, in at least 6 of the 9
   settings: the gap is sampling error, not the optimizer stopping short.
3. Refining on the same 4 runs changes the main level's learned/true ratio by less than 10% (median over layouts).
4. Cross-fitting brings that ratio from about 1.5 to 1.2 or less, and refining it adds little.
5. The cost of `adam`'s errors predicted spring by spring (each spring's slope and curvature at the true axes) tracks
   its actual cost across the 18 settings: correlation 0.8 or more.

**S1** (5 Dec, before the run). Rankings of all 15 pairs: the closed-form joint fit's block strengths (`closed`) and
gated learning (`gated`); each keeps its best top k by the learner's own energy. Over the nine layouts:

1. The closed-form ranking separates springs from the rest: median AUROC 0.99 or more at both levels.
2. Choosing k by the learner's energy keeps exactly the springs in at least 8 of 9 layouts at the main level.
3. Gated learning ranks at least as well as the closed-form fit (AUROC at least as high) in at least 7 of 9 layouts at
   each level.
4. At the main level the kept graph's excess is within 1.1 times the known springs' graph's (median).

**S2a** (5 Dec, before the run). One or two bodies hidden; the graph learned with every body sensed, then run through
its own Kalman filter. Over the nine layouts, at the main level:

1. With one body hidden, the graph's own filter predicts the sensed bodies within 1.25 times the exact partial
   filter's error (median); with two hidden, within 1.5 times.
2. It beats the graph of the sensed bodies alone (the hidden bodies left to the tanks' memory) in every setting.
3. Learned and true axes give filters within 10% of each other (median): inference does not magnify the angles'
   errors.

**S3** (5 Dec, before the run). Two bodies pushed. Over the nine layouts, at the main level:

1. Not knowing the pushes costs the exact filter at least 50% more error (median).
2. The graph reading its commands predicts within 1.1 times the exact filter given them (median).
3. Reading the commands helps the graph in every setting: graph_blind's error exceeds graph_known's.
4. Pushes help the closed-form fit find the springs' axes: from 2 runs up, the pushed world's median spring-angle
   error is below the quiet world's at every run count.
5. Reading the pushes helps beyond the motion they add: the pushed fit's median spring-angle error is at most the
   jolted fit's at every run count.

**S2b** (5 Dec, before the run). One or two bodies never sensed; the graph learned through its own filter (see
Changes). Over the nine layouts, at the main level:

1. With one body never sensed, the learned graph's own filter predicts the sensed bodies within 1.5 times the exact
   partial filter's error (median); with two, within 2 times.
2. With one body never sensed, the hidden body's springs end within 2 degrees of their axes (median over layouts of
   each layout's median).
3. With one body never sensed, it costs at most 1.3 times what the graph learned with every body sensed costs
   (median ratio of their errors on the sensed bodies).

**S4a** (5 Dec, before the run). Each layout a target once, its source the seed's next layout; the target learned
from its first 1 to 16 runs, from scratch or with the source's readout carried over. Over the nine layouts, at the
main level:

1. Carried over, the readout reaches 1.25 times what learning from scratch reaches with all 20 runs with at most a
   third of the runs that learning from scratch needs to get there (median over layouts): the sentinel's test (3).
2. With 4 runs, the carried readout beats learning from scratch in at least 7 of 9 layouts.
3. With 16 runs, the carried readout is within 1.25 times what learning from scratch reaches with all 20 (median).

**S4b** (5 Dec, before the run). Two kinds of body and two stiffnesses of spring mixed in a layout; one readout per
kind learned on a home layout with the kinds known; on a new layout, gates choose among them. Over the nine
layouts, at the main level:

1. With 4 runs or more, the gates name every body's kind in at least 8 of 9 layouts.
2. With 4 runs, the gated graph is within 1.25 times the stored readouts told every kind (median).
3. With 4 runs, the gated graph beats learning from scratch (median).

**S1, addendum: the time-symmetric ranking** (5 Dec, before the run; see Changes). Over the nine layouts:

1. Median AUROC 0.99 or more at both levels.
2. The pairs kept are exactly the springs in at least 8 of 9 layouts at each level.
3. The kept graph's excess is within 1.1 times the known springs' graph's at each level (median).

**S5, from scratch** (5 Dec, before the run; see Changes). Every body sensed, the twelve channels in an order drawn
per layout, nothing else told. Over the nine layouts:

1. The two directions of the world are read right in all nine layouts at both levels.
2. The channels are paired into the bodies right in at least 8 of 9 layouts at each level.
3. The pairs kept are exactly the springs in at least 8 of 9 layouts at each level.
4. The learned graph's excess is within 1.1 times that of the graph told the bodies and springs, at each level
   (median).

**S6, from scratch through a narrow band** (6 Dec, before the run; see Changes). S2a's hidden bodies (one or two),
the sensed channels in an order drawn per layout, nothing else told. Over the nine layouts:

1. The number of hidden bodies is read right in at least 8 of 9 layouts at the main level, for one and for two.
2. With one hidden body at the main level, the directions, the sensed bodies and the springs (the hidden body's
   included) are all read exactly in at least 8 of 9 layouts.
3. With one hidden body at the main level, the graph learned from scratch predicts the sensed bodies through its own
   filter within 1.5 times the exact partial filter's error (median), and within 1.25 times what S2b's graph, told
   the structure, leaves (median of the per-layout ratios of their excesses): the sentinel test's first criterion,
   with the band one body narrower.
4. It beats the sensed bodies' own graph (no hidden vertices) in every layout at the main level.

**S7a, sampling** (5 Dec, before the run). G2's test, with the graph learned as S0 learns it. Over the nine layouts:

1. One step ahead, the graph's excess negative log-likelihood per tilt over the exact filter's is at most G2's
   (+0.005 nats at the main level, +0.009 at the quietest; median).
2. Running free with noise at the senses, its spectrum is at most 1.5 times as far from the real runs' as the true
   model's own runs are (median), at both levels.
3. With the noise in its reservoirs instead, the spectrum's distance is within 1.2 times that with noise at the senses
   (median).

**S7b, horizons** (5 Dec, before the run). Over the nine layouts (a), and N1's six (b):

1. (a) At the main level, the graph rolled forward 64 ticks predicts within 1.1 times the exact filter's error
   (median), and better than its own direct readout for 64 ticks ahead in every layout.
2. (b) At the largest swing (0.5 rod lengths), the readout linear by default gains on the linear readout as the
   horizon grows: its error ratio 16 ticks ahead is below its ratio 1 tick ahead, and at most 0.9 (median).

**S7, goals** (5 Dec, before the run). On S3's pushed world, the graph learned as S3 learns it with a linear readout;
two goals (`still`, `hold`), two bands (every body sensed; one hidden), two push costs, episodes of the 399 ticks
after the burn (see Changes). Over the nine layouts:

1. Every body sensed: the graph's own plan to the episode's end costs within 1.01 times LQG's (median) at each level,
   goal and push cost, and keeps at least 98% of LQG's gain over doing nothing.
2. One body hidden: within 1.02 times LQG's at the main level and 1.05 times at the quietest (median).
3. Planning 64 ticks ahead keeps at least 85% of LQG's gain (median); 16 ticks keeps less than 90% at the gentle
   push cost; the graph's plans of either horizon keep within 2 points of the true model's plans of the same horizon.
4. With every body sensed the habit keeps at least 85% of LQG's gain (median), at each push cost.

**S7d, pushes chosen for what they reveal** (6 Dec, before the run; see Changes). One run at a time on S3's pushed
world, every body sensed; three runs per layout and level, each run once quiet, once with random pushes and once with
pushes chosen as it goes, all three from the same start, jolts, noise and first 128 ticks. Over the nine layouts
(27 runs per level):

1. One quiet run leaves a direction seen only through the noise (the least-seen direction's variance under 2
   sense-noise variances, median) and reads the springs exactly in at most 4 of 27 runs at each level.
2. At the same push power (within 10%, run by run), the chosen pushes read the springs exactly in more runs than random
   pushes at each level, and in at least 18 of 27.
3. Run by run, the chosen pushes' median spring-angle error is below random pushes' in at least 18 of 27 runs at each
   level.
4. The chosen pushes leave the least-seen direction at least twice the variance random pushes leave (median), at each
   level: they reveal what the free swing lacks.
5. (Added 6 Dec, before the run; see Changes.) Against resonant pushes of a mode drawn at random, the chosen pushes
   gain little: they read the springs exactly in at most 3 runs more, and their angle error is below the resonant
   pushes' in fewer than 18 of 27 runs, at each level. What helps is pushing at the world's own frequencies, which
   the fit supplies; choosing among them by information adds little here.

**S9a, reading the springs in a damped world** (6 Dec, before the run; see Changes). S1's world, layouts and training
runs, every body sensed, under four frictions sharing initial states, jolts and sense noise: none, 0.1/s and 0.3/s the
same for every body, and each body its own drawn from [0, 0.2/s]. Three fits of the first 1 to 20 runs: the
time-symmetric fit (S1L's), the damped time-symmetric fit and the two-time fit. Seen before registering: a check on
seed 0's three layouts at 20 runs, both levels (the numbers in Changes), with draws in another order. Over the nine
layouts, at 20 runs, at each level:

1. Without friction every fit finds the springs as S1L's did: median AUROC 1.000 and exactly the springs in at least
   8 of 9 layouts.
2. Friction bends the time-symmetric fit: its median spring-angle error is at least 3 times its error without
   friction at 0.1/s and at least 10 times at 0.3/s.
3. Allowing for friction removes most of that: with friction the same for every body, the damped fit's median angle
   error is at most half the time-symmetric fit's at 0.1/s and at most a third at 0.3/s, and it reads the friction
   within 10% in at least 8 of 9 layouts.
4. With each body its own friction only the two-time fit's form is right: its median angle error is below both other
   fits'.
5. Friction does not hide the springs: under every friction, every fit keeps median AUROC 1.000 and exactly the
   springs in at least 8 of 9 layouts.

**S9b, the graph's own prediction in a damped world** (6 Dec, before the run; see Changes). S0's world, layouts,
runs, graph and learner, every body sensed and the springs known, with friction the same for every body at 0.1/s
and 0.3/s; S0's chosen learner (`crossfit`) and the true axes, scored against the exact Kalman filter of the damped
world; S0's results are the undamped baseline (the same draws without friction). Registered before any of its
results, its smoke test included. Over the nine layouts, at each level:

1. The learned graph's excess over the exact filter is at most twice S0's at 0.1/s and at most three times at 0.3/s
   (medians).
2. Learning still costs little: the learned edges' excess is at most 1.25 times the true axes' (median ratio), at
   each friction.
3. The learned edges' angle error grows as the closed-form fits that allow for friction did in S9a: at most 4 times
   S0's at 0.1/s and 12 times at 0.3/s (medians).

**S9c, the sentinel in a damped world** (6 Dec, before the run; see Changes). S8 as it stands, its time-symmetric fit
included, on S8's world, layouts (seeds 6, 7 and 8), runs and band, with friction the same for every body at 0.1/s;
S8's results are the baseline (the same draws without friction). Seen before registering: S8's structure reading on
seed 5 (no stage uses it), three layouts, the main level, at 0, 0.1 and 0.3/s (Changes). Over the nine layouts:

1. The count, the bodies, the springs and the actuators are read exactly in at least as many layouts as in S8, less
   one.
2. The hidden body's weaker residual direction stands at most half as far above the noise as in S8 (median over
   layouts, in multiples of the noise): friction takes the swing that carries its pull.
3. Each of the sentinel's three criteria that S8 passes, S9c passes too.

**S8r, the sentinel with a reading that weighs stiffness** (7 Dec, before the run; see Changes). S8 as it stands, its
world, band, learner, test and grading included (criterion 2 by the share of LQG's gain, criterion 3 as adjusted on
6 Dec), with one change: the directions are read by each balanced pattern's least stretch,
$\min_h\lVert\hat C\,[v;h]\rVert/\lVert v\rVert$ with the hidden body's channels $h$ free, instead of the pattern's
distance to the span of the four least-stiff motions. On seeds 12, 13 and 14, which no stage has used (seeds 9 to 11
checked the reading after S8's first misread). Seen before registering: S8's nine layouts and seeds 9 to 11, replayed
up to the directions (`experiments/s8_directions_check.py`), all eighteen read right, the best pattern at least twice
as good as the runner-up in each. Graded as counts, as the audit of 7 Dec recommends, with S8's medians beside them.
Over the nine layouts, at the main level:

1. The directions read right in at least 8 of 9 layouts, and the count, the bodies, the springs and the actuators all
   exactly in at least 7 of 9.
2. Prediction: scratch's excess within 1.25 times the told graph's in at least 7 of 9 layouts. Beside it: the median as
   S8 grades it, each layout's error over the exact partial filter, and the worst layout.
3. Goals: at least 90% of LQG's gain over doing nothing, for both goals, in at least 7 of 9 layouts. Beside it: the
   median as S8 grades it, and the worst layout.
4. Transfer is graded as in S8 and is expected to fail as S8's did: on two runs (one fitted) the reading keeps no
   spring or counts no hidden body, whichever way the directions are read. Beside it, reported only: the runs scratch
   needs to match what the carried readout reaches with its first four.

## Changes

- **5 Dec, S1, before it runs.** Axes from learned positions are left out of S1's main runs. The counting argument
  says why: 6 bodies' positions are 9 numbers (2n - 3) and fix every pair's axis, but 8 springs are fewer than the
  2n - 2 = 10 directions it takes for the positions to constrain the springs' own axes; they would constrain only
  pairs that are not springs, which the gates shut anyway. A smoke test (seed 5, which no stage uses) showed the
  closed-form and gated rankings both separating the springs perfectly at the main level, and the positional arm
  dropping three springs at selection when its positions were fitted briefly. The arm stays in the code
  (`rankings`), for a world dense enough for positions to bind.
- **5 Dec, S2, before it runs.** S2 is split in two. S2a asks only about inference: the graph is learned with every
  body sensed, then run through its own Kalman filter with one or two bodies hidden. S2b asks about learning with
  bodies never sensed. A smoke test of S2a (seed 5, tiny runs) found the graph's own filter 27 times the exact
  filter's error, the true axes as badly as the learned ones: while the tanks fill, the graph's predictions are
  thousands of times worse than once they are full, and a filter that takes those errors at the later precision
  credits them to the hidden body, then trusts what it concluded. The filter now takes the innovations' variance
  tick by tick, measured on the training runs (`nsp.pgraph_ss.innovations`); on the smoke test it then sits at 1.4
  times the exact filter's error with one body hidden.
- **5 Dec, S2b, before it runs.** The first design, imputation EM (the graph's own smoother fills in the hidden
  bodies, a closed-form refit on the completed runs, in turn), failed a test on seed 5 (one layout, main level, one
  hidden body). It started from the sensed bodies' own graph and their unexplained motion, 80 and 20 degrees off on
  the hidden springs and up to 34 on the others (the sensed graph's fit is biased by what it cannot see), and four
  rounds drifted further off; the learned graph's filter ended 2.9 times the exact partial filter's error. Two
  findings shaped the second design. The sensed bodies' own readout cannot be lent to the whole graph (missing the
  hidden pull, it inflates its message weights eightfold), so the readout is solved where the data are complete,
  on the bodies whose every spring leads to a sensed body. And the smoother, given the graph learned with every
  body sensed, estimates the hidden body to 2.6 sense-noise variances but degrades fast with the hidden springs'
  errors (79 at 2 degrees, 479 at 5), so the angles are learned where they are judged: through the filter, by
  L-BFGS on the sensed copies' one-step prediction error, the readout and the filter's gains recomputed between
  rounds. From the same start that took the hidden springs to 1.9 and 1.1 degrees in six rounds (the others to 0.55
  or less), and after completing the runs with the smoother and S0's learner, to 1.2 and 0.7; the learned graph's
  filter then sat at 1.22 times the exact partial filter's error (the graph learned with every body sensed, trained
  for only 2 steps in that test: 1.08). A coarse sweep over each angle first did not help (it judged directions
  with the start's gains and readout, and made the sensed springs worse) and is off; so is the EM arm. Up to twelve
  rounds, stopping once no angle moves 0.005 degrees in a round.
- **5 Dec, the learner, from S0's verdict (all three seeds).** The edges learn from the energy cross-fitted over all
  20 training runs, without L-BFGS refinement: refinement moved the median learned/true ratio by 3% (1.09 to 1.06 at
  the main level) for a quarter more time per learning, which registered expectation 4 anticipated ("refining it
  adds little").
- **5 Dec, S4, before it runs.** S4 is split in two. S4a carries a readout to a new layout of the same kinds. S4b
  mixes kinds and gates among stored readouts. Smoke tests (seed 5, tiny runs) shaped both. Carried with its
  angles poorly learned (one 140-tick run leaves them 10 to 36 degrees off), a fixed readout does far worse than
  one re-solved on the run, so the carried graph's angles are learned by L-BFGS with the readout fixed. Readouts
  stored from worlds of one kind alone did not carry to a mixed world even told every kind (thousands of percent):
  a readout is tuned to its whole world's modes, so S4b learns one readout per kind (a family, in the energy above)
  on a home layout where the kinds already mix and are known. Blended gates fit the training runs but not the test,
  so each vertex then holds to its gate's choice; unbounded edge scales could shut an edge, so they stay between a
  quarter and four times the stored springs', and the selection fit starts twice. S4b runs at the main level only.
- **5 Dec, S7, before it runs.** Goals are scored over an episode (the ticks after the burn) against LQG over that
  episode, not against the regulator of an unbounded horizon. Two pushed bodies cannot always reach every mode of the
  world: the springs' axes leave four motions that stretch no spring (they swing at the lone pendulum's frequency),
  and in four of six layouts checked one of them leaves both pushed bodies still, so it swings at whatever amplitude it
  starts with, whatever the controller does; reachable modes decay over hundreds of ticks, some over a thousand. A
  regulator built for an unbounded horizon spends on decays an episode never sees, and in a smoke test it cost more
  than doing nothing. Over a fixed episode the plan to its end is exactly optimal (finite-horizon LQG, by the
  separation principle), and one backward pass of the Riccati recursion gives it and every shorter horizon
  (`nsp.control`; through the tanks' structure, so the graph's own model of some 600 states plans in seconds). The
  share of LQG's gain over doing nothing is reported beside the ratio: the part of the cost no controller can change
  dilutes the ratio, not the share. Pushes cost rho per unit squared, at two costs: 1 (the optimal controller pushes
  about as hard as S3's random pushes and costs 0.55 to 0.7 of doing nothing) and 0.01 (three to four times harder,
  0.35 to 0.5 of doing nothing: high gain, where a model's errors tell more). A smoke test (seed 5, tiny runs, a
  graph learned from 8 runs) put the graph's own plan at 1.0000 to 1.0002 times LQG's cost in all eight cases, the
  habit at 88% to 94% of LQG's gain, and 16 ticks of planning at 50% (gentle) and 82% (hard). In a linear world a
  controller's cost is second order in its model's errors, so this stage should pass easily, and the sentinel test's
  1.25 times LQG's cost is loose here (doing nothing costs 1.2 to 2.7 times LQG over such episodes); the share of the
  gain is the sharper measure. The information-seeking half of S7 (pushes chosen for what they reveal, against random
  pushes) is designed once S1 and S3 report what limits learning in the quiet world.
- **5 Dec, S1, an addendum before it runs.** S1's first seed found the springs perfectly at the main level and failed
  at the quietest (closed-form AUROC 0.80, gated 0.91; the kept graphs 140 to 170 times the known springs' excess).
  The closed-form ranking asks a tick at a time how one body's next reading depends on another's, and in the quiet
  world each body's own past already predicts it (Granger's question has little to work with when almost nothing
  new arrives from tick to tick). The springs are still in the data. In a world of undamped linear oscillators,
  x(t + L) + x(t - L) = 2 cos(sqrt(K) L dt) x(t) exactly, with K the stiffnesses, and a pair's 2 x 2 block of K is
  its spring's pull, rank one along its axis, zero for a pair that is not a spring; regressing the two-sided sum on
  x(t) is far better conditioned than one tick's step (the springs move it by about (L dt)^2 times their stiffness,
  64 times one tick's at L = 8). A check on seeds 0, 1 and 5 (all twenty of S1's training runs) ranked every spring
  above every other pair in all nine layouts at both levels, the springs' axes off by a median 0.005 to 0.02
  degrees. S1's procedure with this ranking runs as an addendum (`s1l_lagged.py`, its own results), after S1. The
  same fit gives S5 its start: read over unlabelled channels, its zero-stretch modes show which channels are one
  direction of the world (eight of eight checks) and its rank-one blocks which pairs of channels are one body
  (eight of eight). It assumes a world of undamped linear oscillators, which is this one; with damping or bending
  the two-sided sum is no longer exact, and a two-time fit (x(t + L) from x(t) and x(t - L), exact for any linear
  world of second order) would replace it.
- **5 Dec, S5, before it runs.** The pool of slots is eight vertices of the usual kind. With every body sensed in
  both directions the number of bodies follows from the grouping (twelve channels, two to a slot: six used, two
  idle), so S5 asks which channels are one body and which bodies are joined; recruiting idle slots for bodies not
  sensed is S6's question. The start is S1's addendum's fit, read over channels instead of bodies: the split of the
  channels whose difference K moves least is the two directions (a shift of every body alike stretches no spring),
  the pairing of the two halves whose 2 x 2 blocks are closest to rank one is the bodies, and the blocks between
  slots rank the pairs; the learner's energy then chooses k (S1's selection) and, among pairings scored within a
  factor 10 of the best, the pairing. Checks on seeds 0 and 5 (four layouts, both levels) read the directions and
  the bodies right in all eight. With two bodies hidden the same fit, missing what the hidden bodies pull, read the
  directions right in four of six settings checked (seeds 0 and 5) and the bodies in two: S6 cannot simply reuse
  it.
- **6 Dec, S6, before it runs.** What the sensed channels' time-symmetric fit cannot explain is what the hidden bodies
  pull: M_sh (x_h(t) - B x_s(t)), with B the hidden tilts' regression on the sensed ones, a signal of rank two per
  hidden body (its two directions) above the readings' noise. In checks on seeds 0 and 5 (six layouts, both levels)
  its covariance's eigenvalues were all at the noise's level with every body sensed, two stood out (25 to 80 times
  that level) with one body hidden, and three or four with two hidden (three when the two hidden bodies'
  pulls overlap; half the directions, rounded up, still counts two). So the count is read there. Completing the
  readings with x_h = A c(t) + B x_s(t), c(t) the residual's two leading directions, the fit over the completed
  channels must give a symmetric stiffness (a spring pulls both its ends alike); choosing A and B for that (least
  squares from several starts) recovered the hidden body's two tilts to 1.4% to 2.5% in four of six layouts (up to a
  turn of its frame, which the motions that stretch no spring then fix), and to 7% to 9% in two, where one of its
  directions came out at half scale. Read on the completed stiffness, S5's procedure found the directions, the
  bodies and every spring, the hidden body's included, in 13 of 16 checks (seeds 0, 1 and 5; all eight at the main
  level). With two hidden bodies the completion leaves the two bodies' channels mixed by an unknown rotation of four
  dimensions; separating them is not written, so S6 counts two hidden bodies and compares the black box, but builds
  the graph from scratch only with one. The black box is canonical variate analysis of the sensed channels
  (`nsp.subspace`), its order the canonical correlations above 0.6 (in the checks a clear gap between about 0.9 and
  0.3); S2b's graph, learned through its filter told the structure, is the graph told everything. The
  sentinel test's narrow band (S8) is one body hidden.
- **6 Dec, S8, before it runs.** The new world is this world's physics (six pendulums on eight springs, two pushed)
  on layouts no stage has used (seeds 6, 7 and 8), at the main level. The band: one body never sensed (drawn among
  those not pushed), the others' tilts in an order drawn per layout, and the graph's own four push channels (it knows
  its commands, not which body or direction each moves). Read from scratch as S6 reads, with the window's pushes as
  regressors of the time-symmetric fit (with them the relation is exact again in a pushed world; a check on S3's runs
  found every spring and every actuator's body in six of six layouts at both levels); each actuator's body and
  direction from the completed fit's push coefficients; then learned through the graph's own filter as S2b learns,
  reading its commands (`nsp.pgraph_ss.sensed_error` now takes them). The registered test, as run: (1) the sensed
  channels' excess through the graph's own filter over the exact filter given the same band and pushes, against the
  same reading and learning told the structure (the bodies, the hidden body's place, the springs, the actuators);
  (2) S7's two goals at the gentle push cost over the episode, the graph planning with its own model and filter,
  against LQG given the same band; (3) each layout learned from its first 2, 4 and 8 runs from scratch, and with
  the seed's next layout's readout and tanks carried over (its own structure read from the same runs, its angles
  learned through the filter with the readout held), the runs each needs to come within 1.25 times the scratch
  graph's excess on all twenty. The thresholds stay Noah's placeholders (1.25, 1.25, a third); S8 reports the
  share of LQG's gain beside criterion 2, since doing nothing already costs only 1.2 to 2.7 times LQG over an
  episode (S7).
- **6 Dec, S7d, before it runs.** The information-seeking half of S7 runs as S7d (`s7d_seek.py`, its own results),
  after S7: S3's pushed world, every body sensed and the bodies each push moves known, as S3's graph knows them. S1
  raised the question. One quiet run cannot teach the springs: the four motions that stretch no spring swing at one
  frequency, one run's free swing spans two of them, and a check on seed 5 found the least-seen direction of a quiet
  run's readings at the sense noise's level (0.9 to 1.3 noise variances). Pushes add what the free swing lacks; S7d asks
  whether pushes chosen for it beat random ones of the same power. The choice is the classical one for a sequential
  design (Wynn 1970; Fedorov 1972): every 64 ticks the time-symmetric fit on the run so far (the pushes as regressors)
  gives the world's modes, and the pushes drive, at its own frequency, the mode whose push most raises the
  log-determinant of the readings' scatter, on which the fit's precision rests. That check (seed 5: three layouts, both
  levels, three runs each) compared it with a first rule, which drove the mode reaching furthest into the least-seen
  direction. Wynn's rule read the springs exactly in 16 of 18 runs (the first rule 15, random pushes 7, quiet runs 0)
  and its median spring-angle error was below random pushes' in 17 of 18 (the first rule 14); it left the least-seen
  direction 14 to 18 noise variances (median at each level), random pushes 3.7 to 4.5. S7d is modest by design: a rule written for this fit,
  not inference over the energy with an information term (the epistemic part of expected free energy; Friston et al.
  2015, "Active inference and epistemic value"), which is not written.
- **6 Dec, S7d, a fourth condition before it runs.** Random pushes are white: most of their power lands far from the
  pendulums' frequencies, while the chosen pushes drive a mode at its own frequency, where a push builds on the
  last. So the comparison above mixes two things, pushing at the world's frequencies and choosing which mode by
  information. A fourth condition separates them: `resonant`, the same machinery and power as the chosen pushes,
  but the mode drawn at random in proportion to what a push adds along it (Wynn's rule without its information
  term). On seed 5 it did as well as Wynn's rule: the springs read exactly in 17 of 18 runs (Wynn's rule 16, white
  random 7), Wynn's angle error below the resonant pushes' in 9 of 18 runs (a coin's odds), and the least-seen
  direction left at 26 to 28 noise variances (Wynn's rule 14 to 18). The gain comes from resonance, which the fit's
  frequencies make possible; choosing among the modes by information added nothing measurable (a guess at why: in a
  world of twelve modes, eight choices per run spread even random ones over most of them). Expectation 5 registers
  that.
- **6 Dec, S8, two changes before it runs.** (1) Its smoke test (seed 5, settings cut down) read the bodies and the
  springs exactly but put three of the four actuators on the hidden body, so the graph's own pushes went astray: its
  excess 230% against 6.4% told the structure, and its plans worse than doing nothing. The completed hidden channels'
  push coefficients are noise: the completion's error on those channels is 17 to 44 times the sense noise, and it
  outweighed each pushed channel's own coefficients. Each actuator's body and direction is now read on the sensed
  channels only. That assumes what this world grants (the pushed bodies are sensed; the hidden one is drawn among the
  others), and a graph whose actuators pushed a body it cannot sense would need another rule. On seeds 0, 1, 2 and 5
  (twelve layouts, none of S8's) every actuator's own tilt then came first in all twelve; in two of them the check
  still failed, on the pairing of the bodies (one) and the directions (one), S6's reading. Before the fix the actuator
  reading was also looked at on the first two layouts of seed 6, one of S8's own: the same failure, and nothing else
  was looked at or changed on S8's seeds. (2) The transfer curve gains a fourth point, 16 runs. With 2, 4 and 8 alone, a
  carried readout that reaches the mark at 4 runs, against scratch reaching it somewhere above 8, could not be judged
  against the criterion (a third of scratch's runs); with 16 it can.
- **6 Dec, Noah's decisions.** Information-seeking: S7d's modest version, as registered. The structure-reading fit:
  its assumption becomes a choice to keep for later worlds rather than a change now. The time-symmetric fit assumes a
  world that loses no energy between jolts (run backward, its motion is as lawful as forward); a world with friction
  would take the two-time fit, $x(t+L)$ from $x(t)$ and $x(t-L)$, exact for any linear world of second order. This is
  a choice about the world being modelled, separate from the reservoir's own leak, which is already one (the tanks'
  profile). Neither runs in Part 3. Compute: the queue runs in two-hour chunks for now. The goal criterion (S8's
  criterion 2) waits on a fuller breakdown of why the cost ratio to LQG is loose.
- **6 Dec, S2b, as it ran.** Seed 0's first setting stopped with an error: with two bodies hidden at layout 0, every
  sensed body has a spring to a hidden one, so the readout has no complete data and learning through the filter
  cannot start (the code raised instead of recording it). Counted from the layouts alone (no run needed), that
  happens at 2 of the 9 layouts with two hidden (seed 0's layouts 0 and 1) and at none with one. The learner is now
  not run there and the row says why, as S6's scratch arm already did. Registered before any two-hidden result:
  expectation 1's two-hidden part counts those layouts as failures (an infinite ratio in the median of nine), and the
  median over the layouts where it ran is reported beside it. Seen before this was registered: the one setting that
  finished, seed 0's layout 0 at the quietest level with one body hidden, where learning through the filter ended
  at 3.88 times the exact partial filter's error (the graph learned with every body sensed: 1.04) and the hidden
  springs 5.1° off (0.003°); the quietest level is not scored. S2b now runs after S3, from its own checkout.
- **6 Dec, Noah's decisions (afternoon).** (1) The goal criterion. The sentinel's criterion 2 becomes the share of
  LQG's gain over doing nothing, at least 90% (median over layouts), for now; the cost ratio is reported beside it.
  Why: with $s$ the share and $r = J_{\text{open}}/J_{\text{LQG}}$, $J/J_{\text{LQG}} = 1 + (1 - s)(r - 1)$, so "within 1.25
  times LQG's" asks for $s \ge 1 - 0.25/(r - 1)$: nothing at all where $r \le 1.25$, and in S7's smoke test doing
  nothing passed in 2 of 4 cases. S8 already measured the share; its report and figure now grade by it. (2) The
  damped world: test both worlds, the undamped one as the baseline. Every pendulum loses energy to friction at the
  same rate $\gamma$ (identical pendulums in the same air), $\ddot x = -\omega_0^2 x - \gamma\dot x$ + springs + jolts +
  pushes, at $\gamma$ = 0.1/s (a run of 656 ticks keeps about a fifth of its free swing) and 0.3/s (it keeps 1 to 2%:
  the motion is soon what the jolts sustain); in S9a also per-body friction, each pendulum's own $\gamma$ drawn from 0 to
  0.2/s. A check before registering anything (seed 0's three layouts, 20 runs, both levels, every body sensed) found
  the time-symmetric fit still ranks the springs first (AUROC 1 and the top eight exactly the springs in all 30
  cases) but its angles drift with friction, the same at both levels, so a bias rather than noise: 0.006-0.023°
  without friction, 0.14-0.23° at 0.1/s, 0.7-1.06° at 0.3/s, 0.10-0.26° with per-body friction. Allowing for friction
  removes it: the damped time-symmetric fit ($x(t+L) + \beta x(t-L)$ on $x(t)$, one more number, exact when friction
  is the same everywhere) stays at 0.01-0.10° with uniform friction but not per-body (0.10-0.41°); the two-time fit
  ($x(t+L)$ on $x(t)$ and $x(t-L)$, exact for any linear world of second order) stays at 0.015-0.20° in every case.
  S9's parts: S9a, the three fits over S0's nine layouts, both levels, 1 to 20 runs, at the three frictions; S9b,
  S0's learner told the springs, every body sensed, against the exact Kalman filter of the damped world, at both
  uniform frictions; S9c, the sentinel's test (S8 as it stands, its time-symmetric fit included) at 0.1/s, then at
  0.3/s if compute allows. Each part's expectations are registered before it runs; they queue after S8, the
  undamped baseline first.
- **6 Dec, S9a ran; S9c before it runs.** S9a's five expectations hold at both levels (its notebook). Two things it
  showed beyond them: the time-symmetric fit's misreading under friction shrinks as runs are added (at 0.3/s, 4° at 4
  runs, 2° at 8, 1.1° at 16, 0.57° at 20), so "a bias" in the entry above needs that qualifier; and the two-time fit
  needs twice the runs to read anything (8 against 4, without friction). Before registering S9c, S8's structure
  reading (the time-symmetric fit with the pushes as regressors, the hidden count, the completion, the bodies and the
  directions) was run on seed 5, three layouts, the main level. Without friction the hidden body's two residual
  directions stand 8.1-10.9 and 5.0-7.6 times above the noise, and the count, bodies and directions come out right in
  3 of 3. At 0.1/s they stand 3.7-4.8 and 2.2-3.3 times above it (the count's threshold is 2), still right in 3 of 3.
  At 0.3/s the second falls to 1.5-1.8 times, the count finds one direction where there are two, and the bodies come
  out wrong in 3 of 3: the hidden body's pull on the sensed ones fades with its swing, so what friction threatens
  first is not the fit's form but the signal from what the graph cannot see. S9c therefore runs at 0.1/s only; the
  sentinel at 0.3/s would need more than S8 has (more runs, or a count that can see a weaker direction), which is
  Noah's call.
- **6 Dec, S9b's smoke test, seen after its expectations were registered** (`aad88ce`). Seed 0's first layout at the
  main level, 0.3/s, with the runs halved (10 training runs, 4 test) and the machine shared with S3: Part 1's tank
  readout 0.96% over the exact filter of the damped world, the graph along the true axes 0.78%, the learned graph
  5.99%, its edges 0.64° off (S0's, without friction and from twice the runs: about 0.01°). The graph can carry the
  damped world (the true axes do); learning its angles is what friction makes hard, as S9a's fits suggested. If the
  full run agrees, expectations 1 to 3 fail at 0.3/s. The setting took 28 minutes and peaked at 1.7 GB; alone and at
  full size it should take about 5 minutes and 3.4 GB, so S9b should take about three hours.
- **6 Dec, S2b ran; S6's report gains two reported lines before S6 runs.** Learning through the filter splits. With
  one body never sensed, at the main level, 5 of 9 layouts end as good as S2a's graph (1.010 to 1.024 times the exact
  partial filter, the hidden springs within 0.02°) and 4 at 2.7 to 3.1 times (the hidden springs 42° to 69° off); with
  two, 1 of the 7 layouts where it could start succeeds, at each level. The registered medians for one body hidden
  pass at the worst success, the fifth of nine. An inspection after the run (`experiments/s2b_objective_check.py`)
  evaluated the objective at the true axes in every setting: all 11 successes stopped at that value (within 0.1%, one
  at 2.4%) and all 21 failures 17% to 52% above it. The search settles in higher valleys, and neither the start's
  angles nor its objective tell which setting will. S6 and S8 learn this way from the completed time-symmetric fit's
  angles, and S6 runs these same settings, so it shows whether a better start is enough; S8 runs after it. S6's
  expectation 3 compares it with S2b's graph, whose failures flatter S6 in their layouts. Its report therefore also
  gives, not graded, the same ratio against S2a's graph and how many settings each learner left within 10% of the
  lowest objective at its level, and both notebooks show where learning stops (`s2b_stops`). If S6's learner stops
  short as well, the cure the objective allows without the truth is several starts, keeping the lowest end. It would
  change S8's learner and multiply its compute, so it is not made now.
- **6 Dec, S4a ran; a question for Noah about S8's transfer test.** Carried over, the readout makes a new layout's
  first runs count. With one run the graph with the source's readout is at 2.3% over the exact filter where learning
  from scratch is at 122%, and with four runs 0.96% against 2.7% (main level, median). The two meet by sixteen runs
  (scratch 0.61%, carried 0.73%). Expectations 2 (8 of 9, the ninth a tie) and 3 (1.15) hold. Expectation 1 fails at
  0.50 against a third; in 4 of 9 layouts the carried readout is not within reach by 16 runs. After the run I measured
  what the carried readout is worth in the new layout's runs, as the runs scratch needs to match it (`match_runs`,
  figures.py): 4.0, 10.2, 9.6 and 13.4 runs for its first 1, 2, 4 and 8 (main; quietest 3.0, 5.5, 6.8, 8.9). That is a
  head start of 3 to 8 runs, not a share. Carrying the readout saves the runs the readout would have needed, while
  both learners learn the new layout's angles from the same runs at the same rate from about eight on. A test that
  asks for a share is decided where the curves have levelled off. The reach line (1.25 times scratch's twenty-run
  excess, 0.46% to 1.34%) sits inside the band where every learned graph ends, so whether a layout reaches it is close
  to chance. An inspection after the run (`experiments/s4_finetune_check.py`, seed 0's three main-level layouts)
  learned the readout on from the carried one, with a ridge toward it cross-fitted over the new layout's runs. It was
  better than the frozen readout at 4 of 12 points, worse at 3 and the same at 5. The carried readout's own floor is
  not what limits it. S8's criterion 3 has expectation 1's form and will meet the same problem. My proposal,
  for Noah to decide before S8 runs: grade criterion 3 by what the carried readout is worth at S8's smallest count of
  runs (two), at least three times (scratch needs six or more runs to match it). The registered form would be
  reported beside it. S4a's main level would pass (10.2 runs for two) and its quietest would not (5.5).
- **6 Dec, Noah's decision (evening): S8's criterion 3 adjusted to match the data, before S8 runs.** This is an
  adjustment of the test to fit what S4a measured, not the test as first described, passed. The trace:
  1. *Registered* (5 Dec, before Part 3 ran; "The sentinel's test", 3): a new layout takes at most a third of the data
     learning from scratch takes. S8 measures it as the runs each learner needs to come within 1.25 times the scratch
     graph's excess on all twenty runs (`reach`), the carried readout's over scratch's, at most a third (median).
  2. *Observed* (S4a, 6 Dec; every body sensed, the springs given): a readout carried to a new layout is a head start
     of a few runs, not a share. Scratch needs 4.0, 10.2, 9.6 and 13.4 runs to match the carried readout's first 1,
     2, 4 and 8 (main level, medians; quietest 3.0, 5.5, 6.8, 8.9). The readout is what carries, and it saves the
     runs that learning it would take. The angles belong to the new layout, and both learners learn them at the same
     rate from about eight runs on.
  3. *Why the registered form misreads it*: the reach line (1.25 times scratch's twenty-run excess, 0.46% to 1.34% in
     S4a's layouts) sits inside the band where every learned graph ends after eight runs, so whether a layout gets
     under it is close to chance. S4a's registered form failed at 0.50, and learning on from the carried readout did
     not change that (`experiments/s4_finetune_check.py`: better than the frozen readout at 4 of 12 points, worse
     at 3, the same at 5).
  4. *The adjustment*: measure the saving where the curves are still steep, at the first count of runs. Graded: the
     runs scratch needs to match what the carried readout reaches with its first two runs (S8's smallest count),
     interpolated along scratch's curve, its twenty-run point included (`figures.match_runs`); at least six, that is
     three times its runs (the threshold is two over `criteria.transfer`, so Noah's placeholder still sets it).
     Median over the nine layouts. A layout where scratch never matches it counts as more than twenty. A layout
     whose count failed at two runs, so that no carried readout was learned there, counts as a failure.
  5. *Decided* by Noah on 6 Dec at 21:06, in his words: "Your recommendation sounds fine. Just make a note that we
     are adjusting the test to match the data rather than passing the test as initially described. Include the
     justification as a trace." S8 has not run. Its code, config and held checkout (`2b6d8d8`) are unchanged. Only the
     report's grading moved (`S8_REPORT`, `s8_table`; S9c, S8 in the damped world, is graded the same way).
  6. *What is known about the new form*: it was chosen after seeing S4a. On S4a it would pass at the main level (10.2
     runs for two) and fail at the quietest (5.5), so it does not pass everything. S8's data were unseen when it was
     chosen. The registered form stays in S8's report beside the graded one, with its own result ("would hold" or
     "would fail").
- **6 Dec, S4b ran.** Choosing among stored kinds works, and costs nothing over being told the kinds. Expectations 1
  to 3 hold. Every body's kind is named in 9 of 9 layouts at every count of runs from one, and the springs' scales
  come out within 0.1%. With 4 runs the gated graph is 1.017 times the stored kinds told every kind, and 0.016 times
  scratch, which, with one readout for every body, sits at 400% to 550% over the exact filter. The registered
  expectations did not ask about the stored kinds' own floor. Told every kind, they end 2.9% to 14.9% over the exact
  filter with sixteen runs (median 6.2%; S4a's one-kind graph 0.73%). An inspection after the run
  (`experiments/s4b_floor_check.py`, seed 0's three layouts) learned the kinds' readouts on the new layout itself
  from its twenty runs, every kind known. It ended at 3.5% to 5.0% whichever tank it used, against 5.2% to 12.3%
  carried. So a mixed world costs this graph five to eight times its one-kind floor, and carrying the stored kinds from
  the home costs 1.5 to 2.5 times more. Which part of the graph limits it there (linear readouts solved on three bodies'
  rows each, a wider spread of modes for the same three ringing modes) is not settled. S8's world has one kind, so it
  does not meet this floor.
- **6 Dec, S5 ran.** Told nothing, the graph read the world exactly. Expectations 1 to 4 hold: in 9 of 9 layouts at
  both levels the time-symmetric fit over the twelve unlabelled channels read the two directions, paired the channels
  into the bodies and kept exactly the springs, and the learned graph's excess is 1.000 times that of the graph told
  everything. That ratio is mechanical once the structure is read right: the two graphs are the same graph with their
  slots in another order, the same learner from the same start, and they agree within 3 x 10^-7. So expectation 4 is
  decided by the first three. No reading was close. The next split's residual was 101 to 362 times the right one's at
  the main level and 264 to 491 times at the quietest. The next pairing's score was 38 to 1,445 times the right one's at
  the main level, apart from one layout (seed 2's second) at 5 times, where two pairings fell within the factor of 10
  and the learner's energy chose right (the other 12% higher); at the quietest, 54 to 6,577 times. Every spring ranked
  above every other pair, and the energy at any other count of pairs was at least 12% above its value at eight. The
  quieter world reads more clearly, as in S1's addendum: the two-sided sum is exact for an undamped world left to
  itself, and the quietest level's kicks are a tenth of the main level's variance. The reading leans on one kind of
  pendulum, springs that pull along one axis and no friction; S8's world grants all three, and S9c adds friction.
- **7 Dec, S6 ran; S8 keeps its learner.** Expectations 2 and 3 hold: with one body hidden at the main level the
  structure was read exactly in 8 of 9 layouts, and the graph from scratch predicts at 1.016 times the exact partial
  filter's error and 0.975 times the excess of S2b's graph told the structure (medians). Expectations 1 and 4 fail:
  the count was right for two hidden in 7 of 9, and the graph from scratch beat the sensed bodies' own graph in 8 of 9.
  The misses have one cause, read after the run off the true stiffness. The count needs two directions of pull per
  hidden body, and each spring from a hidden body to a sensed one adds one. Seed 1's second layout hides a body with
  two springs, at 45 and 58 degrees: its pull's second direction is 0.11 of its first and stood at 1.6 times the noise
  (the threshold is 2). It was counted right, but its second tilt was not recovered; at the main level its springs
  came out wrong and the graph predicted at 280% over the exact filter, against the sensed bodies' own graph's 174%.
  Two layouts hide two bodies with three springs leaving them, one nearly along another's axis (the third direction
  0.03 and 0.09 of the first); the count saw two directions and said one body. Several starts for S8's learner,
  proposed in S2b's entry in case S6's learner stopped short as well, are not added. Read right, learning from the
  completed fit started within 1.7 times its level's lowest objective in 15 of 17 settings and ended within 2% of it
  in all 15 (S2b's learner, told the structure, on the same settings: 5 of 9 at the main level). At the main level it
  stopped short only where the springs were already wrong, which several starts of the angles cannot repair, since
  learning turns springs but neither adds nor removes one. Its one stop from a right reading came at the quietest
  level (seed 1's first layout, from 18 times the lowest objective to 5.2), which S8 does not run. The cost would be
  S8's learning several times over. Noah can reverse this before S8 runs; S9c runs S8 as it stands, so the same
  holds there.
- **7 Dec, S7a ran.** Expectations 1 and 2 hold at both levels. One step ahead the graph's excess NLL is 0.0008 and
  0.0013 nats per tilt (G2's 0.005 and 0.009), level with Part 1's best readout, its 90% intervals holding 90.0%.
  Running free with noise at the senses, its spectrum is 0.63 and 0.99 times as far from the real runs' as the true
  model's own runs. Expectation 3 fails at both: with the noise in its reservoirs the spectrum's gap is 2.33 and 1.53
  times that with noise at the senses. Two readings after the run. The true model's gap scatters per layout (the
  graph's ratio to it runs from 0.48 to 1.5 at the main level), so the low gap of the sense-noise runs at the main
  level swells expectation 3's ratio. Against the true model's own runs, the reservoir-noise runs sit at 1.48 and 1.51,
  at expectation 2's bar; G2 found 2.32 and 1.04 with G1's graph. S7 plans with the model's mean (the Riccati
  recursion), so where the noise sits does not enter its plans.
- **7 Dec, S7b ran.** Expectation 1 holds: rolled forward 64 ticks, the graph's error is 1.009 times the exact
  filter's at the main level (1.035 at the quietest), flat from 1 tick to 64, and it beats its own direct readout for
  64 ticks in 9 of 9 layouts (the direct readout at 2.02 and 6.94 times the exact filter's). Expectation 2 fails: at
  the largest swing the default readout leaves 0.973 of the linear readout's error 16 ticks ahead (1 tick: 0.976),
  not 0.9 or below. Its gain is a few percent at every swing up to 16 ticks, largest at 4, and gone at 64; N1's
  trained ReLU networks left 0.60 to 0.72 at 16 steps. S8's world does not bend, so this does not touch S8. A later
  world that bends would want trained hinges (N1) rather than the default readout's fixed nonlinear block.
- **7 Dec, S7 ran.** All four expectations hold. The graph's plan to the episode's end cost 1.0000 to 1.0001 times
  LQG's (medians), 1.0003 in the worst of 144 settings, a hidden body included, as expected before the run (a
  controller's cost is second order in its model's errors). Plans of 16 ticks kept 48% to 50% of LQG's gain over
  doing nothing at the gentle push cost and 70% to 74% at the hard; plans of 64 ticks, 86% to 87% and 91% to 93%; the
  graph's within 0.19 points of the true model's. The habit kept 94% to 96% at the gentle cost and 88% to 93% at the
  hard (medians). Two inspections after the run. `experiments/s7_horizon_check.py`: with dear pushes the plan to the
  end calms the world slowly (no mode falls by e in under 82 ticks), so a 16-tick plan sees little of what a push
  buys, has a quarter of its gain and pushes a third as hard; with cheap pushes the plan stops the pushed bodies
  within 11 to 13 ticks, which a 16-tick plan sees too. `experiments/s7_habit_check.py`: on seed 0's first layout at
  the quietest level, every body sensed, hard push cost, the habit's loop was unstable (`hold`: 4.4 times LQG's cost,
  doing nothing 1.9), its pushes growing 1.6 times every 57 ticks, on its own training episodes too. Its ridge was
  chosen, as registered, by how well it copies the plan's commands on held-out episodes, which hardly varies over the
  grid (0.148 to 0.162 of their variance left), while the loop runs from unstable to stable and 95% of the gain at the
  strongest ridge. A habit should be chosen by the loop it closes. S8 has no habit.
- **7 Dec, S7d ran.** All five expectations hold at both levels. One quiet run read the springs exactly in none of
  27 runs at either level, its least-seen direction at 1.21 and 0.97 noise variances (median). At the same push power
  (within 8.2%, run by run) the chosen pushes read them exactly in 26 of 27 runs at the main level and 21 at the
  quietest, random pushes in 18 and 8; the chosen pushes' angle error was below random pushes' in 23 and 25 of 27
  runs, and they left the least-seen direction 5.3 and 5.1 times random pushes'. Against resonant pushes of a mode
  drawn at random they gained no exact reading (26 against 26, 21 against 21) and had the lower angle error in 16 and
  13 of 27 runs: what helped was resonance, as the test seed had shown. Against the same run left quiet, pushes at
  the world's frequencies raised the swing's mean square by 6% to 15% (median, run by run), white pushes by 1% to 3%.
  S8 learns from S3's white pushes, as registered.
- **7 Dec, S8 stopped in its first transfer; a guard added.** On its first two runs, seed 6's first layout was read
  with the one hidden body counted, but S1's selection kept no spring, and a graph without edges was not handled (an
  exception in `pgraph.filt`). Such a point now fails, as a wrong count does: there is no spring to learn through and
  none to carry the readout onto, so where it is the carried readout's first count, criterion 3 counts the layout as
  failed, as written for a wrong count before S8 ran. The same guard names the failure if a setting keeps no spring.
  Nothing else changed. S8 restarts from the commit that adds the guard. A setting saved at another commit is not
  reused (its stamp names the code), so seed 6's three settings, run at `2b6d8d8` before the stop, run again; their
  rows are compared with the first ones. S9c runs S8's code, so its checkout moves to the same commit (since
  `aad88ce` only inspection scripts were added).
- **7 Dec, while S8 runs: its reading of the directions, inspected.** Seed 6's three settings, run again at `7451f1c`,
  match the rows run at `2b6d8d8` to the bit (the stamp and the timings aside). In its third layout S8 read the count,
  the bodies, the springs and the actuators right and the directions wrong (the scratch graph's excess 212% against
  3.1% told the structure), which S8's report, as first written, did not show: it checked the bodies, the springs and
  the actuators only. The report and the layout table now show the directions too; no criterion changes. An
  inspection (`experiments/s8_directions_check.py`) replays S8's reading up to the directions, with the same code and
  random streams, and compares it with the truth. The reading (S5's) takes the completed coupling's four least-moved
  motions as the free ones (six bodies on eight springs have exactly four: two shifts, the turn, one mechanism) and
  picks the balanced +-1 pattern nearest their span. When a fifth motion is soft, or the estimate noisy, the
  estimated four lean toward it (their last direction sits 45° to 88° from the true free motions in the misread
  layouts, and up to 77° in some read right) and a wrong pattern can fit better; in seed 6's third layout three
  bodies lie almost on a line, joined along it, and its fifth motion is 2e-6 as stiff as the sixth. The search reads
  every layout right on the true coupling, and the pushes are not the cause (with them made negligible the same
  layouts misread). Run on seeds 7 and 8 before
  they finished, the inspection predicts misreads in 7·2, 8·0 (by 0.006) and 8·1: about four of S8's nine. S8 runs on
  unchanged. An alternative found after seeing this: score each pattern by the stretch it causes, the least
  |C [v; h]| over the hidden body's channels h, which weighs each motion by its stiffness instead of cutting at four.
  It reads all nine of S8's layouts right, and all nine of seeds 9 to 11 (no stage uses them), where S5's reading gets
  six, its best pattern at least twice as good as the runner-up in all eighteen. It is not used in S8 or S9c; whether
  a rerun of S8 uses it (on seeds not yet seen, registered before it runs) is Noah's call.
- **7 Dec, S8 ran.** Criteria 1 and 2 hold in the median, by one layout; criterion 3 fails in both its forms. The
  reading came out right in 5 of 9 layouts (the directions in 5, the bodies and the springs in 7, the actuators in 6),
  and the outcome follows it. Read right, scratch ends at the told graph's excess (ratio 1.000) and its plans keep
  99.6% to 100% of LQG's gain. Misread, its error is 2.5 to 3.3 times the exact partial filter's (13 to 129 times the
  told graph's excess) and its plans keep 71% to 87%. Every misread began with the directions. Where the estimate's
  fourth least stiffness stayed at two thirds of the true fifth or below, three of three layouts read right; where it
  came within a tenth of it or passed it, four of six misread, as the Davis-Kahan bound allows. Transfer: on two runs
  (one fitted) the reading failed in 8 of 9 layouts, so the graded criterion fails on the reading, not on the readout;
  the registered form fails too (within reach in 2 of 9). With more runs a carried readout helps only where both
  layouts were read right and the source learned well (6·0: 0.93% at eight runs, scratch 4.0%); from a misread source
  it stays at 210% to 280%. Even told the structure, the graph sat above 17% in three layouts (7·1, 8·0, 8·2), where
  S2a and S3 alone cost 1.1% and 2.0%; why is not known. `experiments/s8_goals_check.py` replays the misread layouts'
  goal episodes from S8's saved arrays (shares reproduced to the fifth digit): the sentinel pushes about as hard as
  LQG, but 24% to 43% of its push power points away from LQG's pushes, and the share kept falls as that grows (87%,
  87%, 79%, 71%). The stretch-based directions reading found after the first misread reads all nine layouts and seeds
  9 to 11 right; it is not used in S8 or S9c, and S9c runs as registered.
- **7 Dec, S8r registered, before it runs.** Noah's call on the audit of 7 Dec: S8r first, ahead of building the
  network's own dynamics. S8 as it stands, its directions read by the least stretch (`directions_stretch` in
  `s8_sentinel.py`, the score `experiments/s8_directions_check.py` used), on seeds 12 to 14 (`s8r_sentinel.py`,
  `configs/s8r.toml`, which differs from `s8.toml` only in its seeds, its section's name and the line `directions =
  "stretch"`). A smoke test on seed 6's third layout, which S8 misread, picked a different split with the stretch
  score (0.080, the runner-up 0.434; S5's reading 0.35 against 0.40); seeds 12 to 14 were not looked at. Graded as
  counts, as the audit recommends: a split between layouts read right and misread is better counted than summed up by
  a median (S2b, S8), with S8's medians beside them. Criterion 3 is graded as in S8 and expected to fail on its first
  count; the same comparison at four runs is reported beside it. It queues after S9c, from a checkout held at the
  commit that adds it. Expectations above.
- **7 Dec, S9b ran.** The graph carries the damped world: along the true axes its excess over the damped world's
  exact filter is S0's at both frictions and both levels (main 0.69% at 0.1/s and 0.3/s, against 0.65%; quietest 4.4%
  and 4.2%, against 4.3%). Of the twelve registered lines (three expectations, two frictions, two levels) eight hold.
  At the main level at 0.3/s the learned graph predicts within 1.17 times the true axes' excess, but its edges sit
  0.22° off, 22 times S0's against 12 registered; there the energy is lower at the learned edges than at the true
  axes in 8 of 9 layouts, so the twenty runs pin the angles less tightly, not the search. At the quietest level at
  0.3/s learning failed in 7 of 9 layouts (108% to 399% over the exact filter; the true axes 3.3% to 5.2%), and all
  three expectations fail there. `experiments/s9b_start_check.py` (after the run; it reproduces every recorded start
  energy) traces each failure to the start: the closed-form one-tick fit left 1 to 4 springs more than 20° off (the
  worst 30° to 88°), and no edge turned more than 20° in its 60 Adam steps in any of the 54 settings; the energy at
  the learned edges stayed 3% to 11% above the true axes' and was still falling at the last step. The two layouts that
  held are the only two whose every spring started within reach. S9a's damped fit reads the same runs' springs to
  0.073°, so the information is there; a start that survives heavy friction (that fit as the start, more steps, or
  L-BFGS) is untested and not registered. The sentinel's last learning step is this learner, so the failure would
  reach it in such a world; S9c runs at 0.1/s at the main level, where S9b holds. The smoke test's 5.99% (main level,
  0.3/s, half the runs) did not carry to twenty runs (0.58%).
- **7 Dec, S9c ran.** S8 as it stands, with friction at 0.1/s, read the structure right in 2 of 9 layouts (S8, the
  same draws without friction: 5). Two of the four graded lines hold: the hidden body's weaker residual direction fell
  to 2.77 times the noise (S8: 6.32; registered at most half), and the goals pass (94.8% of LQG's gain; S8: 99.6%).
  Expectation 1 fails (the count, bodies, springs and actuators exactly in 3 of 9; registered at least 5), and so does
  prediction (median ratio 34.4; S8: 1.000). Transfer fails as in S8. Told the structure, the graph's excess is S8's
  within 6.2% in every layout. The count held in all nine; in 3 of the 5 layouts S8 read right the directions came out
  right and the pairing of channels into bodies failed. `experiments/s9c_reading_check.py` (after the run; it
  reproduces both runs' readings) reads each layout with one thing changed. Without friction, given the hidden body's
  own readings, S8's reading reads 9 of 9, so S8's misreads came from the completion. S8r's directions read 9 of 9
  without friction and 4 of 9 with it, the pairing failing in the other five: the fit told friction turns none of
  them, the hidden body given turns three, both read 9 of 9, and four times the runs read 8 of 9. Misread, the plans
  cost 0.35% to 5.8% over LQG's (S8: 6.5% to 19%), as doing nothing costs only 1.33 to 1.48 times LQG's (S8: 1.62 to
  1.88): the goals criterion separates less in a world that stills itself. Not registered: the sentinel in a damped
  world with S8r's directions and more runs.
- **7 Dec, evening: friction, an open problem logged at Noah's request.** Worlds with friction that settle are not
  yet handled, and the failures so far are of two kinds. In S9b (0.3/s, the quietest level) learning failed in 7 of 9
  layouts from its start: the closed-form one-tick fit left springs more than 20° off, while S9a's damped fit reads
  the same runs' springs to 0.073°. There the information is in the runs and the method loses it. In S9c (0.1/s, the
  main level) the reading paired channels into bodies wrongly: with S8r's directions it read 4 of 9 layouts, and of the
  other five, telling the fit about friction repaired none, the hidden body's own readings three and four times the
  runs four (`experiments/s9c_reading_check.py`). There the runs carry too little: the hidden body's weaker direction
  stood at 2.77 times the noise, against 6.32 without friction. A world that loses energy says less per run unless
  something keeps it moving. Not tried: S9b with a start that survives heavy friction; pushes chosen for information
  (S7d's) in a damped world; a form of the goals criterion for a world where doing nothing costs little. Noah's view:
  learning from scratch through a narrow band may dissolve the question (a learned term for friction, or the agent's
  own pushes) or make it moot by changing the stack above it. To be taken up again when a narrow-band learner meets
  a damped world.
- **7 Dec, night: Noah's call, after the discussion of a narrow band.** S8r runs to its end. What follows it is
  basic predictive coding: the graph running its own dynamics (inference as relaxing error units, learning local and
  made one tick at a time), on S8's band, each piece judged against the closed-form result on the same data. The road
  to a narrow band is then sensor ablation (sensed bodies removed one at a time, each band against the exact filter
  given it), not a jump to one sense. The design goes to Noah before anything is registered (research plan, Part 4,
  proposed). A check toward it, after S2a and not registered (`experiments/s2a_relax_check.py`): told the true axes,
  the graph inferring its hidden body by relaxing its energy over the last 128 ticks, ten steps a tick on the hidden
  copies' error units, predicted the sensed bodies at 1.010 to 1.030 times the exact partial filter's error in four
  layouts (seed 0's three and seed 1's first, main level), where its Kalman filter sits at 1.007 to 1.011. Without a
  window (one-step temporal predictive coding) it sat at 72 times on the first layout: a hidden state enters no error
  at its own tick, and its evidence reaches the sensed bodies through the springs over the ticks after. 64 ticks were
  not enough in two of the four layouts (1.47 and 1.71), and relaxing the hidden states themselves, thirty steps a
  tick, reached 1.03 to 1.45.
- **8 Dec, S8r ran.** All three graded expectations hold, two by the narrowest margin the counts allow; transfer fails,
  as registered. On seeds 12 to 14 the directions read right in 9 of 9 layouts (S8: 5), and the count, the bodies, the
  springs and the actuators all exactly in 7 of 9 (S8: 5); prediction within 1.25 times the told graph's excess in 7
  of 9; goals at least 90% of LQG's gain for both goals in 9 of 9 (worst 94.6%). S8's medians beside them: 1.000 and
  99.99% (S8: 1.000 and 99.6%). The misses moved to the pairing of channels into bodies (12·1, 13·2), with two causes
  (`experiments/s8r_reading_check.py`, after the run; it reproduces the run's marks): 13·2 turns when the hidden body's
  own readings replace its completion (the true pairing's margin 1.05 to 0.12), 12·1 is a near tie that four times the
  runs settles (1.11 to 0.92) and the hidden body does not; both together read all nine. Misread, the sentinel kept
  94.6% and 96.1% of LQG's gain (S8's misreads: 71% to 87%). Told the structure, the graph sat 18.5% and 16.1% above
  the exact partial filter in 12·1 and 14·2, as in three of S8's layouts; why is not known. Transfer: on two runs the
  reading failed in 6 of 9 layouts, and with four runs scratch needs a median of 4 to match the carried readout.
