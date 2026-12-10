# Part 4: the network runs itself

Part 3 built every piece of the sentinel in closed form: inference is a Kalman filter, learning a solved readout plus
Adam over a batch of twenty runs, planning a linear-quadratic solve. Part 4 replaces them with predictive coding's own
dynamics, one learner at a time, each judged against the closed-form result on the same data. Every stage's
expectations are registered here before it runs.

## Noah's decisions (9 December)

- **Three things learn, on three clocks.** The states (value and error units) relax every tick; the readouts, after
  every vertex and edge's reservoir, learn by local rules, online; the restriction maps (encoding into and decoding out
  of each edge's subspace, a zero map being no edge) learn at the graph's level. Precision and structure come later.
- **Readout horizons: try the gamut.** One tick, a forward path, a centered path (some backward prediction), untied
  (a readout per column) and tied (one model learned from the errors of its own path).
- **Restriction maps: causal first.** A map carries a vertex's state into its neighbour's prediction a tick later: a
  time-lagged canonical correlation, the subspace of one vertex's present that agrees with the other's future. Maps for
  agreement within a tick come later, where two vertices represent the same thing; learned by energy alone they
  collapse to zero, so they need a normalization (canonical correlation) or a contrastive phase.
- **A directed graph whose cycles all pass through a delay.** Then the energy needs no partition function, inference
  relaxes on a symmetric Hessian, and the complex eigenvalues sit in the predicted dynamics. Noted as an arbitrary
  choice, made without confidence.
- **Sensor edges.** Senses enter through artificial edges clamped to the readings, so every vertex is a predictive
  coding unit learning one dynamical system from its inputs; clamping a vertex is the limit of infinite precision on
  its sensor edge. (Noah is flexible on this.)
- **The narrow band by sensor ablation,** once predictive coding works (7 December).
- **Parked:** a Hermitian (magnetic) Laplacian for directed graphs (MagNet), until the other learning has been tried.
- **The frame (9 Dec, evening): hierarchical, dynamic mean field.** One free energy over trajectories, and a ladder of
  factors separated by timescale: states, readouts, restriction maps, precisions, structure. Each factor is a Gaussian
  process over its level's trajectory (a mean path and a two-time covariance), not a single Gaussian; the factors are
  independent across rungs, and each is kept joint across time within its rung (P1a: one-step inference, which also
  factorizes across time, cannot track a hidden body). Every local rule is named as its factor's update with the
  covariance terms it drops, and each dropped term is tested.
- **Covariance terms computed exactly, and non-locally, for now:** from the window's inverse curvature. Sampling
  (Monte Carlo predictive coding) and approximating each unit's curvature are held as the local options; which comes
  first is left to Claude, and waits until both are measured against the exact terms (worked example, 9 Dec: in a slow
  AR(1) seen through noisy readings, learning the dynamics' variance from point errors collapses to zero; adding each
  tick's own posterior variance overshoots about tenfold and runs away upward; each unit's own curvature lands within
  5% per step but has no fixed point at the truth and creeps upward; only the full two-time covariance keeps the truth
  as a fixed point).
- **The readouts' local learner (after P0): recursive least squares first,** each vertex keeping the inverse of its
  inputs' covariance. A tank whose states are decorrelated by construction, and a local whitening learned by
  anti-Hebbian lateral weights feeding the delta rule, are held in reserve.

## Stages

| Stage | Question | Measured against |
|---|---|---|
| P0 · the readouts | With every body sensed and the maps told, do local rules learn the readouts? What does a path give? | the closed-form readout; the exact filter |
| P1a · the states | One or two bodies hidden, the model and readout told: does relaxing the energy track them? | the graph's own Kalman filter; the exact partial filter |
| P1b · sensor edges | Every body sensed through sensor edges of finite precision, the readout relearned with inference in the loop | the clamped graph; the exact filter |
| P1c · the covariance terms | The same loop with the mean-field ladder's covariance terms put back exactly (EM on the graph's linear model) | P1b; the clamped graph; the exact filter |
| P2a · today's maps, learned locally | One axis per spring learned online from the errors near it, the readout learning too | S0's learned angles; the true axes; S0's start (a closed-form Granger-style fit) |
| P2b · directed maps | An encoder and a decoder per ordered pair, through a delay; the structure from the same learning | (its questions for Noah, after P2a) |
| P3 · sensor ablation | Sensed bodies removed one at a time | the exact filter given each band |

## P0 · the readouts (registered 9 December, before the run)

**What runs.** S0's world, layouts and runs (seeds 0 to 2, nine layouts, the main and the quietest level), every body
sensed, the graph told the true axes (S0's `true` arm: split vertices, two hops, R1w's ringing tank, one linear
readout shared by every vertex). Sensor edges at infinite precision, so the readings clamp the vertices and the tank
states are the same whatever the readout: P0 isolates learning. `experiments/p0_readouts.py`; `configs/p0.toml`.

- **The closed form** (S0's ridge readout, its ridge chosen as S0's) is the reference, with a check that the tanks
  rebuilt here reproduce the graph's own predictions.
- **Local rules, one tick at a time** through the 20 training runs in order, from zero, one and five passes: the
  normalized delta rule (r += step e z / |z|², the predictive-coding update: each readout moves by its error times
  the tank state that made the prediction), shared across vertices and per vertex; the same with each input divided
  by its running RMS (still local to the synapse); and recursive least squares, each readout keeping the inverse of
  its inputs' covariance (local to the vertex, a lateral matrix learned by an anti-Hebbian rule, not to the synapse),
  which after one pass is the closed form.
- **Horizons.** Untied: a readout for x(t + k) and for x(t − k), k = 1 to 8, each in closed form. Forward, against the
  exact filter's k-tick prediction and against the one-step readout rolled forward (the whole graph on its own
  predictions, S7b). Backward (the centered path's other half): the error recovering the clean past, over the sense
  noise. Tied: one shared readout learned from the errors of each vertex's own 8-tick path (the vertex rolls itself
  forward on its own predictions while its neighbours stay at their readings, so the rule stays local), each horizon
  weighed by the inverse of its error at the start; L-BFGS from the closed form.

**A pilot on development seed 99 (layout 0; not graded)** set the steps (0.3 for the delta rule, the best after five
passes of 0.01 to 1; 0.1 for the scaled rule) and showed what the expectations below expect. The delta rule stalls:
after five passes it sat at 2.95 times the exact filter's error (main level) and 8.8 times (quietest), where the closed
form sits at 1.005 and 1.042. The readout's 43 inputs are nearly collinear: their second-moment matrix has a condition
number of 3 × 10¹², and 3 × 10¹¹ with every input scaled to unit RMS, 36 of 43 eigenvalues below a thousandth of the
largest. A first-order rule needs on the order of the condition number in ticks to resolve the smallest directions;
recursive least squares, which divides them out, matched the closed form to 7 × 10⁻⁷. The tied path left the readout
where it was (its energy fell by 3 × 10⁻⁵, also with tanks of one to three traces): a model this close to the world's
form is already at the path's optimum from one step. The backward readouts recover the past better than the readings
do, more so further back: 0.99 of the noise one tick back, 0.16 eight ticks back.

**Expectations** (seeds 0 to 2, nine layouts, at each level):

1. The tanks rebuilt here reproduce the graph's own predictions to 1e-6 in 9 of 9 (a check of the machinery).
2. Recursive least squares after one pass is the closed form: the weights within 1e-4 (relative) and the one-tick
   ratio within 0.1% in 9 of 9.
3. The delta rule stalls: shared, after five passes, at least 1.5 times the exact filter's error in at least 7 of 9;
   per vertex worse than shared in at least 7 of 9; scaled by running RMS, still at least 1.5 times in at least 7 of 9.
   The inputs' condition number above 1e10 in 9 of 9, raw and scaled.
4. Per vertex in closed form is worse than shared in at least 7 of 9 (a twelfth of the data per readout).
5. Untied forward readouts are within 1% of the rolled one-step readout's ratio at every k from 1 to 8 in at least 7
   of 9 (S7b found direct readouts far worse 64 ticks ahead; eight is short).
6. The backward readouts' error over the sense noise falls with the lag, below 0.3 at eight ticks in at least 7 of 9.
7. The tied path moves the one-tick ratio by less than 0.2% and the 64-tick rolled ratio by less than 0.5% in at
   least 7 of 9: on a model this well specified, the one-step readout already sits at the path's optimum.

What P0 decides: if the delta rule stalls as expected, the readouts' local learner is a design choice for Noah before
P2 (a vertex-local second-order rule, a reservoir whose states are decorrelated, or a local whitening learned by
anti-Hebbian lateral weights). P1 does not wait on it: it learns no readout.

## P0 ran (9 December)

All seven expectations hold at both levels (the tied path's at the quietest, 8 of 9). The delta rule after five passes:
2.76 to 3.05 times the exact filter (main; closed form 1.003 to 1.008), 7.9 to 8.8 (quietest; 1.024 to 1.060); the
inputs' condition number 2.6 × 10¹² to 1.0 × 10¹³ raw, 2.4 × 10¹¹ to 6.2 × 10¹¹ scaled; scaling by running RMS does
not help (main 1.9 to 11, quietest 8.4 to 139). Recursive least squares after one pass is the closed form (weights
within 5 × 10⁻⁶ main, 2 × 10⁻⁵ quietest). Untied forward readouts within 0.88% of the one-step readout rolled
(graded at k = 1, 2, 4, 8, where both were scored; the registration said every k from 1 to 8). Backward: 0.97 to 1.00
of the sense noise one tick back, 0.15 to 0.17 eight back, everywhere. Tied path: energy to 0.99997 of its start; the
one-tick ratio moved −0.07% to +0.33% (the one miss: 0·0 quietest), the 64-tick rolled ratio −0.16% to +0.11%.

Noah's call (9 Dec): recursive least squares first for P1b; the decorrelated tank and lateral whitening held in
reserve. Notebook `notebooks/p0_readouts.ipynb`.

## P1a · the states (registered 9 December, before the run)

**What runs.** S2's setting: S0's world, layouts and runs (seeds 0 to 2, nine layouts), the graph told the true axes
with its closed-form readout (P0: recursive least squares, local to the vertex, reaches it in one pass), and S2's three
settings: one body unsensed at the main and the quietest level, two at the main (drawn per layout from S2's stream;
the two include the one). Sensor edges at infinite precision, so a sensed copy's state is its reading.
`experiments/p1_states.py` (S2a's check of 7 December, `05-sentinel/experiments/s2a_relax_check.py`, with the tanks run
in their block form); `configs/p1.toml`.

Each tick, warm-started from the last, the hidden copies' states over the last L + 1 ticks move down the graph's
energy (each tick's errors weighed by the inverse of the innovations' variance, as the Kalman filter weighs them):

- **the window's minimum**, solved, at L = 0 (one-step temporal predictive coding), 64, 128 and 256;
- **error units**, 10 steps a tick, at L = 128 and 256 (the hidden copies' own errors descend; the states follow);
- **value units**, 30 steps a tick, at L = 128 (the states descend directly).

Scored as S2: the sensed copies' one-tick error on the clean next tilt over the exact partial filter's, and the hidden
copies' latest estimate over the sense noise; the graph's own Kalman filter is the reference.

**Why finite precision waits for P1b (a correction to what Noah was told on 9 December).** The readout was fitted to
predict readings from tanks fed by readings. Give the sensor edges finite precision and the sensed copies' states
become denoised readings: the tanks are fed something the readout was not fitted for, and the comparison would grade
the mismatch rather than the inference. So P1a clamps the sensed copies (the limit of infinite precision), and P1b
gives the sensor edges finite precision with the readouts relearned with inference in the loop, which needs the
readouts' local learner P0 left open.

**A pilot on development seed 99 (layout 0, main level; not graded)** set the bounds below. With one body hidden,
the graph's Kalman filter sat at 1.023 times the exact partial filter; the window's minimum at 110 (one step), 1.266
(L = 64), 1.051 (128) and 1.024 (256); error units, 10 steps, 0.18% and 0.44% above their window's minimum at 128 and
256; value units, 30 steps, 1.22. With two hidden, everything is harder: Kalman 1.105; the window 219, 18.8, 1.89,
1.155 (4.5% above Kalman at 256); error units 0.3% below their window's minimum at 128 (warm starts carry the earlier
windows) but 10% above at 256; value units 3.91. One finding the pilot added: error units at L = 256 predict the sensed
bodies within 0.44% of their window's minimum yet estimate the hidden body itself 26 times worse (2.5 times with two
hidden). The window's slow directions barely move the next tick's sensed prediction but carry the hidden state, and
ten steps a tick do not reach them. The hidden bodies are far less certain with two hidden: the Kalman filter's own
estimate has a mean squared error 68 times the sense noise's variance (1.5 with one), and the window at 256 has 2.3
times that.

**Expectations** (seeds 0 to 2, nine layouts, in each of the three settings unless named):

1. One step (L = 0) at least 10 times the exact partial filter's error in 9 of 9: the newest hidden state enters no
   error but its own.
2. The window's minimum falls as L grows (64, 128, 256) in at least 8 of 9.
3. At L = 256 the window's minimum is within 1% of the graph's Kalman filter in at least 7 of 9 (main, one hidden);
   within 2% at the quietest level (its filter remembers longer, so a fixed window cuts off more); within 10% with two
   hidden.
4. Error units, 10 steps a tick, within 1% of their window's minimum at both L = 128 and 256 in at least 7 of 9 with
   one hidden; with two, within 1% at 128 and more than 1% short at 256 in at least 7 of 9.
5. Value units (30 steps) worse than error units (10 steps) at L = 128 in at least 7 of 9.
6. The hidden copies' estimate at L = 256 within 1.1 times the Kalman filter's error in at least 7 of 9 with one hidden;
   within 3 times with two.
7. Error units' hidden estimate at L = 256 at least twice their window minimum's in at least 7 of 9 (the slow
   directions, from the pilot's one layout).

What P1a decides: the window and the form P1b and the stages after it use: the shortest L that meets (3), and whether
ten steps of error units are enough or the relaxation needs more steps (or a preconditioner) where the hidden state
itself is read, as it will be when the readouts learn from it.

## P1a ran (9 December)

Eighteen of twenty-one counts hold; expectation (4) fails in all three settings. One step: 34 to 1,411 times the best
possible. At L = 256 the window's minimum matched the graph's Kalman filter to 0.1% in 15 of 18 settings with one body
hidden (misses: 1·1 at +1.7% and +6.3%, and 1·0 quietest at +0.3%), to 0.4% in 5 of 9 with two (worst 2·0, +13.5%);
the misses are the layouts whose hidden body the filter itself sees worst (1·1: its estimate 34 times the sense noise
at the main level; with two hidden, 1·2 and 2·0, 364 and 307 times). Error units, ten steps a tick: within 0.06% of
the window at L = 128 in 8 of 9 (main, one hidden) but within 1% at both windows in only 4 (main), 6 (quietest) and 0
(two hidden; median 14% short at L = 128, which the registration did not expect). Their hidden estimate is 3 to 110
times the window's (median 54, main). Value units worse than error units in 26 of 27.

Reading: the window is the inference; ten plain steps a tick do not reach its minimum where it is ill-conditioned, and
the shortfall lands on the hidden states. A preconditioner (each unit's own curvature), more steps, or a learned start
before stages that learn from hidden estimates. Notebook `notebooks/p1_states.ipynb`.

## P1b · sensor edges (registered 9 December, before the run)

**What runs.** P0's setting (S0's world, layouts and runs; seeds 0 to 2, nine layouts; the main and the quietest
level), every body sensed, the graph told the true axes. Each sensed copy gets a sensor edge of finite precision
instead of being clamped to its reading: its state is a value unit, the sensor edge adds π_s (y_q − x_q)² to the
energy, and the tanks run on the states. Over the last L + 1 ticks the window's energy is minimized each tick (solved:
the ceiling of any relaxation, as P1a's window minimum) and the oldest state is committed as it leaves.
`experiments/p1b_sensors.py`; `configs/p1b.toml`.

- **Precision, fixed.** π_s = 1/σ² (the sense noise, told); the dynamics' precision is the clamped graph's
  innovations profile with its variance scaled by c. Neither learns (Noah, 9 Dec: precision comes later).
- **The readout, relearned in the loop by recursive least squares** (Noah's call after P0), pass by pass through the 20
  training runs from the closed form: the pairs are the tank state each prediction was read from (built from the
  window's estimates at that tick) and the committed state it predicted. The inference uses the previous pass's
  readout, so the readout learns every tick and the energy it defines changes once a pass.
- **Arms:** the clamped graph (the reference); a check (π_s = 10⁴/σ², one pass); learning in the loop at (L, c) = (32,
  1), (32, 0.6) and (16, 1), six passes; and two contrasts at (16, 1), three passes: the readout learned from tanks re-run
  on the committed (smoothed) states, and the dynamics' precision re-measured each pass from the committed states'
  errors (precision learning from point errors). Pass 0 of each is inference alone: the readout fitted to readings,
  fed denoised states.

**The question.** At the quietest level the clamped graph sits 4% over the best possible (S0, P0). A tank fed noisy
readings must average them over a long memory to filter; fed states it has already denoised, it needs only the short
memory of the dynamics. Does giving the senses finite precision, and relearning the readout for it, close that gap?

**Hidden bodies with finite precision wait (a narrowing of the stage as planned).** With every copy free over a
256-tick window, P1a's exact window would have 3,084 unknowns, rebuilt every tick while the precision profile changes;
P1b keeps every body sensed, where 16 to 64 ticks suffice (the pilot), and the hidden case waits for a solver that
scales (the error units, or a smoother).

**A pilot on development seed 99 (layout 0; not graded)** shaped the design. At the quietest level the clamped graph sat
at 1.042 times the exact filter. Inference alone was worse (1.198 at c = 1): the readout fitted to readings mismatches
denoised states. Relearned from the live tank states it converged in three to four passes to 1.021 to 1.025 (L = 16,
32 and 64 alike; c = 0.6 best, 1.021): about half the clamped graph's excess. At the main level it gained nothing
(1.0053 against 1.0046). Two ways of learning failed, and are kept as contrasts. Learning from tanks re-run on the
committed states (smoothed, so cleaner than what the readout sees when it predicts) drifted: 1.051, 1.134, 1.197.
Re-measuring the dynamics' precision from the committed states' errors ran away: the measured variance fell from 1.04
to 0.27, 0.047 and 0.002 times σ² and the ratio rose to 1.27, 1.50 and 6.0. The states follow the model more, the
model is fitted to those states, and their errors shrink: point errors understate the variance a precision should
learn, because they leave out the posterior's own uncertainty. With precision re-measured and π_s = σ⁻²/4 it reached
202 times.

**Expectations** (seeds 0 to 2, nine layouts):

1. The check (π_s = 10⁴/σ²) reproduces the clamped graph within 0.1% in 9 of 9 at both levels.
2. Inference alone is worse than the clamped graph in 9 of 9 at both levels.
3. At the quietest level, learning in the loop beats the clamped graph after six passes in at least 7 of 9, at each
   (L, c); at (32, 0.6) its excess is at most three quarters of the clamped graph's in at least 7 of 9.
4. At the main level, learning in the loop at (32, 1) is within 0.5% of the clamped graph in at least 7 of 9.
5. Converged: the last two passes within 0.2% of each other in at least 7 of 9, every live arm, both levels.
6. Learning from the committed states is worse than from the live tank states after three passes, in at least 7 of 9
   at the quietest level (against (16, 1)).
7. Precision re-measured from point errors runs away at the quietest level: its dynamics' variance falls every pass,
   and after three passes its ratio is at least twice the live arm's (16, 1) in at least 7 of 9.

What P1b decides: whether sensor edges of finite precision become the default (if (3) holds), and that precision
learning needs the posterior's variance (or a contrastive form) before it is tried (if (7) holds).

## P1b ran (9 December)

Ten of eleven counts hold; (3b) fails by one layout. At the quietest level, learning in the loop beat the clamped graph
in 27 of 27 (layout, arm) pairs: medians 1.017 to 1.021 against 1.043, the clamped excess cut to a median of 52 to 58%
(three quarters or less in 6 of 9 at (32, 0.6): 0·0, 2·0 and 2·1 kept 77%, 76% and 93%). Window and precision barely
mattered. At the main level: a median of +0.07% against the clamped graph (worst +0.25%). Inference alone: 1.088 (main),
1.135 (quietest). Learning from the committed states drifted (1.154 at the quietest after three passes, against 1.018);
precision re-measured from point errors ran away in 9 of 9 (variance 1.05, 0.27, 0.047, 0.002 times σ²; median 4.87 times
the exact filter after three passes). Both failures are the covariance terms the mean-field frame says are missing.

Reading: finite-precision sensor edges become the default where the graph learns in the loop. Next, P1c: the same loop
with the dropped covariance terms put back exactly (non-locally, for now). Notebook `notebooks/p1b_sensors.ipynb`.

## P1c · the covariance terms (registered 9 December, before the run)

**What runs.** P1b's setting (S0's world, layouts and runs; seeds 0 to 2, nine layouts; the main and the quietest
level), every body sensed through sensor edges of finite precision, the restriction maps told. The graph is then a
linear state-space model in its tanks and states, s(t) = [z(t); x(t)] (x(t+1) = R z(t) + r0 + w; the tanks fixed;
y = x + v), and the ladder's updates can be computed exactly, as Noah set on 9 December. The states' factor is the
posterior over the whole path (a Gaussian process): the Kalman filter and RTS smoother on s, whose lag-one
cross-covariance carries every two-time term through the tank's memory. The slow factors' updates (the readout, the
dynamics' variance s_dyn, the sense noise s_obs) are EM's M-step on the expected statistics.
`experiments/p1c_em.py`; `configs/p1c.toml`.

Arms, each from the clamped graph's readout and innovations' variance (as P1b):

- **full**: every covariance term; s_obs told (σ²); SQUAREM-accelerated EM (Varadhan and Roland 2008: the same fixed
  points in fewer evaluations), 30 evaluations; both levels.
- **full_obs**: the same with s_obs learned, from four times the truth; 15 evaluations; quietest level.
- **own**: each tick's own covariances kept, the cross-time term Cov(x(t+1), z(t)) dropped (a static mean field);
  plain EM, 6 evaluations; both levels.
- **point**: smoothed means alone (P1b's two failing learners, exactly); plain EM, 4 evaluations; both levels.

Scored as P1b: the Kalman filter on the learned model predicts the test runs online; the one-tick error on the clean
next tilt over the exact filter's. P1b's arm learned in the loop (32, 0.6), on the same layout, is the comparison.

**A pilot on development seed 99 (layout 0; not graded).** At the quietest level (clamped: 1.042; P1b's live arm on this
layout: 1.021) full EM reached 1.0034 after 31 evaluations, its dynamics' variance falling from 1.04 to 0.097 σ²
and still moving slowly; plain EM was at 1.0061 after 40. From a start thirty times lower the readout adapted within
a few evaluations and the variance barely moved (0.031 to 0.034 σ²; 1.007 after 19): prediction depends only weakly on
s_dyn once the readout fits it. At the main level, full EM ended at 1.0077 against the clamped graph's 1.0046. With the
sense noise learned too, EM settled within nine evaluations at s_obs = 0.56 σ² and s_dyn = 0.47 σ², predicting at
1.021, and stayed (less than 0.5% of drift in 16 more): the split between the two noises is weakly identified. Point
errors collapsed as in P1b (variance 1.04, 0.27, 0.045, 0.0018 σ²; error 4.1 at the quietest, 1.28 at the main).
Dropping only the cross-time term did not overshoot upward as the AR(1) example did, because here the readout learns
too: the missing Cov(x(t+1), z(t)) biases the readout instead, and prediction degraded to 1.10 (quietest) and 1.11
(main). One evaluation takes about 11 s (the covariance recursion on 516 states); the run takes about three hours.

**Expectations** (seeds 0 to 2, nine layouts):

1. At the quietest level, full EM beats the clamped graph in at least 8 of 9.
2. At the quietest level, full EM beats P1b's arm learned in the loop (32, 0.6) in at least 7 of 9.
3. At the quietest level, full EM's excess is at most a quarter of the clamped graph's in at least 7 of 9.
4. At the main level, full EM is within 0.5% of the clamped graph in at least 7 of 9.
5. Full EM does not run away: its dynamics' variance stays above σ²/100 at every evaluation, 18 of 18.
6. The sense noise, learned, settles below the truth (between 0.3 and 0.9 σ²) and predicts worse than when told, each
   in at least 7 of 9.
7. With the cross-time term dropped, EM ends worse than full EM and than the clamped graph, in at least 14 of 18.
8. Point errors collapse: the variance falls every evaluation, below σ²/100 at the fourth, with the error at least 1.2
   times the clamped graph's, in at least 14 of 18.

What P1c decides: whether the exact covariance terms make learning in the loop work. If (1) to (5) hold, the exact
version is the reference the local versions (sampling, each unit's own curvature) must match next; (6) decides whether
the sense noise can be learned here or must stay told.

## P1c ran (9 December)

Five of eight hold; (2), (3) and (6) fail. With every covariance term put back, full EM beat the clamped graph at the
quietest level in 8 of 9 layouts (median 1.0245 against 1.0434), but it closed less of the clamped graph's excess than
registered: a median 44%, not three quarters (the excess kept a median share of 56%; a quarter or less in 1 of 9). Nor
did it beat P1b's simpler learner (4 of 9; P1b's median 1.0208). At the main level it stayed within 0.5% of the clamped
graph in 7 of 9 (median +0.31%; outside it, 0·0 at +0.81% and 2·0 at +0.56%). The frame's diagnosis of P1b
held: with the two-time covariance nothing ran away (the dynamics' variance above sigma^2/100 in 18 of 18, lowest 0.073
sigma^2) and nothing drifted, while smoothed means alone collapsed as in P1b (17 of 18: the variance 0.0016 to 0.0028
sigma^2 after four evaluations, the error 1.18 to 7.2 times the exact filter's), and dropping only the cross-time term
ended at 1.04 to 1.16 (worse than full EM and than the clamped graph in 17 of 18). The sense noise, learned, settled at
0.56 to 0.58 sigma^2 in 9 of 9, below the truth as registered; but it predicted better than when told in 5 of 9
(median 1.0206 against 1.0245), not worse.

The run reached the 2-hour limit just after seed 1; seed 2 was resumed from the same commit (`23b4d4b`, in a clean
worktree) into the same results. Seeds 0 and 1 also record `code_at_save`: the branch moved on (the plan, P2a) while
they ran; the code that ran is the commit they started from.

**A check after the run (not graded): is EM short of its fixed point, or is the fixed point short?** On 0·0, where full
EM ended behind the clamped graph at both levels (1.0476 against 1.0307 at the quietest, 1.0132 against 1.0051 at the
main). Continued to 90 evaluations it reached 1.0442 and 1.0103, the dynamics' variance still falling (0.048 and 0.031
sigma^2): EM is slow here. With that variance held fixed and the readout alone learned by EM (40 steps), a smaller
variance gave both a higher likelihood and a better prediction (quietest: 1.0419 at 0.03 sigma^2, 1.0466 at 0.085,
1.0461 at 0.3, 1.0509 at 1; main: 1.0106 at 0.03, 1.0130 at 0.08, 1.0192 at 0.3, 1.0368 at 1). Yet the readout fit to the clean
tilts, whose one-tick residual is tiny and white (0.00003 sigma^2 at the quietest level; autocorrelations within 0.07),
fits the noisy runs far worse as a trajectory model with that residual's variance (log-likelihood -161 per reading,
against +5.1 for EM's) and predicts at 2.62: the pendulums never damp, so a nearly deterministic model has no room for
small errors in its frequencies, and the trajectory likelihood needs a dynamics' variance far above the one-tick
residual. Where EM's fixed point sits, and whether it beats the clamped graph there, stays open; finding out needs EM
run to convergence or a direct optimizer of the likelihood. `experiments/p1c_likelihood_check.py`.

Reading: the exact covariance terms do what the frame says they do (no runaway, no drift, and learning in the loop
beats clamping at the quietest level), but at thirty evaluations exact EM is no better than P1b's simpler learner, and
the sense noise learned helps prediction rather than hurting it. Under the registered decision (1) to (5) did not all
hold, so the local versions of the covariance terms have no reference worth matching yet; P2a (the maps, senses clamped)
does not depend on this and goes next. The question this leaves is for Noah (Questions, after P2a). Notebook
`notebooks/p1c_em.ipynb`.

## P2 · the restriction maps (proposed for Noah's review, 9 December; not registered)

**The question.** Can the restriction maps learn through the energy, locally and online, as the slow rung of the
ladder; and can the structure (which maps are zero) come out of the same learning?

**P2a: today's maps, learned locally (no architecture change).** One axis per spring (rank one, the same map both
ways, S0's parametrization). Each tick, every edge's angle moves by the error at the copies its messages reach times
an eligibility trace: how the angle has moved those copies' tank states, run forward through the same fixed tank
(exact, because the tank is linear; local to each copy). The readout by recursive least squares, as decided. Measured
against S0's angles learned by Adam over twenty runs, the true axes, and a Granger graph estimated on the same data.
A feasibility pilot (development seed 99, scratch): with the readout re-solved once a pass, the angles went from 20 to
45 degrees off to within 0.03 to 0.15 degrees in 6 to 10 passes at the main level, but only with a hand-annealed step;
at the quietest level, from 45 degrees off, one spring stuck far from its axis. Under the frame, the readout and the
maps are both slow rungs and strongly coupled, so factorizing them is expected to be slow; S0 avoided that by
re-solving the readout inside each map step.

**P2b: directed maps (an architecture change, so it waits for Noah).** Per ordered pair v -> u, an encoder E (R^m ->
R^n) and a decoder D (R^n -> R^m) through a delay, learned from u's error a tick later; a zero map is no edge. Under
the frame its update is the maps' M-step; the maps enter the model through K and K^2, so the step is a gradient
(generalized EM), not a closed form. Granger non-causality from v to u is exactly D E = 0 (the 9 Dec reading), so
structure can come from group sparsity over each map (neural Granger causality) or from Bayesian model reduction.

**Noah's call (9 Dec, evening): P2a first; P2b after it,** with its questions answered then. On whether directed
maps need MagNet: not for inference or learning, as long as every cycle passes through a delay (the decision of 9 Dec).
The energy is a sum of squared prediction errors, so its curvature for inference (J^T Pi J) is symmetric whatever the
maps' direction, and the model is a product of normalized conditionals, so there is no partition function; the
direction sits in the predicted dynamics (complex eigenvalues), not in the energy. A Hermitian Laplacian matters in two
other places. (1) The tanks' hop channels, Kx and K^2 x, are polynomial filters in K. With directed maps K is no longer
symmetric: its eigenvalues can be complex and its modes are not orthogonal, so prediction still works but the
channels lose their spectral reading. The magnetic Laplacian (MagNet: Zhang, He, Brugnone, Perlmutter and Hirn 2021)
keeps it by carrying each edge's direction as a phase; its sheaf version, the directed sheaf Laplacian (Fiorini et al.
2025), is Hermitian and reduces to today's sheaf Laplacian on an undirected graph. (2) Maps for agreement within a
tick: there the obstacle is the partition function, which a Hermitian form does not remove. MagNet stays parked; (1)
is added to P2b's questions.

**Questions for Noah (after P2a):**
1. P2a first, then P2b? (Answered: yes.)
2. For P2b: the stalk's dimension n (1, as today, or 2); candidate edges (the springs' pairs, structure told, or all 30
   ordered pairs); the structure criterion (group sparsity or model reduction); the start (small random, or a
   time-lagged canonical correlation between each pair); and whether K built from the directed maps stays real and
   non-symmetric (no spectral reading of the hop channels) or becomes the Hermitian directed sheaf Laplacian (the
   spectral reading kept, at the price of complex channels in the tanks).
3. From P1c: where does the precision rung go next? Exact EM fixed P1b's failures but, at thirty evaluations, did no
   better than P1b's simpler learner, and the sense noise learned predicted better than told. Options: (a) leave the
   precisions told (or learned as P1b's arm) and move on, precision returning with the structure rung (Claude's
   recommendation: your 9 Dec call put precision and structure later); (b) find where EM's fixed point sits on a few
   layouts, by EM run to convergence or a direct optimizer of the likelihood (an hour or two of compute per setting);
   (c) a noise model with room for the model's own errors (generalized coordinates of motion, as in dynamic expectation
   maximization: colored rather than white fluctuations), an architecture change.

## P2a · today's maps, learned locally (registered 9 December, before the run)

**What runs.** P0's setting (S0's world, layouts and runs; seeds 0 to 2, nine layouts; the main and the quietest
level), every body sensed and clamped; the graph P0's, its K built from one angle per spring (S0's parametrization; at
the true axes it is P0's K exactly). The 20 training runs stream in parallel, one tick at a time, learning on the ticks
after the burn; a pass is one sweep through them. Per tick, after the senses arrive: each copy's error; the shared
readout by recursive least squares with a memory of about half a pass (the faster rung); each spring's eligibility
trace, its effect on the tank states of the copies its messages reach, run forward through the same fixed tank
(real-time recurrent learning, Williams and Zipser 1989: exact while the angles hold still, and nonzero only at the
spring's two bodies and their neighbours); and each angle's step. The first pass is the readout's alone, while each
spring fills its curvature memory (see Changes: without it, two far starts wandered).
`experiments/p2a_maps.py`; `configs/p2a.toml`.

Arms, 40 passes each:

- **gn_s0**: each spring's own Gauss-Newton step, sum(error x trace) / its curvature, the curvature (its summed squared
  trace) remembered over about one pass: Ljung and Soderstrom's recursive prediction-error method (1983) with each
  parameter's own diagonal, which makes it local; the two memories make two timescales (Borkar 1997). From S0's start:
  the closed-form joint fit (`granger_init`, recomputed exactly as S0 made it), which regresses each vertex's next
  reading on its own reservoir and on its differences to every candidate source, a Granger-style fit.
- **gn_far**: the same from every axis 20 to 40 degrees off, at random signs.
- **grad_s0**: the plain gradient, a fixed step times mean(error x trace) (predictive coding's default; the step, 10,
  set on development seed 99 at the main level), from S0's start.

Under the frame: the maps are a slow rung, and each step is their M-step taken one spring at a time, with the
cross-spring terms of the curvature and the maps' coupling to the readout dropped; the separation of the two memories
stands in for the coupling.

Scored every 4 passes on the 10 test runs after the burn: each spring's angle from its true axis; the one-tick error on
the clean next tilt over the exact filter's, with the readout re-solved in closed form on the 20 training runs at the
current angles (P0's ridge: the angles' quality) and with the online readout as it stands. References in the same
pipeline: the true axes (told), S0's start, and S0's learned angles (`crossfit`, Part 3's learner, and `adam`), rebuilt
from S0's stored errors (checked: they reproduce S0's medians and maxima exactly).

**A pilot on development seed 99 (layouts 0 to 2; not graded).** At the main level, from S0's start (0 to 0.46 degrees
off; one tick 1.101 against the told graph's 1.0046), the rule settled by pass 8 at 0.016 degrees median and 0.044 at
most, one tick 1.0077; from 20 to 36 degrees off it reached the same angles by pass 16 (layout 0) and was at 0.012
degrees median by pass 40 on layout 2. At the quietest level, from S0's start, 0.008 degrees median and 0.015 at most
by pass 8 (one tick 1.0457 against 1.0419); from far, there by pass 16 to 24. The plain gradient matched it at the main
level (1.0073) but stopped short at the quietest (1.0513; angles 0.011 and 0.022 degrees). What did not work: a step
2.5 times the Gauss-Newton step diverged from far; a forgetting profile that grows the memory toward the whole history
(Ljung's) slowed a far start to 0.8 degrees after 20 passes; learning on the burn's ticks, where the tanks are still
filling, biased the online readout (1.25 at the quietest). No hand annealing is needed. The registered script's own
development run (seed 99, its own far stream) then found 2 of 6 far starts wandering toward the perpendicular axis (up
to 86 degrees off, still drifting at pass 40), their first steps taken on a curvature summed over a few ticks; with each
spring filling its curvature during the readout's pass, the 5 far starts tried, those two among them, reached the
angles S0's start reaches by pass 16, and S0's start was unchanged (0.016 and 0.008 degrees median).

**Expectations** (seeds 0 to 2, nine layouts, both levels):

1. From S0's start the local rule reaches S0's precision: gn_s0's median angle error is at most twice S0's crossfit's,
   in at least 7 of 9 at each level.
2. Its prediction matches the told graph's: one tick (the readout re-solved at its angles) within 0.5% of the told
   graph's at the main level and 1% at the quietest, in at least 7 of 9 at each level.
3. And S0's: within 0.5% of S0's crossfit angles' (the same pipeline), in at least 7 of 9 at each level.
4. It settles fast: every spring within 0.01 degrees of its final angle by pass 8, in at least 8 of 9 at each level.
5. From far it lands where it lands from S0's start: every spring within 0.01 degrees of gn_s0's final angle, in at
   least 7 of 9 at each level.
6. The plain gradient falls short at the quietest level: grad_s0's one tick is worse than gn_s0's in at least 7 of 9;
   at the main level within 0.3% of it in at least 7 of 9.
7. The online readout as it stands is within 0.5% of the closed one at gn_s0's final angles, in at least 7 of 9 at each
   level.
8. Locality: every spring's trace is exactly zero beyond its two bodies and their neighbours, in every arm and setting
   (54 of 54).

What P2a decides: whether the maps can learn locally and online to S0's quality. If (1) to (5) hold, each spring's own
Gauss-Newton step with its trace is the maps' rule, and P2b's directed maps start from it; (6) says whether each
spring's own curvature is needed.

## P2a ran (9 December)

All eight counts hold. Learned one tick at a time, each spring's own Gauss-Newton step on its eligibility trace reached
S0's precision from S0's start in 18 of 18 settings: median angle errors of 0.013 degrees at the main level and 0.005 at
the quietest, against 0.010 and 0.006 for S0's learned angles (Adam on the energy cross-fitted over the 20 runs; S0's
plain Adam arm, 0.025 and 0.012). S0's start, the closed-form Granger-style fit, sat 0.11 to 0.65 degrees off (median
0.38), its one tick 1.08 to 3.01 times the exact filter's. With the readout re-solved at the learned angles the one tick
was within 0.5% of the told graph's in 18 of 18 (medians +0.05% main, +0.23% quietest) and of S0's learned angles' in
18 of 18 (medians -0.02% and -0.09%). It settled fast: every spring within 0.01 degrees of its final angle by pass 8 in
8 of 9 at each level (the exceptions, 0·2, moved 0.025 and 0.022 degrees after pass 8). From 20 to 40 degrees off it
landed exactly where it lands from S0's start in 17 of 18; the exception, 1·2 at the quietest level, slid the other way,
its springs drifting from 31 to 43 degrees off (median) toward the perpendicular while its error fell slowly, 7.8 to 7.4
times the exact filter's: a second basin, reachable from a start that far off. The plain gradient matched the
Gauss-Newton step at the main level (9 of 9 within 0.3%; median +0.00%) and fell short at the quietest (8 of 9; median
1.0452 against 1.0433). The online readout as it stood was within 0.5% of the closed one in 16 of 18 (medians +0.08%
and +0.16%). Every trace was exactly zero beyond its spring's two bodies and their neighbours (54 of 54). Code
`a2372ac`, about 24 minutes; the seeds also record `code_at_save` (P1c's write-up was committed while P2a ran).

Reading: the slow rung learns locally and online to the batch learner's quality. Each spring needs only its own
curvature (one number, summed from its own trace), the errors of the bodies its messages reach, and the readout learning
beside it on a shorter memory; its own curvature matters at the quietest level. This is the rule P2b's directed maps
start from, once Noah has answered P2b's questions. Notebook `notebooks/p2a_maps.ipynb`.

## Changes

- **9 Dec, P2a ran** (above): eight of eight; P2b waits for Noah's answers.
- **9 Dec, P1c ran** (above): five of eight; where the precision rung goes next is Noah's call.
- **9 Dec, before P2a's run: each spring fills its curvature memory during the readout's pass.** The registered
  script's development run (seed 99) found 2 of 6 far starts wandering, their first Gauss-Newton steps taken on a
  few ticks of curvature; the fix is the rule's (no new setting), checked on the development seed (above).
  Expectations unchanged.
- **9 Dec, before P2a's run: each arm's start recorded as pass 0** (its angles and one tick, for the figures; a
  measurement only, nothing registered changes).
- **9 Dec, P2a registered** (above): the maps learned locally and online, each spring's own Gauss-Newton
  step with its eligibility trace; P2 split into P2a and P2b in the stages.
- **9 Dec, evening: Noah's call on P2** (P2a first; P2b after, its questions then), **where MagNet would enter** (a
  question added to P2b), **and pull request #5 opened** (`part4-pc` into `part3-sentinel`, stacked on #3 and #4).
- **9 Dec, P2 proposed** (above, for Noah's review; not registered).
- **9 Dec, P1c registered** (above): the covariance terms exact, by EM on the graph's own linear model (Kalman filter
  and smoother), as the frame and the locality call of 9 Dec set.
- **9 Dec, P1b ran** (above): 18 settings, about 55 minutes.
- **9 Dec, evening: Noah's frame** (hierarchical, dynamic mean field) **and the covariance terms exact for now** (decisions,
  above).
- **9 Dec, P1a ran** (above): 27 settings, about 75 minutes.
- **9 Dec, P1b registered** (above): every body sensed; hidden bodies with finite precision wait for a solver that
  scales (the reason is under P1b).
- **9 Dec, Noah's call on the readouts' learner:** recursive least squares first; the other two in reserve.
- **9 Dec, P1a registered** (above). P1 split into P1a (sensor edges clamped) and P1b (finite precision, the readouts
  relearned with inference in the loop); the reason is under P1a.
- **9 Dec, P0 ran** (above): 18 settings, about five minutes.
- **9 Dec, P0 registered** (above), on the branch `part4-pc` from `part3-sentinel` at `203b2ed`.
