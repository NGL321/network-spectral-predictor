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
| P2 · the restriction maps | Learned causally (time-lagged), through the energy | S0's angles learned by Adam; the true axes |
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

## Changes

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
