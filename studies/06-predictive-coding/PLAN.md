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

## Stages

| Stage | Question | Measured against |
|---|---|---|
| P0 · the readouts | With every body sensed and the maps told, do local rules learn the readouts? What does a path give? | the closed-form readout; the exact filter |
| P1 · the states | One body hidden, the model told: does relaxation track it, and with sensor edges of finite precision? | the graph's own Kalman filter; the exact partial filter |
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

Decision for Noah before P2: the readouts' local learner (recursive least squares per vertex, a decorrelated reservoir,
or local whitening by anti-Hebbian lateral weights). Notebook `notebooks/p0_readouts.ipynb`.

## Changes

- **9 Dec, P0 ran** (above): 18 settings, about five minutes.
- **9 Dec, P0 registered** (above), on the branch `part4-pc` from `part3-sentinel` at `203b2ed`.
