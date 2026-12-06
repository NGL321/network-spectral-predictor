# network-spectral-predictor
The goal of this project is to create a fully linear network approach to solving non-linear, non-stationary dynamical systems. This is a spectral graph-theoretic approach to a learning model. Areas to investigate are sheaves over the graph, reservoir approaches to predictors, and compositional multigraphs for changes in level of abstraction.

---

*Everything below this line was added by Claude on 25 November 2026; the paragraph above is Noah's.*

## Layout

```
src/nsp/                  the library: graphs, world, model, fit, lifts, detect, context, metrics, viz, results, config,
                          export (notebook to HTML with font-free math),
                          sheaf and sphere (stage 1.5), sense (step 2), reservoir and neural (the R series), study,
                          pgraph (Part 2: the predictive graph, in PyTorch)
tests/                    what the code is held to (pytest)
tools/build_math_notebook.py   builds notebooks/00_math_walkthrough.ipynb from the library (Part 1)
tools/build_graph_walkthrough.py   builds notebooks/01_predictive_graph_walkthrough.ipynb (Part 2)
notebooks/                the math walkthroughs, next to the library's own code (they run no Python): 00 for Part 1,
                          01 for Part 2
studies/01-multibody/     step 1: pendulums on springs
    configs/              one TOML per experiment, E0 to E6
    experiments/          one script per experiment; run_all.py runs every (experiment, seed) in parallel
    results/              per experiment and seed: metrics.json, arrays.npz, meta.json (code version, time, versions)
    figures.py            the study's figures
    build_notebooks.py    builds, executes and exports the presentation notebooks
    notebooks/            e0_calibrate ... e7_capstone, executed
studies/01b-sheaf/        stage 1.5, part A: spherical pendulums whose springs each lie along their own axis (a sheaf)
    configs/, experiments/, results/   A1 to A6
studies/02-hidden/        step 2: hidden information; only angles are measured, each body's sense is clamped
    configs/, experiments/, results/, figures.py, build_notebooks.py
    notebooks/            h1_clamped, executed
studies/03-reservoir/     the R series: reservoirs as tanks, one identical bank of fading traces per body, the graph and
                          the sheaf only in the readout
    configs/, experiments/, results/, figures.py, build_notebooks.py
    notebooks/            r1_tanks, r1w_waves, r2_horizons, n1_relu, executed
studies/04-predictive-graph/   Part 2, the G series: every vertex (clamped to its sense) and every edge a node with a
                          fixed reservoir and a readout that predicts its own next state; the edges' predictions feed
                          the vertices' reservoirs
    configs/, experiments/, results/, figures.py, build_notebooks.py
    notebooks/            g1_memory, g1b_split, g3_closed, g3d_learning, g4_readout, g2_sampling, executed
```

`nsp.study` holds the plumbing a study folder needs (configs, results, ledgers, logs, building the notebooks). Study 02 uses it; study 01 predates it and keeps its own copy.

## Running

```bash
pip install -e ".[notebooks,dev,graph]"             # graph = PyTorch, for Part 2
python -m pytest                                    # the closed forms, fitting, detection and recall
cd studies/01-multibody
python experiments/run_all.py                       # every experiment and seed (or a subset: run_all.py e2 e5)
python build_notebooks.py --execute --html          # build, run and export the eight notebooks
python ../../tools/build_math_notebook.py --html    # rebuild the math walkthrough after changing the library
cd ../02-hidden
python experiments/run_all.py && python build_notebooks.py --execute --html
cd ../01b-sheaf
python experiments/run_all.py                       # A1 to A6, three seeds each (about 3 minutes)
cd ../03-reservoir
python experiments/run_all.py && python build_notebooks.py --execute --html   # R1, R1w, R2 (5 minutes), N1 (30 minutes)
cd ../04-predictive-graph
python experiments/run_all.py && python build_notebooks.py --execute --html   # G1 (75 minutes on 2 cores), G1s, G1b (25), G3 (70), G3s, G3d (11), G4 (35 a seed, three seeds), G2 (8)
python ../../tools/build_graph_walkthrough.py --html  # Part 2's walkthrough
```

A notebook whose results are missing runs its experiment first, so `build_notebooks.py --execute` also works from a clean checkout.

## Viewing the notebooks

- Each notebook reads like a deck: title, the four status headers, a configuration ledger, the question with its prediction and pass criterion, the world, nominal vs actual, the analysis, an inspection report and a log.
- The players (play or scrub through a run, magnify the deviation) are HTML and JavaScript. They run in VS Code or Cursor, in Jupyter once the notebook has been run, and in the HTML exports (`--html` writes them to `notebooks/html/`, which is not committed).
- GitHub's notebook viewer strips scripts, so the players are blank there. Every player is followed by a static film strip that does render.
- The HTML exports draw their math with MathJax 3's SVG output (`nsp.export`), not the MathJax 2 that nbconvert ships with. MathJax 2 renders with web fonts fetched from its CDN; wherever a page's font policy blocks them (a published claude.ai artifact accepts fonts only from Google Fonts), braces turn into rows of boxes and matrices come apart. SVG output draws every glyph as a path and needs no fonts. MathJax 3 has no automatic line breaking, so on a phone a wide equation scrolls sideways in its own box.

## Vocabulary

Metrology terms, inverted on purpose: **actual** is the generated world (deterministic, exact by construction) and **nominal** is the model's prediction. **Deviation** = actual − nominal, judged against a **tolerance**: in, near (within twice the tolerance) or out.

## Notes on this first build

- Three seeds per experiment, on purpose: a first visual pass, not a statistics run.
- One notebook per experiment rather than one per rung.
- Gate detection defaults to non-negative least squares: plain least squares has an exact blind spot when several identical pendulums hang free and the data is one trajectory (derived in Part 9 of the math walkthrough, measured in E5).
- E6 decides whether a structure is new with a likelihood ratio against a freshly detected structure, not an absolute fit threshold, which flagged too few new structures.

## Notes on stage 1.5, part A

- The spherical world for small swings is exact (`sheaf.simulate_exact`); for swings of any size it is RATTLE, velocity Verlet with the rods' constraint solved exactly (`sphere.simulate`).
- A spring at its natural length is nonlinear at first order in swing / spacing (a sideways offset stretches it quadratically), while a pendulum's own nonlinearity is third order. So at large swings the springs are read from the current geometry, projected on each bob's sphere (`sphere.spring_reads`), and the body map is lifted with a rotation-equivariant quintic (`lifts.invariant_features(order=5)`); per-direction lifts cannot make a spherical pendulum's precession.
- `context.BindingVertex` takes each stored wiring's step directly (`steps=`), so the binding vertex works with the sheaf model's steps.

## Notes on the R series

- A tank is a bank of modes z_k(t) = mu_k z_k(t-1) + (1 - |mu_k|) y(t-1): real mu_k are decays (the diffusive tank, at
  1, 2, 4, ... ticks), complex ones ring. Every body gets the same tank, run on its tilts after rotating them into the
  frame of its springs' principal axes; the sheaf Laplacian, written in those frames, is the readout's lens between
  neighbours. With scalar readout weights the frames change nothing (checked to about 10^-12 of the sense noise); they
  are there for nonlinear tanks.
- The yardstick is the exact Kalman filter (`kalman_exact`: true model, true noise, started from the true prior on the
  initial state), the best any predictor can do at every step. The steady-state filter started from zero
  (`kalman_oracle` with `kalman_run`) is only as good once settled; in the quietest world it had not settled when
  scoring began, which the first R1 missed. Errors are compared on the clean next tilt: the measured tilt adds sense
  noise that no predictor can touch, and that noise was most of the one-step error.
- Ringing tanks are tuned from data: `spectral_periods` reads the band off the training runs' spectrum (power-weighted
  frequency quantiles) and `Tank.with_ringing` adds those modes to the octave ladder. In R1w that is what closes the gap
  in a quiet world.
- Random streams are named per layout and per (layout, noise level, split), so tanks of any size see identical layouts
  and runs.
- R2 fits one readout per horizon, directly. Its lens is the sheaf Laplacian in body frames divided by one fixed scale
  in every layout: dividing each layout by its own norm changes what the weights mean from layout to layout, and broke
  transfer in the first trial.
- `nsp.neural` holds the nonlinear readouts: ReLU or leaky ReLU hinges, either fixed at random with the output weights
  fitted by least squares, or a one-hidden-layer network trained by Adam with early stopping, in plain numpy, its
  gradients checked against finite differences. In N1 the trained network learns what the linear readout misses.
- The dense reservoir's spectral radius is chosen per layout on held-out training runs. Plain least squares; ridge did
  not help it (its useful directions are the weak ones), so it is left out.
- Transfer entropy is computed in the Gaussian form, half the log ratio of held-out residual covariances without and
  with the source tank (Barnett, Barrett & Seth 2009), both pairwise and conditioned on every other tank.


## Notes on Part 2 (the G series)

- Part 2 is a rebuild, not a next rung: the world, the yardstick (the exact Kalman filter, scored on the clean next
  tilt) and the notebooks' format are Part 1's, and G1 runs on R1's layouts and runs (the same named random streams),
  so every number pairs with a Part 1 number on identical data. The model is new: `nsp.pgraph`.
- Every reservoir is linear inside, with ON/OFF ReLU pairs on its input and on its states. While the senses are
  clamped, every reservoir's input is known for the whole run, so training filters every node of every run at once
  with FFTs (`filt`); `Stepper` runs the same graph one tick at a time, to close the loop (G2). The two agree to
  floating-point precision (tested).
- Readouts are solved in closed form (ridge chosen on held-out training runs). Projections and embeddings are learned
  by gradient of the vertices' error with PyTorch's autograd, which computes the gradient a local rule would follow;
  replacing it with local rules is a later step. Edges start from a joint least-squares fit of every vertex's next
  reading on its own reservoir and on the differences to all its candidate sources (`granger_init`), because
  pairwise covariances in a coupled system point the edges at random.
- Decisions made on seed 9 before G1 ran, and kept as variants in G1: designed tanks rather than random dense
  reservoirs (random ones were a far poorer memory here), one readout per family of nodes rather than one per node
  (per-node readouts paid about 20% for their own fitting noise), and edges that read the difference across their
  spring.
- While the senses are clamped, an edge reads its ends' readings, so a vertex hears its neighbours and never theirs: the
  graph reaches one hop per tick, where Part 1's best readout looked two hops out. G1s prices reach with perfect edges.
- G1's vertex readout is shared by every vertex but sees each vertex whole (both directions, ON/OFF pairs on the input
  and the states: 450 numbers). `Graph.make(..., split=True)` makes each vertex two copies of one column, one per tilt
  direction, with one readout for every direction of every vertex (113 numbers); G1b runs G1's graphs that way. The
  split readout was found with perfect edges on G1's layout 0 and checked on seed 9 before G1b ran.
- `Graph.make(..., hops=2)` lets every edge also read, through the same projections, the messages its two ends
  received a tick earlier from their own springs: a second hop, a tick late (for tied edges along the springs, a
  quarter of L^2 y(t - 1); tested). `send` chooses what an edge passes on: its predicted next state (`next`, G1's),
  its current state (`now`), or both. Every input is still known for the whole run, so training still filters whole
  runs at once. G3 runs the three fixes together, one setting at a time (each takes about 3.4 GB; `run_all.py` starts
  experiments side by side, so with under 8 GB run G3, G3d and G4 alone). G3s sets the same graphs' edges along the
  springs' true axes and learns only the readouts, to separate learning from the machinery.
- G1s's and G3's perfect edges solved their readout with a fixed ridge (1e-8 of the features' mean power) while every
  learned graph chose its ridge on held-out runs; in the quiet world the fixed ridge held the split references back
  (G3's design 6.5% instead of 5.0%). G3d solves every reference both ways and trains G3's best graph again, keeping
  its edges (G3 did not), to put the true value of each part back. From G3d on, every predictor chooses its ridge
  from `pgraph.FINE_RIDGES`, the same way; the published G1, G1s, G1b and G3 numbers are kept as they ran, with
  correction notes in their notebooks.
- `Graph.make(..., mu=...)` makes every readout linear by default: `linear_first` rewrites a tank's ON/OFF features,
  per state, with the tank's response to the signed input first (the same span), and the rest takes its own ridge
  `mu`, chosen with the ordinary one on held-out runs (`select_ridge(..., mus=NONLINEAR)`); `mu = inf` is a linear
  readout. It needs tanks, which filter the ON and OFF halves of their input apart. `Spec.build(..., "diff")` makes
  difference edges: tied edges whose two ends share one map (P^b = -P^a), the sheaf's coboundary. G4 prices both,
  and runs perfect edges in N1's world of large swings.
- `count_parameters` read a tank's Fourier kernel shape as the reservoir's size and miscounted tank readouts while G1
  ran; it now counts from the reservoirs themselves, and G1's notebook counts its graphs from the architecture.
- Validation: eight of Part 2's ten runs were saved from a tree with uncommitted changes (`+dirty`). On 5 Dec each was
  rerun from the committed code and compared number by number with the published one (`tools/compare_runs.py`). Five
  reproduce bit for bit, G1 too apart from the readout counts above; G1s and G2 differ only in their last digits (at most
  1.94e-8 and 1.3e-6 relative). The record, the reruns and the commands to check them are in
  `studies/04-predictive-graph/validation/`; each published run's check sits beside it as `reproduced.json`, and the
  notebooks' logs show it.
- A run records the version of the code that ran: read from the package's own repository at the start of the run, so a
  rerun written outside the repository no longer records `unknown`, and an edit made while a run is going no longer marks
  it dirty (if the tree changed, `meta.json` says so as `code_at_save`). Runs that use PyTorch also record its version
  and thread count. A notebook's log lists every run the notebook reads.
- G2's reservoir-noise sampler keeps the senses' own white noise and lets the reservoirs supply only the rest of the
  one-step spread: sense noise is the readings' whole spectrum above about 0.05 cycles per tick.
- PyTorch is an optional dependency (`graph`); everything else in `nsp` runs without it, and `tests/test_pgraph.py`
  skips when it is missing.
