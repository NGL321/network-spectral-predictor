# network-spectral-predictor
The goal of this project is to create a fully linear network approach to solving non-linear, non-stationary dynamical systems. This is a spectral graph-theoretic approach to a learning model. Areas to investigate are sheaves over the graph, reservoir approaches to predictors, and compositional multigraphs for changes in level of abstraction.

---

*Everything below this line was added by Claude on 25 November 2026; the paragraph above is Noah's.*

## Layout

```
src/nsp/                  the library: graphs, world, model, fit, lifts, detect, context, metrics, viz, results, config,
                          export (notebook to HTML with font-free math),
                          sheaf and sphere (stage 1.5), sense (step 2), reservoir and neural (the R series), study
tests/                    what the code is held to (pytest)
tools/build_math_notebook.py   builds notebooks/00_math_walkthrough.ipynb from the library
notebooks/                00_math_walkthrough.ipynb: the math, next to the library's own code (runs no Python)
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
```

`nsp.study` holds the plumbing a study folder needs (configs, results, ledgers, logs, building the notebooks). Study 02 uses it; study 01 predates it and keeps its own copy.

## Running

```bash
pip install -e ".[notebooks,dev]"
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

