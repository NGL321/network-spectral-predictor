# Validation: Part 2's results, rerun from committed code

Every run records the commit it ran at (`meta.json`, `"code"`), with `+dirty` when the working tree held changes not yet
committed. All 57 runs of Part 1 are clean. In Part 2, 8 of 10 were not: G1, G1s, G1b, G2, G3 and G3s ran while
`nsp.pgraph` and the G experiments were still uncommitted (`dc1086a+dirty`), G3d at `1df8720+dirty` and G4's seed 0 at
`2cfc952+dirty` (its seeds 1 and 2 ran clean, at `5e73f44`). The flag says that something differed, not what, and it was
read when a run finished, so it may also have caught edits made while the run was going. So on 5 December 2026 each of
the eight was rerun from the committed code into a separate folder, and every number was compared with the published
one.

## Verdict

Every published number stands. Five of the eight runs reproduce bit for bit, and G1 does too, apart from readout counts
that were recorded before `count_parameters` was fixed. The other two, G1s and G2, differ in their last digits, by at most
1.94 × 10⁻⁸ and 1.3 × 10⁻⁶ relative: at least three orders of magnitude below the two or three significant digits the
notebooks print.

| Run | Published from | Rerun at | Numbers compared | Bitwise identical | Largest relative difference |
|---|---|---|---|---|---|
| G1 | `dc1086a+dirty` | `6966696` | 6,886 | all | 0 (and 42 of 48 readout counts changed, as expected) |
| G1s | `dc1086a+dirty` | `5e73f44` | 289 | 157 | 1.9 × 10⁻⁸ |
| G1b | `dc1086a+dirty` | `6966696` | 1,757 | all | 0 |
| G2 | `dc1086a+dirty` | `6966696` | 2,717 | 1,819 | 1.3 × 10⁻⁶ |
| G3 | `dc1086a+dirty` | `6966696` | 2,269 | all | 0 |
| G3s | `dc1086a+dirty` | `6966696` | 61 | all | 0 |
| G3d | `1df8720+dirty` | `6966696` | 1,239 | all | 0 |
| G4, seed 0 | `2cfc952+dirty` | `6966696` | 3,079 | all | 0 |

In all, 18,297 numbers (G1's readout counts aside), 17,267 of them bit for bit the same; the other 1,030 are all in G1s
and G2. The configurations match too: each run's `meta.json` holds its config, and the only difference is G4's
`run.seeds`, which went from `[0]` to `[0, 1, 2]` when seeds 1 and 2 were added.

## What moved, and why

**G1's readout counts.** `count_parameters` read a tank's Fourier kernel as the reservoir's size while G1 ran; it now
counts from the reservoirs themselves (see the README). The six counts that did not change belong to the leaky variant,
whose reservoirs are dense random ones, not tanks. Everything else in G1 is identical, the seven graphs it learns by
gradient in every layout and level included: the training reproduces exactly.

**G3d and G4's seed 0.** Identical bit for bit, so whatever was uncommitted when they ran did not touch their numbers.

**G1s and G2**, saved at 18:54 and 19:06 PST on 4 December from the uncommitted tree, are the only runs whose numbers
moved, and only in their last digits.

- In G1s, 132 of the 162 computed numbers differ, by at most 1.94 × 10⁻⁸. The pattern points at one path. Every number
  computed from linear features (no ReLU pairs) is bit for bit the same, and every number that goes through the ReLU-pair
  features differs, except split/1, whose input is the narrowest (two channels: the reading and one hop). The largest
  differences sit in the one row (layout 2, the main level) whose held-out runs chose a ridge of 10⁻¹⁰ where the others
  chose 10⁻⁸: a smaller ridge leaves the normal equations worse conditioned, so the solve magnifies a last-bit difference
  more.
- In G2, the teacher-forced fit already differs at about 10⁻¹⁰ (the one-step likelihood), and the free runs, which feed
  every prediction back in as the next input, carry that difference forward and let it grow, to at most 1.3 × 10⁻⁶.

Where it came from: both were rerun a second time, at `a6003da`, the first commit holding Part 2's code, in a detached
worktree that imported that commit's `nsp`. Both match the reruns at HEAD bit for bit (289 of 289, 2,717 of 2,717). So
the committed code is deterministic, and no commit since `a6003da` has moved either run. The published values came from
the uncommitted tree of 4 December: either its code summed these paths in a different order, or those runs differed in
something their metadata did not record (PyTorch's build, its thread count). That state was never committed, so which
one cannot be recovered. From `b7569ba` on, every run records PyTorch's version and thread count too.

## How

Each experiment script was run with `--out` pointing outside the results folder, at commit `6966696` (G1s at `5e73f44`,
whose code is the same: only notebooks and G4's results changed in between). `tools/compare_runs.py` then compares
every number in `metrics.json` (dicts by key, lists by position) and every array in `arrays.npz`; wall-clock timings
are skipped. A number counts as identical only if it is bit for bit the same.

To check the record without rerunning anything, from the repository's root:

```bash
R=studies/04-predictive-graph/results; V=studies/04-predictive-graph/validation
python tools/compare_runs.py $R $V/reruns g1 --expect 'parameters/readouts$'
python tools/compare_runs.py $R $V/reruns g1s g1b g2 g3 g3s g3d
python tools/compare_runs.py $R $V/reruns g4 --seed 0
python tools/compare_runs.py $V/reruns-a6003da $V/reruns g1s g2      # the reruns at a6003da against HEAD's
```

To rerun one (G3, G3d and G4 take about 3.4 GB each; run them alone):

```bash
cd studies/04-predictive-graph/experiments
python g1s_sensitivity.py --out /tmp/rerun
python ../../../tools/compare_runs.py ../results /tmp/rerun g1s
```

Run times on 2 cores: G1 75 minutes, G1s 3, G1b 24, G2 8, G3 67, G3s 3, G3d 11, G4 36 per seed.

## Files

- `reruns/<experiment>/seed-<n>/`: the reruns, as the scripts wrote them. Their `meta.json` says `"code": "unknown"`:
  the code version was then read from the folder a run was written to, which lay outside the repository. `log.txt`
  records the commit at the start of each rerun. From `b7569ba` on, a run records the version of the code that ran,
  read at its start, wherever it writes.
- `reruns-a6003da/`: G1s and G2 rerun at `a6003da`.
- `log.txt`: when each rerun started and ended, at which commit, and its comparison, as the runs wrote it (G4's seeds 1
  and 2, which ran the same afternoon, are in it too).
- Next to each published run, `results/<experiment>/seed-<n>/reproduced.json` holds its check (`compare_runs.py
  --record`), and the notebooks' logs show it.
