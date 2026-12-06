"""Build notebooks/01_predictive_graph_walkthrough.ipynb: the math of Part 2 (the predictive graph), with the code.

    python tools/build_graph_walkthrough.py          # write the notebook
    python tools/build_graph_walkthrough.py --html   # ... and export notebooks/html/01_predictive_graph_walkthrough.html

The companion of 00_math_walkthrough (Part 1), built the same way. The notebook runs no Python: every cell is Markdown.
What is derived from the library at build time: every code block (copied verbatim from src/nsp/pgraph.py with `ast`),
every number in a worked example (computed by calling the library), the diagrams, and the list of tests.
The prose and equations are hand-written. They explain the code; they are not a source of truth.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nbformat as nbf  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import torch  # noqa: E402

from build_math_notebook import bmat, code, fill, png  # noqa: E402
from nsp import pgraph as pg  # noqa: E402
from nsp import reservoir as rs  # noqa: E402
from nsp import sheaf, viz  # noqa: E402
from nsp.export import export_html  # noqa: E402
from nsp.results import git_version  # noqa: E402

C = viz.COLORS

TEST_NOTES = {
    "test_fft_filter_is_the_recurrence_for_random_and_designed_reservoirs":
        "the FFT filter equals the recurrence, step by step, for random, leaky and designed reservoirs, and the "
        "tank's channel-by-channel shortcut equals its dense form (Part 2)",
    "test_designed_reservoir_reproduces_the_part_1_tank": "the designed reservoir is Part 1's tank, one step ahead (Part 2)",
    "test_on_off_pair_loses_nothing": "ON minus OFF gives the input back; both are non-negative (Part 1)",
    "test_tied_messages_of_exact_stretches_are_half_the_sheaf_laplacian":
        "tied edges reading true stretches send ½ L_F y, the sheaf's pull (Part 4)",
    "test_ridge_readout_matches_least_squares": "the closed-form readout is least squares (Part 3)",
    "test_learning_the_edge_lowers_the_held_out_energy_of_two_coupled_bodies":
        "on two bodies where one drives the other, learning lowers the held-out energy, and the driving edge is worth "
        "more than the reverse one (Part 6)",
    "test_stepping_one_tick_at_a_time_reproduces_the_teacher_forced_pass":
        "the one-tick stepper reproduces the batched pass for free, pair and tied, bilinear, tank and leaky, whole and "
        "split vertices, and vertices alone (Part 8)",
    "test_two_hops_of_tied_edges_along_the_springs_send_a_quarter_of_l_squared_a_tick_late":
        "tied edges along the springs send ½ L_F y through the first hop and ¼ L_F² y a tick late through the second, "
        "and the two-hop graph's numbers are counted (Part 5)",
    "test_stepping_reproduces_the_teacher_forced_pass_with_two_hops_and_current_states":
        "the one-tick stepper reproduces the batched pass with two hops and current states, for tied, free and pair "
        "edges, tank and leaky reservoirs (Part 8)",
    "test_split_vertices_share_one_readout_across_directions_and_count_their_numbers":
        "a split vertex's copy reads one direction of its reading and message, one readout serves every direction of "
        "every vertex, and readouts are counted from the reservoirs themselves (Part 3)",
    "test_linear_first_spans_the_relu_pairs_and_leads_with_the_tanks_response_to_the_signed_input":
        "the linear-first basis spans exactly the ReLU pairs' features, and its first block is the tank's response to "
        "the signed input (Part 3)",
    "test_a_readout_linear_by_default_at_mu_inf_is_the_linear_ridge_on_the_tank_and_counts_only_that":
        "at μ = ∞ a readout linear by default is the plain linear ridge on the tank and counts only its linear block; "
        "μ is chosen with λ; dense reservoirs refuse it (Part 3)",
    "test_stepping_reproduces_the_teacher_forced_pass_with_readouts_linear_by_default":
        "the one-tick stepper reproduces the batched pass with readouts linear by default, for tied, pair and free "
        "edges (Part 8)",
    "test_choosing_the_ridges_on_one_gram_matrix_picks_what_full_passes_pick":
        "choosing the ridges from one Gram matrix picks what a full pass per ridge picks (Part 3)",
    "test_difference_edges_share_one_map_and_along_the_springs_send_half_the_sheaf_laplacian":
        "difference edges read P^b = −P^a whatever P^b holds, send ½ L_F y along the springs, and learn half a tied "
        "edge's numbers (Part 4)",
}


def tests_table() -> str:
    rows = ["| Test | What it pins down |", "| --- | --- |"]
    path = ROOT / "tests" / "test_pgraph.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            rows.append(f"| `{path.name}::{node.name}` | {TEST_NOTES.get(node.name, '')} |")
    return "\n".join(rows)


# ---------------------------------------------------------------------------------------------------- diagrams

def _canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")

    def box(x, y, bw, bh, text, fc="#F6F8FA", ec="#8C959F", size=9.6):
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.05,rounding_size=0.1", fc=fc, ec=ec,
                                    lw=1.3))
        ax.text(x + bw / 2, y + bh / 2, text, ha="center", va="center", fontsize=size)

    def arrow(p, q, text="", color="#57606A", dx=0.0, dy=0.1, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3, ls=ls,
                                     shrinkA=2, shrinkB=2))
        if text:
            ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=8.6,
                    color="#57606A")
    return fig, ax, box, arrow


LEARN, FIXED, STATE = ("#DDF4E4", C["in"]), ("#EAE6F8", "#6E56CF"), ("#F6F8FA", "#8C959F")


def fig_parts() -> str:
    fig, ax, box, arrow = _canvas(12, 4.3)
    ax.text(0.15, 4.05, "Part 1: tanks, the graph only in the readout", fontsize=11.5, fontweight="bold")
    box(0.2, 2.55, 1.6, 0.9, "body $u$'s\nreadings", *STATE)
    box(0.2, 0.65, 1.6, 0.9, "body $v$'s\nreadings", *STATE)
    box(2.3, 2.55, 1.5, 0.9, "tank $u$", *FIXED)
    box(2.3, 0.65, 1.5, 0.9, "tank $v$", *FIXED)
    box(4.3, 1.45, 1.4, 1.2, "lens\n$\\tilde{L}_{\\mathcal{F}}$\n(given)", *STATE)
    box(4.3, 0.1, 1.4, 0.95, "shared\nreadout", *LEARN)
    arrow((1.8, 3.0), (2.3, 3.0))
    arrow((1.8, 1.1), (2.3, 1.1))
    arrow((3.8, 2.9), (4.3, 2.3))
    arrow((3.8, 1.0), (4.3, 1.7))
    arrow((5.0, 1.45), (5.0, 1.05), "neighbours", dx=0.55, dy=-0.12)
    arrow((3.8, 0.8), (4.3, 0.55), "own tank", dx=-0.1, dy=-0.42)
    ax.plot([6.2, 6.2], [0.1, 4.1], color=C["off"], lw=1.5)
    ax.text(6.45, 4.05, "Part 2: every node a reservoir that predicts its own next state", fontsize=11.5,
            fontweight="bold")
    box(6.5, 2.55, 1.6, 0.9, "vertex $u$\nclamped to\nits sense", *STATE, size=9)
    box(6.5, 0.65, 1.6, 0.9, "vertex $v$\nclamped to\nits sense", *STATE, size=9)
    box(8.55, 1.5, 1.6, 1.1, "edge $u\\to v$\nreservoir +\nreadout", *FIXED, size=9)
    box(10.4, 0.65, 1.5, 0.9, "$v$'s reservoir\n+ readout", *FIXED, size=9)
    box(10.4, 2.75, 1.5, 0.8, "prediction\n$\\hat y_v(t{+}1)$", *STATE, size=9)
    arrow((8.1, 2.9), (8.6, 2.45), "$P^a$", color=C["in"], dx=-0.05)
    arrow((8.1, 1.15), (8.6, 1.6), "$P^b$", color=C["in"], dx=-0.05, dy=-0.32)
    arrow((10.15, 1.9), (10.55, 1.55), "$E$", color=C["in"], dx=0.05)
    arrow((8.1, 0.95), (10.4, 0.95), "own reading", dy=-0.32)
    arrow((11.15, 1.55), (11.15, 2.75))
    ax.text(6.5, 0.15, "green: learned · purple: fixed · grey: states", fontsize=9, color="#57606A")
    return png(fig)


def fig_tick() -> str:
    fig, ax, box, arrow = _canvas(12.7, 3.7)
    box(0.1, 1.15, 1.45, 1.0, "readings\n$y_a(t),\\,y_b(t)$", *STATE)
    box(1.95, 1.15, 1.6, 1.0, "project\n$s_j=P^a y_a+P^b y_b$", *LEARN, size=8.8)
    box(3.95, 1.15, 1.6, 1.0, "edge reservoir\n$c_j(t)$, ON/OFF\nboth sides", *FIXED, size=8.8)
    box(5.95, 1.15, 1.6, 1.0, "edge readout\n$\\hat s_j(t{+}1)$", *LEARN, size=8.8)
    box(7.95, 1.15, 1.55, 1.0, "embed, sum\n$m_b=\\sum_j E_j\\hat s_j$", *LEARN, size=8.8)
    box(9.9, 1.15, 1.25, 1.0, "vertex\nreservoir\n$c_b(t)$", *FIXED, size=8.8)
    box(11.4, 1.15, 1.05, 1.0, "readout\n$\\hat y_b(t{+}1)$", *LEARN, size=8.8)
    for x0, x1 in ((1.55, 1.95), (3.55, 3.95), (5.55, 5.95), (7.55, 7.95), (9.5, 9.9), (11.15, 11.4)):
        arrow((x0, 1.65), (x1, 1.65))
    ax.annotate("", xy=(10.5, 2.15), xytext=(0.85, 2.15), arrowprops=dict(arrowstyle="-|>", color="#57606A",
                connectionstyle="arc3,rad=-0.18", lw=1.2))
    ax.text(5.6, 3.22, "the vertex's own reading goes straight into its reservoir", ha="center", fontsize=9,
            color="#57606A")
    ax.text(6.5, 0.55, "error against the next reading $y_b(t{+}1)$ (the sense) → trains $P$ and $E$; each readout is "
            "solved on its own node's error", ha="center", fontsize=9.2, color=C["out"])
    ax.set_title("One tick, for one edge into vertex $b$: edges first, then vertices", fontsize=11.2, loc="left")
    return png(fig)


# ------------------------------------------------------------------------------------------------------ numbers

def numbers() -> dict:
    N = {}
    z = np.array([0.03, -0.02])
    pair = pg.onoff(torch.from_numpy(z), 0).numpy()
    N["z"], N["on"], N["off"] = bmat(z[:, None], 3), bmat(pair[:2, None], 3), bmat(pair[2:, None], 3)
    # a small tank: the current input, one decay, one ringing mode
    mus = (0j, np.exp(-1 / 2), np.exp(-1 / 8 + 1j * 2 * np.pi / 16))
    res = pg.LinearReservoir.tank(1, mus)
    N["W_small"], N["U_small"] = bmat(res.W, 4), bmat(res.U, 4)
    G = res.kernel(6)[:, :, 0]                        # (k, states)
    N["kernel"] = bmat(G.T, 3)
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 1))
    fast = pg.filt(torch.from_numpy(A.T[None, None]), pg.spectra([res], 200))[0, 0].numpy().T
    N["fft_gap"] = viz.fmt(np.abs(fast - res.run(A)).max(), 2)
    # the readout's data budget in G1
    tank = rs.Tank.with_ringing(7, [60.0, 50.0, 40.0], 32.0)
    states = 8 * (len(tank.mus) + int(tank.ringing.sum()) + 1)
    N["modes"] = len(tank.mus) + int(tank.ringing.sum()) + 1
    N["states"], N["features"] = states, 2 * states + 1
    N["rows_one"], N["rows_shared"] = 16 * 399, 6 * 16 * 399
    N["features_split"] = 2 * (states // 2) + 1          # a split copy: 4 channels, not 8
    N["readout_whole"], N["readout_split"] = 2 * N["features"], N["features_split"]
    N["ratio_one"] = viz.fmt(N["features"] / N["rows_one"], 2)
    N["ratio_shared"] = viz.fmt(N["features"] / N["rows_shared"], 2)
    # tied edges reading exact stretches send half the sheaf Laplacian
    rng = np.random.default_rng(2)
    P = sheaf.layout(5, rng, 2.0, 0.45)
    edges = sheaf.add_chords(P, sheaf.angular_ring(P), 1, rng)
    spec = pg.Spec.build(5, edges, "tied")
    nax = sheaf.axes(P, [tuple(e) for e in spec.ends])
    t = lambda x: torch.from_numpy(np.asarray(x, float))
    p = pg.Params(t(nax[:, None, :]), t(-nax[:, None, :]), t(np.zeros((spec.m, 0, 2))), t(np.zeros((spec.m, 0, 2))),
                  t(np.zeros((spec.m, 2, 1))), t(np.zeros((spec.m, 2, 1))))
    y = np.random.default_rng(3).normal(0, 0.1, size=(1, 5, 2, 1))
    M = pg.messages(spec, p, pg.edge_states(spec, p, t(y))).numpy()[0, :, :, 0]
    L = sheaf.sheaf_laplacian(P, [tuple(e) for e in spec.ends])
    half = 0.5 * (L @ y[0, :, :, 0].reshape(10)).reshape(5, 2)
    N["tied_m"], N["tied_L"] = bmat(M[0][:, None], 4), bmat(half[0][:, None], 4)
    N["tied_edges"] = len(spec.ends)
    N["tied_v0"] = sum(1 for e in spec.ends if 0 in e)
    # two hops: the same tied edges also read what their ends heard a tick earlier
    g = pg.Graph.make(spec, 5, 2, 3, rng, tank_mus=mus, split=True, hops=2, send="now")
    Y3 = np.random.default_rng(4).normal(0, 0.1, size=(1, 5, 2, 3))
    first, second = g.sent(p, g.edge_view(t(Y3), p), None)
    LY = (L @ Y3[0].reshape(10, 3)).reshape(5, 2, 3)
    LLY = (L @ LY.reshape(10, 3)).reshape(5, 2, 3)
    N["two_m2"], N["two_LL"] = bmat(second[0, 0, :, 2].numpy()[:, None], 4), bmat(0.25 * LLY[0, :, 1][:, None], 4)
    # linear first: one tank state's ReLU-pair features, and the same in the basis that leads with the linear part
    S = torch.tensor([0.3, -0.1], dtype=torch.float64).reshape(1, 1, 2, 1)    # S+ (to the ON half), S- (to the OFF)
    relu = pg.features(S)[0, 0, [0, 2, 1, 3], 0].numpy()        # relu(S+), relu(-S+), relu(S-), relu(-S-)
    first = pg.linear_first(S)[0, 0, [0, 2, 3, 4], 0].numpy()   # S+ - S-, S+ + S-, |S+|, |S-| (the constant left out)
    Mb = np.array([[1, -1, -1, 1], [1, -1, 1, -1], [1, 1, 0, 0], [0, 0, 1, 1]], float)
    assert np.allclose(Mb @ relu, first)
    N["lf_relu"], N["lf_first"], N["lf_det"] = bmat(relu[:, None], 2), bmat(first[:, None], 2), f"{np.linalg.det(Mb):.0f}"
    return N


# ------------------------------------------------------------------------------------------------------ content

def cells(N: dict, version: str, today: str) -> list:
    md = nbf.v4.new_markdown_cell
    out = []
    out.append(md(fill(r"""# The math of Part 2: the predictive graph, walked through with the code

*Part 2 of network-spectral-predictor · pendulums on springs · built <<today>> from the library at code version `<<version>>` by `tools/build_graph_walkthrough.py`*

> **This notebook runs no Python, and it is not a source of truth.** Every code block is copied verbatim from `src/nsp/pgraph.py` when the notebook is built, and every number in a worked example is computed by the library at that moment. The prose and the equations are hand-written: they explain the code, they do not define it. Where they disagree, the code and its tests win (listed at the end).

**Where it sits.** Part 1 (`00_math_walkthrough`) built the flat model as small linear maps copied over a graph, and then, in the R series, as one tank of memory per body with the graph living only in a shared readout. Part 2 rebuilds it: every vertex and every edge is a node with its own fixed reservoir and a readout that predicts the node's own next state, and the edges' predictions feed the vertices' memories. The world, the yardstick and the notebooks' format stay; the model changes.

| Part | Topic | Experiments |
| --- | --- | --- |
| 0 | The picture: Part 1 and Part 2 side by side | |
| 1 | A vertex is clamped to its sense; ON/OFF pairs | G1 |
| 2 | A reservoir is a fixed linear filter | G1 |
| 3 | Every node predicts its own next state: readouts in closed form | G1 |
| 4 | Edges: projections, the difference, products, and three ways to wire a pair | G1 |
| 5 | One tick, and why training sees whole runs at once; two hops | G1, G3 |
| 6 | Learning the edges: one energy, a closed-form start, then its gradient | G1 |
| 7 | Measuring: the same yardstick as Part 1, and what an edge is worth | G1 |
| 8 | Closing the loop: stepping, and sampling | G2 |""", today=today, version=version)))

    out.append(md(r"""## Notation

| Symbol | Meaning | In the code |
| --- | --- | --- |
| $n$; $v$, $a$, $b$ | bodies; a vertex; an edge's two ends (it writes $b$, and $a$ too if it writes both) | `n`; `Spec.ends` |
| $y_v(t)\in\mathbb R^{2}$ | vertex $v$'s reading: the body's two tilts, measured with noise | `Y[:, v, :, t]` |
| $j$; $m$ | an edge node; the number of edge nodes | rows of `Spec.ends`; `Spec.m` |
| $s_j(t)\in\mathbb R^{k}$ | edge $j$'s state: $r$ linear channels, then $r_b$ product channels | `edge_states` |
| $P^a_j, P^b_j\in\mathbb R^{r\times 2}$ | edge $j$'s projections of its two ends (rows unit-norm over both ends together) | `Params.Pa`, `Params.Pb` |
| $Q^a_j, Q^b_j$ | the bilinear edge's second projections, multiplied together | `Params.Qa`, `Params.Qb` |
| $E^b_j\in\mathbb R^{2\times k}$ | edge $j$'s embedding into vertex $b$ (and $E^a_j$ into $a$) | `Params.Eb`, `Params.Ea` |
| $c(t)$; $W$, $U$ | a reservoir's state; its fixed recurrence and input map | `LinearReservoir` |
| $\operatorname{onoff}(z)$ | $[\,\max(0,z);\ \max(0,-z)\,]$, coordinate by coordinate | `onoff` |
| $f(t)$ | what a readout sees: $[\operatorname{onoff}(c(t));\,1]$ | `features` |
| $R$ | a readout, solved in closed form | `ridge` |
| $\hat s_j(t{+}1)$, $\hat y_v(t{+}1)$ | each node's prediction of its own next state | `Graph.forward` |
| $m_v(t)$ | the message into vertex $v$: its edges' embedded predictions, summed | `messages` |
| $J$ | the vertices' energy: squared error against the next reading | `energy` |
| $\mu$ | a tank mode: 0 holds the current input, real decays, complex rings | `LinearReservoir.tank` |"""))

    out.append(md(r"""## 0 · The picture

*In one sentence:* Part 1 kept one memory per body and let a learned readout look across the graph; Part 2 makes the graph itself out of predictors, so that a neighbour's influence arrives as a prediction and is remembered by the body that receives it.

![Part 1 and Part 2](attachment:parts.png)

Three things are the same: the world (spherical pendulums on springs that pull along their axes, only the tilts measured, with rate jolts and sense noise), the yardstick (the exact Kalman filter, scored against the clean next tilt), and the data (G1 runs on R1's layouts and runs, the same named random streams). What changes is where the graph lives and what is learned:

| | Part 1 (R series) | Part 2 (G series) |
| --- | --- | --- |
| A body's memory | its tank, fed its own readings | its reservoir, fed its own readings **and its edges' predictions** |
| An edge | a fixed lens: the sheaf's restriction maps, given | a node: learned projections, its own reservoir and readout, a learned embedding |
| What predicts | one readout over the own tank and the lensed neighbours | every node, its own next state |
| Learned | the readout (least squares) | readouts (closed form, each on its own error); projections and embeddings (gradient of the vertices' error) |"""))
    out[-1]["attachments"] = {"parts.png": {"image/png": fig_parts()}}

    out.append(md(fill(r"""## 1 · A vertex is clamped to its sense; ON/OFF pairs

*In one sentence:* a vertex's coordinates are its body's reading, and every quantity passes through a ReLU as an ON/OFF pair, which loses nothing.

**Clamped.** Vertex $v$ does not estimate its state from scratch: its coordinates *are* the reading $y_v(t)$, two tilts in the world's frame. That is the predictive-coding anchor in its simplest form, a node pinned to a sense. The vertex's job is to predict its own next state, $\hat y_v(t+1)$, and the error against the actual next reading is what everything learns from.

**ON/OFF pairs.** A ReLU passes only positive values, and a tilt has a sign, so every coordinate is carried by two non-negative channels, as on and off cells carry contrast in the retina:

$$\operatorname{onoff}(z)=\begin{bmatrix}\underbrace{\max(0,\,z)}_{\text{ON}}\\[2pt] \underbrace{\max(0,\,-z)}_{\text{OFF}}\end{bmatrix},\qquad z=\text{ON}-\text{OFF}$$

so nothing is lost, and a linear world stays exactly reachable: any linear map of $z$ is a linear map of the pair. With thresholds at zero the pair is scale-free, $\operatorname{onoff}(cz)=c\,\operatorname{onoff}(z)$ for $c>0$; bending, when the world needs it, comes from nonzero thresholds (not used in G1, a linear world). Every reservoir in Part 2 is sandwiched between two such pairs: one on its input, one on its states.

**Worked example.** $z=<<z>>$ gives ON $=<<on>>$ and OFF $=<<off>>$; ON − OFF returns $z$.

""", **N) + code("pgraph", "onoff", "features")))

    out.append(md(fill(r"""## 2 · A reservoir is a fixed linear filter

*In one sentence:* a reservoir is a fixed recurrence, so its state is a fixed filter of everything it has been fed, and the whole run can be filtered at once.

$$\underbrace{c(t)}_{N\text{ states}}=\underbrace{W}_{N\times N,\ \text{fixed}}\,c(t-1)+\underbrace{U}_{N\times c,\ \text{fixed}}\,a(t)\quad\Longrightarrow\quad c(t)=\sum_{k\ge 0}\underbrace{W^kU}_{\text{impulse response }G_k}\,a(t-k)$$

with $a(t)$ the input (an ON/OFF pair of whatever feeds the node). Nothing inside is learned and nothing inside bends: the ReLUs sit outside, on the input and on the states. So during training, when every input is known in advance (the readings are clamped, and the edges' predictions are computed from them), each reservoir is a convolution, done for every node and every run at once with FFTs. Padding the run to twice its length turns the FFT's circular convolution into a causal one.

**Three kinds.**
- *Designed (tank):* Part 1's tank, channel by channel: one mode $\mu$ per decay ($\mu=e^{-1/\tau}$), one $2\times2$ rotation-decay block per ringing mode, and a mode at $\mu=0$ that holds the current input. G1's default: the same tank R1w used, its ringing tuned to the training runs' band.
- *Leaky random:* the standard echo-state form for slow signals, $W=(1-\lambda)I+\lambda W_0$ with $W_0$ dense, Gaussian, at spectral radius 1 and $\lambda$ the leak; its eigenvalues fill a disc of radius $\lambda$ around $1-\lambda$. Plus two input taps, $a(t)$ and $a(t-1)$, because random slow modes cannot form the sharp short filters a one-step prediction needs.
- *Plain random:* dense $W$ at a chosen spectral radius (tried, and dropped; see G1).

**Worked example.** A tank on one channel with three modes: the current input ($\mu=0$), one decay ($\mu=e^{-1/2}$), and one ringing mode ($\mu=e^{-1/8}e^{i2\pi/16}$, a rotation-decay block):

$$W=<<W_small>>,\qquad U=<<U_small>>$$

Its impulse response, one column per lag $k=0,\dots,5$ (rows: the four states):

$$\big[G_0\ \cdots\ G_5\big]=<<kernel>>$$

The first state is the input itself and then nothing; the second fades by $e^{-1/2}$ a step; the last two turn and fade. On 200 random inputs the FFT filter and the step-by-step recurrence differ by at most <<fft_gap>>.

""", **N) + code("pgraph", "LinearReservoir", "filt", "tank_spectra")))

    out.append(md(fill(r"""## 3 · Every node predicts its own next state

*In one sentence:* each node's readout is the least-squares map from what its reservoir holds to its own next state, solved exactly, and one readout can serve a whole family of identical nodes.

For a vertex the target is its next reading; for an edge, its next state:

$$\underbrace{\hat y_v(t+1)=R_v^{\top}f_v(t)}_{\text{vertex}},\qquad\underbrace{\hat s_j(t+1)=R_j^{\top}f_j(t)}_{\text{edge}},\qquad R=\arg\min_R\ \sum_t\big\|\text{target}(t+1)-R^{\top}f(t)\big\|^2+\lambda'\,\|R\|^2$$

with $\lambda'$ a small ridge, chosen on held-out training runs (random reservoirs give nearly collinear features, and too small a ridge lets a readout fit the noise). Solving exactly is the delta rule, $\Delta R\propto f\,e^{\top}$ with $e$ the node's error, run to convergence: a rule each synapse could apply from what it sees.

**One readout per family.** In G1 every vertex has a copy of the same reservoir, and every edge a copy of another, so one readout can serve all vertices and one all edges, fitted on all their rows: the same synapses repeated, copies of one column. The reason is data. A vertex's readout in G1 sees <<features>> features (8 input channels × <<modes>> tank states, through the ON/OFF pair, plus a constant). Fitted per vertex on <<rows_one>> rows, that is <<ratio_one>> features per row, and the fit's own noise costs about +20% error variance over the Kalman filter (Part 1's per-body readouts paid the same, 17 to 24%). Shared, it sees <<rows_shared>> rows (<<ratio_shared>> features per row). A per-node variant is kept in G1 to measure the price.

**Split vertices.** A vertex's two tilt directions can be copies of one column too: copy $(v,i)$ reads direction $i$ of its reading and of its message, $[\,y_{v,i};\ m_{v,i}\,]$, predicts $y_{v,i}(t+1)$, and one readout serves every direction of every vertex. In the world's frame a pendulum is the same in every direction, so its own dynamics need nothing across directions; what couples them (a spring pulls along its own axis) arrives in the message, through the embedding the edge learns. The vertex readout shrinks from <<readout_whole>> numbers (<<features>> features for each of 2 outputs) to <<readout_split>>, and fits twice the rows. Part 1's readout was the same idea without the ReLU pairs: one weight per tank feature for both directions. G1s measures what the readout's size costs with perfect edges, and G1b runs G1's graphs split.

**Linear unless the world bends.** The ReLU pairs let a readout bend, but in a linear world bending only fits noise: perfect edges in G3's design pay for their pairs (G3d). So a readout can be made linear by default. A tank fed an ON/OFF pair holds two responses per state, $S^+$ to the ON half of its input and $S^-$ to the OFF half; the tank is linear and ON − OFF gives the input back, so $S^+-S^-$ is the tank's response to the input itself. Per state, the four features are rewritten in a basis that puts that first:

$$\underbrace{\begin{bmatrix}S^+-S^-\\ S^++S^-\\ |S^+|\\ |S^-|\end{bmatrix}}_{\text{linear first}}=\underbrace{\begin{bmatrix}1&-1&-1&1\\1&-1&1&-1\\1&1&0&0\\0&0&1&1\end{bmatrix}}_{M,\ \det M=<<lf_det>>}\ \underbrace{\begin{bmatrix}\operatorname{relu}(S^+)\\ \operatorname{relu}(-S^+)\\ \operatorname{relu}(S^-)\\ \operatorname{relu}(-S^-)\end{bmatrix}}_{\text{the ReLU pairs' features}}$$

$M$ is invertible, so the readout can express exactly what it could before; only the price changes. The first block (with the constant) takes the ridge $\lambda$, the rest its own ridge $\mu$, both times the first block's mean power $p$:

$$R=\arg\min_R\ \sum_t\Big\|\text{target}(t+1)-\underbrace{R_{\text{lin}}^{\top}f_{\text{lin}}(t)}_{\text{linear in the input}}-\underbrace{R_{\text{bend}}^{\top}f_{\text{bend}}(t)}_{\text{the rest}}\Big\|^2+\lambda p\,\|R_{\text{lin}}\|^2+\mu p\,\|R_{\text{bend}}\|^2$$

$\mu$ is chosen with $\lambda$ on the held-out training runs, from $10^{-8}$ to $1$ and $\infty$, where the readout is linear: the data decide whether the world bends. One Gram matrix serves every pair tried. *Worked example:* one state with $S^+=0.3$ and $S^-=-0.1$,

$$\underbrace{<<lf_relu>>}_{\text{the ReLU pairs' features}}\ \xrightarrow{\ M\ }\ \underbrace{<<lf_first>>}_{\text{linear first}}$$

and the first entry, $0.4=S^+-S^-$, is all a linear readout sees of it.

""", **N) + code("pgraph", "ridge", "linear_first", "solve", "select_ridge", "Graph.vertex_view")))

    out.append(md(fill(r"""## 4 · Edges: projections, the difference, products, and four ways to wire a pair

*In one sentence:* an edge reads both of its ends through low-rank projections, predicts that reading's next value, and writes its prediction into the vertex (or vertices) it serves.

$$\underbrace{s_j(t)}_{r\text{ (+ }r_b)}=\underbrace{P^a_j\,y_a(t)+P^b_j\,y_b(t)}_{\text{linear channels}}\quad\Big[\ ;\ \underbrace{\big(Q^a_j\,y_a(t)\big)\odot\big(Q^b_j\,y_b(t)\big)}_{\text{product channels (bilinear)}}\Big],\qquad m_b(t)=\sum_{j\text{ writing }b}E^b_j\,\hat s_j(t+1)$$

**The difference.** A spring pulls along its axis $n$ in proportion to the stretch $n^{\top}(y_a-y_b)$, so the edge that serves it is $P^a=n^{\top}/\sqrt2$, $P^b=-n^{\top}/\sqrt2$: it reads the difference across the spring. That matters more than it looks. With one readout shared by every vertex, a vertex cannot apply its own springs' axes to its own reading (the readout is the same for every body), so the self part of each spring's pull, $-n\,n^{\top}y_b$, has to arrive through the edge. An edge that reads only its source cannot deliver it.

**Products.** Koopman's lift of a subsystem driven by its neighbours is bilinear: the neighbour's push multiplies functions of the vertex's own state. The bilinear edge offers that directly, a product of a projection of each end; the lifted edge offers only what its reservoir's ReLUs can build. In a linear world the products have nothing to add.

**Four ways to wire a pair** $\{u,v\}$:

| Configuration | Nodes per pair | Writes | Embedding |
| --- | --- | --- | --- |
| free | two: $u\to v$ and $v\to u$, each with its own maps | its target only | learned |
| pair | one, reading both ends | both ends | one learned embedding per end |
| tied | one, reading both ends | both ends | each end's projection transposed: $E^a=(P^a)^{\top}$, $E^b=(P^b)^{\top}$ |
| difference | one, reading both ends with one map, $P^b=-P^a$ | both ends | as tied |

Tied is the sheaf: an edge that reads $\delta y$ along its stalk and writes back with the transpose sends $\delta^{\top}\delta\,y=L_{\mathcal F}\,y$, the sheaf Laplacian's pull. For a chain 1–2–3 (springs $a$ = 1–2 and $b$ = 2–3), one round of tied messages is

$$\begin{bmatrix}m_1\\m_2\\m_3\end{bmatrix}=\frac12\underbrace{\begin{bmatrix}F_{1a}^{\top}F_{1a} & -F_{1a}^{\top}F_{2a} & 0\\ -F_{2a}^{\top}F_{1a} & F_{2a}^{\top}F_{2a}+F_{2b}^{\top}F_{2b} & -F_{2b}^{\top}F_{3b}\\ 0 & -F_{3b}^{\top}F_{2b} & F_{3b}^{\top}F_{3b}\end{bmatrix}}_{L_{\mathcal F}\text{: symmetric, the same map out and back}}\begin{bmatrix}y_1\\y_2\\y_3\end{bmatrix}$$

with $F_{1a}$ spring $a$'s restriction map at vertex 1 (here $n_a^{\top}$). Free and pair edges replace each block with learned ones: the same sparsity (the graph), none of the symmetry.

**Two symmetries.** Tied edges keep one: the matrix is symmetric, the coupling reciprocal, as a conservative force is (the work around any loop is zero). A spring has a second: it pulls on the difference of its ends only, so shifting both ends together stretches nothing, and its pushes on its two ends cancel (action and reaction). That needs both ends to share one restriction map, $F_{1a}=F_{2a}$; tied edges learn $P^a$ and $P^b$ apart and can lose it. Difference edges keep it by construction, with half a tied edge's numbers.

**Worked example.** <<tied_edges>> tied edges on 5 bodies, each reading its spring's exact stretch and passing it on as its prediction. Vertex 0 has <<tied_v0>> springs; its message is $<<tied_m>>$, and half the sheaf Laplacian of the readings at vertex 0 is $<<tied_L>>$.

""", **N) + code("pgraph", "Spec", "projections", "edge_states", "embeddings", "messages")))

    out.append(md(fill(r"""## 5 · One tick, and why training sees whole runs at once

*In one sentence:* edges first, then vertices, all in one tick; and because the senses are clamped, every reservoir's input is known for the whole run, so a whole run is one pass.

![one tick](attachment:tick.png)

In order, for every edge $j$ (ends $a$, $b$) and every vertex $v$:

$$\begin{aligned}
s_j(t)&=P^a_jy_a(t)+P^b_jy_b(t) &&\text{project (learned)}\\
c_j(t)&=W_e\,c_j(t-1)+U_e\operatorname{onoff}\big(s_j(t)\big) &&\text{edge reservoir (fixed)}\\
\hat s_j(t+1)&=R_e^{\top}\big[\operatorname{onoff}(c_j(t));1\big] &&\text{edge readout: its own next state}\\
m_v(t)&=\textstyle\sum_{j\text{ writing }v}E^v_j\,\hat s_j(t+1) &&\text{embed and sum (forces add)}\\
c_v(t)&=W_v\,c_v(t-1)+U_v\operatorname{onoff}\big([y_v(t);\,m_v(t)]\big) &&\text{vertex reservoir (fixed)}\\
\hat y_v(t+1)&=R_v^{\top}\big[\operatorname{onoff}(c_v(t));1\big] &&\text{vertex readout: its own next reading}
\end{aligned}$$

A signal crosses one edge per tick, as the springs act within a tick. Everything uses information up to $t$ only. The graph *writes* into the vertices' memory (the edges' predictions perturb their reservoirs), which is the loop Part 1 lacked; but while the senses are clamped the loop is open (edges read readings, not the vertices' predictions), so each reservoir is a convolution of known inputs, and `Graph.forward` filters every node of every run in one pass. Closing the loop needs one tick at a time (Part 8).

**Reach.** The open loop has a price: an edge reads its ends' readings, so a vertex hears its neighbours and never their neighbours. The graph reaches one hop, where Part 1's best readout looked two hops out. If edges also read their ends' memories (which hold those ends' own messages), a second hop would arrive a tick later, a third two ticks later. G1s measures what each hop is worth with perfect edges, on time and a tick late.

**Two hops, and what an edge sends** (`hops=2`, `send`; G3). An edge can also read, through the same projections, the messages its two ends heard a tick earlier from their own springs, and it can pass on its current state, its prediction, or both:

$$\underbrace{s^{(1)}_j(t)=P^a_jy_a(t)+P^b_jy_b(t)}_{\text{first hop}},\qquad \underbrace{n_v(t)=\sum_{j\text{ writing }v}E_j\,s^{(1)}_j(t)}_{\text{what }v\text{ hears now}},\qquad \underbrace{s^{(2)}_j(t)=P^a_j\,n_a(t-1)+P^b_j\,n_b(t-1)}_{\text{second hop, a tick late}}$$

The edge's reservoir reads both hops, and the vertex receives, for each hop, $E_js_j(t)$ (`now`), $E_j\hat s_j(t+1)$ (`next`), or both. For tied edges along the springs' axes the second hop is $\tfrac14L_{\mathcal F}^2\,y(t-1)$: the pull on the pull, a tick late. Nothing new is learned, and every input is still known for the whole run, so training still filters whole runs at once (two passes: the first hop's messages, then the second hop).

**Worked example.** The tied edges above, at tick 2, vertex 0: the second hop sends $<<two_m2>>$, and a quarter of $L_{\mathcal F}^2y$ at tick 1 is $<<two_LL>>$.

""", **N) + code("pgraph", "Graph.forward", "Graph.edge_view", "Graph.sent", "energy")))
    out[-1]["attachments"] = {"tick.png": {"image/png": fig_tick()}}

    out.append(md(r"""## 6 · Learning the edges: one energy, a closed-form start, then its gradient

*In one sentence:* the only thing that trains the edges is how well the vertices predict their senses; a closed-form fit points each edge the way the first gradient steps would, and the gradient then sharpens it.

**One energy.** The vertices' error against their next readings, on training runs held out from the readouts' fit:

$$J=\frac1{|\mathcal T|}\sum_{t\in\mathcal T}\sum_v\big\|y_v(t+1)-\hat y_v(t+1)\big\|^2$$

The edges' own prediction errors never train their projections: a node that sets its own target could shrink it to zero and predict that perfectly. The senses anchor everything through the vertices.

**Its gradient is a lagged, conditional covariance.** Write the edge's total map into $b$ as $B=E^bP^a$ (rank $r$). For a linear predictor, $\partial J/\partial B\propto-\,\mathbb E\big[e_b(t+1)\,y_a(t)^{\top}\big]$: the covariance between what happens at the source and what the target gets wrong, conditioned on everything the target already predicts. That is Granger's question, and it vanishes once the source has nothing left to tell.

**A closed-form start.** Pairwise covariances are confounded: every body is coupled to every other through the springs, so the covariance of a target's error with one source mixes all its springs' axes (G1's diagnostics found edges started that way point at random). Fitting all of a target's sources at once, beside its own memory, conditions each on the rest:

$$y_b(t+1)\approx R^{\top}f_b(t)+\sum_{a}\underbrace{M_{ba}}_{2\times2}\big(y_a(t)-y_b(t)\big)$$

one least-squares problem over every vertex, with $R$ the shared vertex readout. Each edge then takes its block's top singular pair: the right vector $v$ as its axis ($P^a=v/\sqrt2$, $P^b=-v/\sqrt2$, the difference), the left vector $u$, scaled by the block's strength, as its embedding.

**Then the gradient.** Adam on $P$ and $E$, with every readout re-solved inside each step (so the gradient flows through the readouts' solution), for a few dozen steps. G1 measures what each stage gives; in its diagnostics the start found the spring axes to about 0.3°, and the gradient brought them to below 0.1°. That precision matters: rotating each edge's projections by a quarter of a degree doubles the excess error over the Kalman filter.

""" + code("pgraph", "granger_init", "train")))

    out.append(md(r"""## 7 · Measuring: the same yardstick as Part 1, and what an edge is worth

*In one sentence:* the score is Part 1's, error variance on the clean next tilt over the exact Kalman filter's; an edge's worth is how much the vertices' error rises when it alone is cut.

**The yardstick.** For any predictor built from readings up to $t$, the measured next reading is the clean tilt plus noise nothing in the past can predict, so the clean part is the part a predictor controls:

$$\mathbb E\,\|y(t+1)-\hat y(t+1)\|^2=\underbrace{\mathbb E\,\|q(t+1)-\hat y(t+1)\|^2}_{\text{scored, over the exact filter's}}+\underbrace{2n\,\sigma^2}_{\text{the next reading's noise}}$$

**An edge's worth, as Granger measures it.** Cut edge $j$ (silence its message), re-solve every readout without it, and measure the vertices' held-out energy again. The rise is the conditional, energy-scale version of Granger causality: what the edge's source adds to its target given everything else. With every pair wired, the springs should be worth far more than the rest.

**How far an edge points from its spring.** The angle between each learned map ($P^a$, $P^b$, $E$) and the spring's axis.

""" + code("pgraph", "edge_importance", "axis_alignment", "axis_errors")))

    out.append(md(r"""## 8 · Closing the loop: stepping, and sampling

*In one sentence:* run the same graph one tick at a time and feed it its own predictions plus noise, and it becomes a generator whose runs can be compared with the world's.

`Stepper` freezes the readouts from a teacher-forced pass and runs the tick of Part 5 one step at a time. Fed the real readings it reproduces `Graph.forward` exactly (tested); fed its own predictions it runs on its own:

$$\underbrace{y^{\text{gen}}(t+1)=\hat y(t+1)+\varepsilon(t+1),\qquad\varepsilon\sim\mathcal N(0,\Sigma)}_{\text{noise at the senses}}$$

or

$$\underbrace{c_v(t)\ \leftarrow\ c_v(t)+\xi_v(t),\qquad y^{\text{gen}}(t+1)=\hat y(t+1)+\varepsilon_\sigma(t+1),\qquad\varepsilon_\sigma\sim\mathcal N(0,\sigma^2I)}_{\text{noise in the reservoirs; the senses keep only their own noise}}$$

with $\Sigma$ the model's own one-step error covariance on the training runs (all tilts jointly) and $\sigma$ the senses' noise. Noise at the senses is the textbook sampler: the prediction is the conditional mean, the error its spread, and a predictor plus its innovations regenerates the process (for the exact filter, exactly). Noise in the reservoirs is the sampler your design asks for: each reservoir stands in for what cannot be measured, so its own fluctuations, carried through the readout, should reproduce what the world adds beyond the senses' own noise. The senses keep that noise because it is the readings' whole spectrum above about 0.05 cycles per tick (it is white, and the swings' power falls below it there), so without it no sampler could look like the readings, whatever its dynamics. The reservoirs' noise $\xi$ is scaled so that, teacher-forced, it adds $\operatorname{tr}\Sigma/2n-\sigma^2$ of variance per tilt to the predictions: the rest of the spread.

G2 compares both with the world's own dynamics sampled from the exact filter's state (the best possible sampler): one step ahead as a distribution (the next reading's negative log-likelihood against the Kalman filter's predictive distribution, and the coverage of 90% intervals), and running free (variance, spectrum, and how strongly each spring's two ends move together).

""" + code("pgraph", "Stepper")))

    out.append(md("## Tests\n\nEach test pins down one claim above (`tests/test_pgraph.py`):\n\n" + tests_table()))
    return out


def build(html: bool = False) -> Path:
    version = git_version(ROOT)
    today = dt.date.today().isoformat()
    nb = nbf.v4.new_notebook()
    nb.cells = cells(numbers(), version, today)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    OUT.mkdir(exist_ok=True)
    path = OUT / "01_predictive_graph_walkthrough.ipynb"
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))
    if html:
        export_html(path, OUT / "html")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", action="store_true")
    build(ap.parse_args().html)
