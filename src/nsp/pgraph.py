"""The predictive graph (Part 2): reservoir nodes on a graph, every node predicting its own next state.

The picture. Each body is a vertex clamped to its sense: its coordinates are the body's reading y_v (two tilts). Each
edge is a smaller node that reads both of its ends through learned low-rank projections. Every node, vertex or edge,
owns a fixed random reservoir, sandwiched between ON/OFF ReLU pairs, and a readout that predicts the node's own next
state. An edge's prediction is embedded into its target vertex and summed with the others; the sum perturbs the
vertex's reservoir, so the graph feeds the memory.

One tick, for an edge j with ends a and b (edges first, then vertices):

    s_j(t)     = P^a_j y_a(t) + P^b_j y_b(t)                [ (Q^a_j y_a(t)) * (Q^b_j y_b(t)) appended if bilinear ]
    c_j(t)     = W_j c_j(t-1) + U_j onoff(s_j(t))            edge reservoir, fixed
    s^_j(t+1)  = R_j [onoff(c_j(t)); 1]                      edge readout: its own next state
    m_v(t)     = sum over the edges j that write v of E^v_j s^_j(t+1)
    c_v(t)     = W_v c_v(t-1) + U_v onoff([y_v(t); m_v(t)])  vertex reservoir, fixed
    y^_v(t+1)  = R_v [onoff(c_v(t)); 1]                      vertex readout: its own next reading

with onoff(z) = [relu(z); relu(-z)], an ON/OFF pair per coordinate. The pair loses nothing (z is the ON part minus the
OFF part), so a linear world stays reachable; thresholds come with the large swings.

What is learned, and from what:
  readouts R      solved in closed form on each node's own prediction energy (the delta rule, run to convergence)
  projections P   by gradient of the vertices' energy: the error against the clamped senses, on held-out runs
  embeddings E    the same
  reservoirs W, U fixed
The edges' own energy never trains P: a node that sets its own target could shrink it to zero and predict that
perfectly. The senses anchor everything through the vertices.

Because each reservoir is linear inside and its inputs come from the clamped senses (teacher forcing), it is a fixed
linear filter of its inputs, c(t) = sum_k W^k U a(t - k). Training computes every filter at once with FFTs.
`Stepper` runs the same model one tick at a time, which closing the loop (generating, sampling) needs.

Reservoirs come in three kinds: designed tanks (Part 1's decays and tuned ringing, per channel), leaky random
(dense, the standard echo-state form for slow signals) and plain random. With `share`, every vertex gets a copy of
one reservoir and every edge a copy of another, and one readout serves each family (copies of one column): the same
synapses repeated, so each readout learns from every node's rows. Without it, every node has its own.

Edge configurations:
  free    one node per direction u -> v: reads both ends, writes v only
  pair    one node per pair {u, v}: reads both ends, writes both, with one embedding per end
  tied    as pair, but each embedding is that end's projection transposed: the sheaf's return path
Edge types: lifted (a linear projection, r numbers) or bilinear (that, plus the product of two more projections).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.linalg import block_diag

torch.set_default_dtype(torch.float64)


# --------------------------------------------------------------------------------------------------- reservoirs

@dataclass
class LinearReservoir:
    """A fixed linear recurrence c(t) = W c(t-1) + U a(t): N units driven by c input channels."""

    W: np.ndarray
    U: np.ndarray

    @staticmethod
    def random(units: int, channels: int, radius: float, rng) -> "LinearReservoir":
        """Dense Gaussian W rescaled to the given spectral radius; Gaussian U with unit gain per unit."""
        W = rng.normal(0.0, 1.0, (units, units))
        W *= radius / np.abs(np.linalg.eigvals(W)).max()
        return LinearReservoir(W, rng.normal(0.0, 1.0 / np.sqrt(channels), (units, channels)))

    @staticmethod
    def leaky(units: int, channels: int, leak: float, rng) -> "LinearReservoir":
        """A leaky dense random reservoir, the standard echo-state form for slow signals: every unit keeps 1 - leak of
        its state and takes leak of a dense random mix, W = (1 - leak) I + leak W0 with W0 at spectral radius 1. Its
        eigenvalues fill a disc of radius `leak` around 1 - leak: slow modes at low frequencies."""
        W0 = rng.normal(0.0, 1.0, (units, units))
        W0 /= np.abs(np.linalg.eigvals(W0)).max()
        U = leak * rng.normal(0.0, 1.0 / np.sqrt(channels), (units, channels))
        return LinearReservoir((1.0 - leak) * np.eye(units) + leak * W0, U)

    @staticmethod
    def tank(channels: int, mus) -> "LinearReservoir":
        """Designed instead of random: on every channel separately, one mode per mu. mu = 0 holds the current input,
        a real mu is a decay, a complex mu rings (a 2 x 2 rotation-decay block); each mode's input gain is 1 - |mu|."""
        blocks, gains = [], []
        for mu in mus:
            mu = complex(mu)
            if abs(mu.imag) > 0:
                blocks.append(np.array([[mu.real, -mu.imag], [mu.imag, mu.real]]))
                gains.append([1.0 - abs(mu), 0.0])
            else:
                blocks.append(np.array([[mu.real]]))
                gains.append([1.0 - abs(mu.real)])
        Wc, uc = block_diag(*blocks), np.concatenate(gains)
        return LinearReservoir(np.kron(np.eye(channels), Wc), np.kron(np.eye(channels), uc[:, None]))

    @staticmethod
    def taps(channels: int, count: int = 2) -> "LinearReservoir":
        """A shift register: the last `count` inputs on every channel, a(t), a(t-1), ... (modes at mu = 0). Echo-state
        readouts conventionally see the current input; random modes alone cannot form sharp short filters."""
        W = np.kron(np.eye(count, k=-1), np.eye(channels))
        U = np.zeros((count * channels, channels))
        U[:channels] = np.eye(channels)
        return LinearReservoir(W, U)

    @staticmethod
    def join(*parts: "LinearReservoir") -> "LinearReservoir":
        """Side by side: block-diagonal W, stacked U (every part reads the same inputs)."""
        return LinearReservoir(block_diag(*[p.W for p in parts]), np.vstack([p.U for p in parts]))

    @property
    def units(self) -> int:
        return self.W.shape[0]

    def kernel(self, T: int) -> np.ndarray:
        """Impulse response G_k = W^k U for k = 0 .. T-1, shape (T, N, c)."""
        G = np.empty((T,) + self.U.shape)
        G[0] = self.U
        for k in range(1, T):
            G[k] = self.W @ G[k - 1]
        return G

    def run(self, A: np.ndarray) -> np.ndarray:
        """The recurrence itself, one step at a time: inputs (T, c) -> states (T, N). The reference for `filt`."""
        c = np.zeros(self.units)
        out = np.empty((len(A), self.units))
        for t, a in enumerate(A):
            c = self.W @ c + self.U @ a
            out[t] = c
        return out


def spectra(reservoirs: list[LinearReservoir], T: int) -> torch.Tensor:
    """Every reservoir's kernel, Fourier-transformed for causal filtering over T steps: (nodes, N, c, T + 1)."""
    return torch.from_numpy(np.stack([np.fft.rfft(r.kernel(T).transpose(1, 2, 0), n=2 * T) for r in reservoirs]))


def tank_spectra(mus, count: int, T: int) -> torch.Tensor:
    """A tank's kernel on one channel, Fourier-transformed, for `count` nodes: (count, modes, T + 1). A tank never
    mixes its channels, so it filters each channel with the same modes (`filt` then works channel by channel)."""
    one = np.fft.rfft(LinearReservoir.tank(1, mus).kernel(T)[:, :, 0].T, n=2 * T)
    return torch.from_numpy(np.repeat(one[None], count, axis=0))


def filt(A: torch.Tensor, Ghat: torch.Tensor) -> torch.Tensor:
    """Run every node's reservoir over its whole input at once. A (B, nodes, c, T) -> states (B, nodes, N, T), with
    out[..., t] = sum_k W^k U A[..., t - k]: zero padding to 2T makes the FFT's circular convolution causal.
    A tank kernel (nodes, modes, T + 1) filters each channel alone: N = c x modes, channel by channel."""
    B, m, c, T = A.shape
    Ahat = torch.fft.rfft(A, n=2 * T)
    if Ghat.dim() == 3:
        out = torch.einsum("mnf,bmcf->bmcnf", Ghat, Ahat).reshape(B, m, c * Ghat.shape[1], -1)
    else:
        out = torch.einsum("mncf,bmcf->bmnf", Ghat, Ahat)
    return torch.fft.irfft(out, n=2 * T)[..., :T].contiguous()    # a copy, so the padded half can be freed


def onoff(z: torch.Tensor, dim: int) -> torch.Tensor:
    """An ON/OFF pair of ReLUs per coordinate: [relu(z); relu(-z)]. ON minus OFF gives z back."""
    return torch.cat([torch.relu(z), torch.relu(-z)], dim=dim)


def features(states: torch.Tensor) -> torch.Tensor:
    """What a readout sees: the reservoir's states through an ON/OFF pair, plus a constant. (B, m, N, T) -> 2N + 1."""
    ones = torch.ones(states.shape[:2] + (1,) + states.shape[3:], dtype=states.dtype)
    return torch.cat([torch.relu(states), torch.relu(-states), ones], 2)     # onoff(states, 2), then 1: one copy


def linear_first(states: torch.Tensor) -> torch.Tensor:
    """The features of `features`, in a basis that puts the linear part first, for a tank fed an ON/OFF pair.
    `filt` lays a tank's states out channel by channel, so its states are [S+; S-]: its response to the ON half of its
    input and to the OFF half. Then

        [S+ - S-, 1 | S+ + S-, |S+|, |S-|]

    S+ - S- is the tank's response to the signed input itself (the tank is linear and ON minus OFF gives the input
    back), so a readout of the first block alone is linear in the input; the second block adds what the ReLU pairs
    add. Per state, the four spans relu(S+), relu(-S+), relu(S-), relu(-S-), the same as `features`.
    (B, m, N, T) -> 2N + 1, the linear block (N / 2 + 1) first."""
    h = states.shape[2] // 2
    on, off = states[:, :, :h], states[:, :, h:]
    ones = torch.ones(states.shape[:2] + (1,) + states.shape[3:], dtype=states.dtype)
    return torch.cat([on - off, ones, on + off, on.abs(), off.abs()], 2)


def gram(F: torch.Tensor, Y: torch.Tensor, shared: bool = False):
    """The normal equations' two sides: F F^T (m, f, f) and F Y^T (m, f, k), summed over nodes if `shared`."""
    G = torch.einsum("bmit,bmjt->mij", F, F)
    C = torch.einsum("bmit,bmkt->mik", F, Y)
    if shared:
        G, C = G.sum(0, keepdim=True), C.sum(0, keepdim=True)
    return G, C


def solve(G: torch.Tensor, C: torch.Tensor, lam: float, mu: float | None = None, linear: int | None = None):
    """`ridge` from its normal equations (`gram`), so one Gram matrix serves every ridge tried."""
    if mu is not None and math.isinf(mu):
        R = solve(G[:, :linear, :linear], C[:, :linear], lam)
        return torch.cat([R, torch.zeros(R.shape[0], G.shape[-1] - linear, R.shape[2], dtype=R.dtype)], 1)
    if mu is None:
        scale = G.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
        return torch.linalg.solve(G + lam * scale * torch.eye(G.shape[-1]), C)
    scale = G[:, :linear, :linear].diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
    pen = torch.cat([torch.full((linear,), lam), torch.full((G.shape[-1] - linear,), mu)]).to(G.dtype)
    return torch.linalg.solve(G + scale * torch.diag(pen), C)


def ridge(F: torch.Tensor, Y: torch.Tensor, lam: float, shared: bool = False, mu: float | None = None,
          linear: int | None = None) -> torch.Tensor:
    """Readouts in closed form: R = argmin ||Y - R^T F||^2 + lam' ||R||^2, with lam' = lam times the mean diagonal of
    F F^T. F (B, m, f, T) features, Y (B, m, k, T) targets, aligned in time. Returns (m, f, k): one readout per node,
    or, if `shared`, one readout fitted on every node's rows and copied to all of them.

    Linear by default (`mu` given, F from `linear_first`): the first `linear` features (the linear block and the
    constant) take the ridge lam and the rest mu, both times the linear block's mean power, so a large mu keeps the
    readout linear unless the data pay for the rest. mu = inf solves on the linear block alone (the rest weigh 0)."""
    if mu is not None and math.isinf(mu):
        R = solve(*gram(F[:, :, :linear], Y, shared), lam)
        R = torch.cat([R, torch.zeros(R.shape[0], F.shape[2] - linear, R.shape[2], dtype=R.dtype)], 1)
    else:
        R = solve(*gram(F, Y, shared), lam, mu, linear)
    return R.expand(F.shape[1], -1, -1) if shared else R


# --------------------------------------------------------------------------------------------------- the graph

@dataclass
class Spec:
    """The graph and its edges. `ends` (m, 2): an edge node's two ends (a, b). Free edges write b only; pair and tied
    edges write both. r: linear channels per edge; rb: product channels (0 = lifted, > 0 = bilinear)."""

    n: int
    d: int
    ends: np.ndarray
    config: str = "free"
    r: int = 1
    rb: int = 0

    @property
    def m(self) -> int:
        return len(self.ends)

    @property
    def k(self) -> int:
        return self.r + self.rb

    @staticmethod
    def build(n: int, pairs, config: str = "free", d: int = 2, r: int = 1, rb: int = 0) -> "Spec":
        """Edge nodes for unordered pairs {u, v}: two directed nodes per pair if free, one per pair otherwise. Tied
        edges write back along their projections transposed; difference edges are tied edges whose two ends share one
        map (P^b = -P^a): they read only the difference across the pair, the sheaf's coboundary."""
        pairs = [tuple(sorted(p)) for p in pairs]
        if config == "free":
            ends = [(u, v) for u, v in pairs] + [(v, u) for u, v in pairs]
        elif config in ("pair", "tied", "diff"):
            ends = list(pairs)
            if config in ("tied", "diff") and rb:
                raise ValueError("tied embeddings are defined for lifted edges only")
        else:
            raise ValueError(f"unknown edge configuration {config!r}")
        return Spec(n, d, np.array(ends, int).reshape(-1, 2), config, r, rb)


@dataclass
class Params:
    """The learned maps. P rows are normalised jointly over both ends, so P sets a direction and E carries the size."""

    Pa: torch.Tensor   # (m, r, d)  projection of end a
    Pb: torch.Tensor   # (m, r, d)  projection of end b
    Qa: torch.Tensor   # (m, rb, d) bilinear: second projections, multiplied together
    Qb: torch.Tensor
    Ea: torch.Tensor   # (m, d, k)  embedding into end a (pair only)
    Eb: torch.Tensor   # (m, d, k)  embedding into end b

    @staticmethod
    def init(spec: Spec, rng) -> "Params":
        g = lambda *shape: torch.from_numpy(rng.normal(0.0, 1.0, shape))
        m, r, rb, d, k = spec.m, spec.r, spec.rb, spec.d, spec.k
        return Params(g(m, r, d), g(m, r, d), g(m, rb, d), g(m, rb, d), g(m, d, k), g(m, d, k))

    def tensors(self) -> list[torch.Tensor]:
        return [self.Pa, self.Pb, self.Qa, self.Qb, self.Ea, self.Eb]

    def detached(self) -> "Params":
        return Params(*[t.detach().clone() for t in self.tensors()])


def projections(p: Params, config: str | None = None):
    """Unit-norm rows: each linear channel reads [P^a, P^b] as one direction in the pair's joint space; each product
    channel's two factors are unit vectors. Difference edges (`config` "diff") read P^b = -P^a, whatever P^b holds."""
    Pb = -p.Pa if config == "diff" else p.Pb
    norm = torch.sqrt((p.Pa ** 2).sum(-1, keepdim=True) + (Pb ** 2).sum(-1, keepdim=True))
    unit = lambda Q: Q / torch.sqrt((Q ** 2).sum(-1, keepdim=True))
    return p.Pa / norm, Pb / norm, unit(p.Qa), unit(p.Qb)


def edge_states(spec: Spec, p: Params, Y: torch.Tensor) -> torch.Tensor:
    """Every edge node's state from its two ends' readings. Y (B, n, d, T) -> (B, m, k, T)."""
    Pa, Pb, Qa, Qb = projections(p, spec.config)
    Ya, Yb = Y[:, spec.ends[:, 0]], Y[:, spec.ends[:, 1]]
    s = torch.einsum("mrd,bmdt->bmrt", Pa, Ya) + torch.einsum("mrd,bmdt->bmrt", Pb, Yb)
    if spec.rb:
        s = torch.cat([s, torch.einsum("mrd,bmdt->bmrt", Qa, Ya) * torch.einsum("mrd,bmdt->bmrt", Qb, Yb)], 2)
    return s


def embeddings(spec: Spec, p: Params):
    """(E into end a or None, E into end b), each (m, d, k)."""
    if spec.config in ("tied", "diff"):
        Pa, Pb, _, _ = projections(p, spec.config)
        return Pa.transpose(1, 2), Pb.transpose(1, 2)
    return (p.Ea if spec.config == "pair" else None), p.Eb


def messages(spec: Spec, p: Params, shat: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Embed each edge's predicted next state into the vertices it writes, and sum: (B, m, k, T) -> (B, n, d, T).
    `mask` (m,) silences edges (1 keeps, 0 cuts)."""
    if mask is not None:
        shat = shat * mask[None, :, None, None]
    Ea, Eb = embeddings(spec, p)
    B, T = shat.shape[0], shat.shape[-1]
    M = torch.zeros(B, spec.n, spec.d, T)
    M = M.index_add(1, torch.from_numpy(spec.ends[:, 1]), torch.einsum("mdk,bmkt->bmdt", Eb, shat))
    if Ea is not None:
        M = M.index_add(1, torch.from_numpy(spec.ends[:, 0]), torch.einsum("mdk,bmkt->bmdt", Ea, shat))
    return M


def reservoirs(kind: str, count: int, channels: int, units: int, rng, share: bool, tank_mus=None, leak: float = 0.1,
               radius: float = 0.98) -> list[LinearReservoir]:
    """`count` fixed reservoirs of one kind: designed tanks (`tank_mus`), leaky random or plain random. Shared: one
    draw copied to every node (copies of one column), so one readout can serve them all."""
    def draw():
        if kind == "tank":
            return LinearReservoir.tank(channels, tank_mus)
        if kind == "leaky":
            return LinearReservoir.join(LinearReservoir.taps(channels), LinearReservoir.leaky(units, channels, leak, rng))
        if kind == "random":
            return LinearReservoir.join(LinearReservoir.taps(channels),
                                        LinearReservoir.random(units, channels, radius, rng))
        raise ValueError(f"unknown reservoir kind {kind!r}")
    if share:
        one = draw()
        return [one] * count
    return [draw() for _ in range(count)]


@dataclass
class Graph:
    """A predictive graph: the spec, the fixed reservoirs (as Fourier kernels) and the learned maps."""

    spec: Spec | None                 # None: vertices only, no edges
    Gv: torch.Tensor                  # vertex reservoirs (copies, Nv, channels, T + 1); a tank's (copies, modes, T + 1)
    Ge: torch.Tensor | None           # edge reservoirs (m, Ne, 2k, T + 1); a tank's (m, modes, T + 1)
    params: Params | None
    share: bool = True                # one readout for all vertices and one for all edges
    lam: float = 1e-8
    split: bool = False               # each vertex as d copies of one column, one per direction (see `vertex_view`)
    hops: int = 1                     # 2: edges also read the messages their ends received a tick earlier
    send: str = "next"                # what an edge passes on: its predicted next state, its current state, or both
    mu: float | None = None           # linear by default: the ridge on the readouts' nonlinear block (None: ReLU pairs)
    commands: bool = False            # the vertices also read a command channel (pushes, known: an efference copy)
    vertex_reservoirs: list = field(default_factory=list)
    edge_reservoirs: list = field(default_factory=list)

    @property
    def parts(self) -> tuple:
        return {"next": ("next",), "now": ("now",), "both": ("now", "next")}[self.send]

    @staticmethod
    def make(spec: Spec | None, n: int, d: int, T: int, rng, kind: str = "tank", tank_mus=None,
             vertex_units: int = 128, edge_units: int = 32, leak: float = 0.1, share: bool = True,
             lam: float = 1e-8, split: bool = False, hops: int = 1, send: str = "next",
             mu: float | None = None, commands: bool = False) -> "Graph":
        """Draw (or build) the reservoirs and the initial maps. A vertex's reservoir reads its reading and its messages
        (one per hop and per part sent, each d channels; ON/OFF doubles them); an edge's reads its state, one channel
        set per hop (2 hops k channels, doubled). Split: one reservoir per vertex and direction, reading that
        direction's reading and messages. `mu`: every readout linear by default (see `linear_first` and `ridge`),
        which needs tanks: they filter the ON and OFF halves of their input apart. `commands`: one more channel per
        vertex, the push it received (a known input, as a sense: Part 3's efference copy); tanks only."""
        if (mu is not None or commands) and kind != "tank":
            raise ValueError("a readout that is linear by default needs tank reservoirs")
        if spec is not None and hops == 2 and spec.rb:
            raise ValueError("two hops are defined for lifted edges only")
        if hops not in (1, 2) or send not in ("next", "now", "both"):
            raise ValueError(f"hops must be 1 or 2 and send next, now or both, not {hops!r} and {send!r}")
        sent = {"next": 1, "now": 1, "both": 2}[send]
        inputs = 1 + (hops * sent if spec is not None else 0) + int(commands)   # reading, messages, then the command
        copies, cv = (n * d, 2 * inputs) if split else (n, 2 * d * inputs)
        ce = 2 * hops * spec.k if spec is not None else 0
        opts = dict(share=share, lam=lam, split=split, hops=hops, send=send, mu=mu, commands=commands)
        if kind == "tank":     # channel by channel: the same filters, far cheaper than a dense kernel
            m = spec.m if spec is not None else 0
            Gv, Ge = tank_spectra(tank_mus, copies, T), (tank_spectra(tank_mus, m, T) if m else None)
            vres = [LinearReservoir.tank(cv, tank_mus)] * copies
            eres = [LinearReservoir.tank(ce, tank_mus)] * m if m else []
            params = Params.init(spec, rng) if spec is not None else None
            return Graph(spec, Gv, Ge, params, vertex_reservoirs=vres, edge_reservoirs=eres, **opts)
        vres = reservoirs(kind, copies, cv, vertex_units, rng, share, tank_mus, leak)
        if spec is None:
            return Graph(None, spectra(vres, T), None, None, vertex_reservoirs=vres, **opts)
        eres = reservoirs(kind, spec.m, ce, edge_units, rng, share, tank_mus, leak)
        return Graph(spec, spectra(vres, T), spectra(eres, T), Params.init(spec, rng), vertex_reservoirs=vres,
                     edge_reservoirs=eres, **opts)

    def vertex_view(self, Y: torch.Tensor, M=None, U=None):
        """What the vertex reservoirs read and what their readouts predict. Whole vertices: each reads [y_v; m_v]
        (or y_v without edges) and predicts y_v. Split: each vertex is d copies of one column, one per direction i, and
        copy (v, i) reads [y_v,i; m_v,i] and predicts y_v,i, so one readout serves every direction of every vertex.
        M is one message or a list of them (one per hop and part sent); U the commands, last. Y, M, U (B, n, d, T) ->
        inputs (B, copies, c, T), targets (B, copies, d or 1, T)."""
        Ms = [] if M is None else (list(M) if isinstance(M, (list, tuple)) else [M])
        Ms = Ms + ([U] if U is not None else [])
        if not self.split:
            return torch.cat([Y] + Ms, 2), Y
        B, n, d, T = Y.shape
        X = torch.stack([Y] + Ms, 3)                                              # (B, n, d, c, T)
        return X.reshape(B, n * d, X.shape[3], T), Y.reshape(B, n * d, 1, T)

    def features(self, states: torch.Tensor) -> torch.Tensor:
        """What every readout of this graph sees: `features`, or with `mu`, the same in `linear_first`'s basis."""
        return features(states) if self.mu is None else linear_first(states)

    def linear(self, F: torch.Tensor) -> int | None:
        """How many of the features F are the linear block and the constant (None: ReLU pairs, no blocks)."""
        return None if self.mu is None else (F.shape[2] - 1) // 4 + 1

    def readout(self, F: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Every readout of this graph, solved in closed form (`ridge`)."""
        return ridge(F, Y, self.lam, self.share, self.mu, self.linear(F))

    def edge_view(self, Y: torch.Tensor, p: Params, mask=None) -> torch.Tensor:
        """Every edge's state. One hop: its projections of its ends' readings. Two hops: also the same projections of
        the messages its ends received a tick earlier from their first-hop edges (each edge's current state, embedded):
        for tied edges along the springs' axes, half the sheaf Laplacian of the readings, so the second hop carries a
        quarter of L^2 y, a tick late. (B, n, d, T) -> (B, m, hops k, T)."""
        s1 = edge_states(self.spec, p, Y)
        if self.hops == 1:
            return s1
        n1 = messages(self.spec, p, s1, mask)
        late = torch.nn.functional.pad(n1, (1, 0))[..., :Y.shape[-1]]
        return torch.cat([s1, edge_states(self.spec, p, late)], 2)

    def sent(self, p: Params, s: torch.Tensor, shat: torch.Tensor, mask=None) -> list:
        """The messages into the vertices: for each hop, the embedded current state and/or prediction, as `send`
        says. Each (B, n, d, T)."""
        k = self.spec.k
        what = {"now": s, "next": shat}
        return [messages(self.spec, p, what[part][:, :, h * k:(h + 1) * k], mask)
                for h in range(self.hops) for part in self.parts]

    def vertices(self, Y: torch.Tensor, fit, burn: int, params: Params | None = None, mask=None,
                 stride: int = 1, U=None):
        """Everything before the vertices' readout: the edges (states, readouts solved on the runs `fit`, predictions,
        messages) and what the vertex readouts see. Returns their features, targets, the rows t = burn .. T-2 that
        readouts are solved on (every `stride`-th), and the edges' parts."""
        p = params if params is not None else self.params
        rows = torch.arange(burn, Y.shape[-1] - 1, stride)
        if self.spec is None:
            M = s = shat = Re = None
        else:
            s = self.edge_view(Y, p, mask)
            fe = self.features(filt(onoff(s, 2), self.Ge))
            Re = self.readout(fe[fit][..., rows], s[fit][..., rows + 1])
            shat = torch.einsum("mfk,bmft->bmkt", Re, fe)
            M = self.sent(p, s, shat, mask)
        inputs, targets = self.vertex_view(Y, M, U)
        fv = self.features(filt(onoff(inputs, 2), self.Gv))
        return fv, targets, rows, {"shat": shat, "s": s, "Re": Re}

    def forward(self, Y: torch.Tensor, fit, burn: int, params: Params | None = None, mask=None,
                stride: int = 1, U=None) -> dict:
        """Teacher-forced pass over whole runs. Readouts are solved on the runs `fit` (rows t = burn .. T-2, each
        predicting t + 1; every `stride`-th row, to save time while training) and applied to every run. Returns each
        node's prediction of its next state (index t predicts t + 1), the edge states, and the readouts."""
        fv, targets, rows, edges = self.vertices(Y, fit, burn, params, mask, stride, U)
        Rv = self.readout(fv[fit][..., rows], targets[fit][..., rows + 1])
        yhat = torch.einsum("vfd,bvft->bvdt", Rv, fv).reshape(Y.shape)
        return {"yhat": yhat, "Rv": Rv, **edges}


def _onoff(z: np.ndarray) -> np.ndarray:
    return np.concatenate([np.maximum(z, 0.0), np.maximum(-z, 0.0)], -1)


def _features(c: np.ndarray, mu) -> np.ndarray:
    """`features` (mu None) or `linear_first` of one tick's states (..., N)."""
    one = np.ones(c.shape[:-1] + (1,))
    if mu is None:
        return np.concatenate([_onoff(c), one], -1)
    on, off = np.split(c, 2, axis=-1)
    return np.concatenate([on - off, one, on + off, np.abs(on), np.abs(off)], -1)


class Stepper:
    """The same graph, one tick at a time, with readouts frozen from a teacher-forced pass. Fed the real readings it
    reproduces `Graph.forward`; fed its own predictions (plus noise) it runs on its own: closing the loop, which
    sampling needs. Noise can enter at the senses (added to the prediction that becomes the next reading) or in the
    vertices' reservoirs (added to their states, then carried by the readout)."""

    def __init__(self, g: Graph, out: dict):
        self.spec, self.split, self.hops, self.parts, self.mu = g.spec, g.split, g.hops, g.parts, g.mu
        self.Wv = np.stack([r.W for r in g.vertex_reservoirs])
        self.Uv = np.stack([r.U for r in g.vertex_reservoirs])
        self.Rv = out["Rv"].detach().numpy()
        if g.spec is not None:
            self.Pa, self.Pb, self.Qa, self.Qb = (t.detach().numpy() for t in projections(g.params, g.spec.config))
            Ea, Eb = embeddings(g.spec, g.params)
            self.Ea = None if Ea is None else Ea.detach().numpy()
            self.Eb = Eb.detach().numpy()
            self.We = np.stack([r.W for r in g.edge_reservoirs])
            self.Ue = np.stack([r.U for r in g.edge_reservoirs])
            self.Re = out["Re"].detach().numpy()

    def reset(self, runs: int):
        self.cv = np.zeros((runs,) + self.Wv.shape[:2])
        if self.spec is not None:
            self.ce = np.zeros((runs,) + self.We.shape[:2])
            self.n1 = np.zeros((runs, self.spec.n, self.spec.d))      # last tick's first-hop messages (two hops)

    def _states(self, y: np.ndarray) -> np.ndarray:
        """Each edge's projections of its ends' values (and their products, bilinear): (R, n, d) -> (R, m, k)."""
        a, b = self.spec.ends[:, 0], self.spec.ends[:, 1]
        s = np.einsum("mrd,Rmd->Rmr", self.Pa, y[:, a]) + np.einsum("mrd,Rmd->Rmr", self.Pb, y[:, b])
        if self.spec.rb:
            s = np.concatenate([s, np.einsum("mrd,Rmd->Rmr", self.Qa, y[:, a])
                                * np.einsum("mrd,Rmd->Rmr", self.Qb, y[:, b])], -1)
        return s

    def _embed(self, s: np.ndarray, shape) -> np.ndarray:
        """Embed edge values (R, m, k) into the vertices they write, and sum: (R, n, d)."""
        a, b = self.spec.ends[:, 0], self.spec.ends[:, 1]
        M = np.zeros(shape)
        np.add.at(M, (slice(None), b), np.einsum("mdk,Rmk->Rmd", self.Eb, s))
        if self.Ea is not None:
            np.add.at(M, (slice(None), a), np.einsum("mdk,Rmk->Rmd", self.Ea, s))
        return M

    def step(self, y: np.ndarray, reservoir_noise: np.ndarray | None = None) -> np.ndarray:
        """Readings at t, (runs, n, d) -> the prediction of the readings at t + 1."""
        if self.spec is not None:
            s = self._states(y)
            if self.hops == 2:      # the second hop reads what the ends heard from their springs a tick ago
                n1 = self._embed(s, y.shape)
                s = np.concatenate([s, self._states(self.n1)], -1)
                self.n1 = n1
            self.ce = np.einsum("mij,Rmj->Rmi", self.We, self.ce) + np.einsum("mij,Rmj->Rmi", self.Ue, _onoff(s))
            fe = _features(self.ce, self.mu)
            shat = np.einsum("mfk,Rmf->Rmk", self.Re, fe)
            k, what = self.spec.k, {"now": s, "next": shat}
            parts = [y] + [self._embed(what[part][:, :, h * k:(h + 1) * k], y.shape)
                           for h in range(self.hops) for part in self.parts]
        else:
            parts = [y]
        if self.split:      # one copy per vertex and direction, reading that direction: (R, n * d, channels)
            inputs = np.stack(parts, -1).reshape(y.shape[0], -1, len(parts))
        else:
            inputs = np.concatenate(parts, -1)
        self.cv = np.einsum("vij,Rvj->Rvi", self.Wv, self.cv) + np.einsum("vij,Rvj->Rvi", self.Uv, _onoff(inputs))
        if reservoir_noise is not None:
            self.cv = self.cv + reservoir_noise
        fv = _features(self.cv, self.mu)
        return np.einsum("vfd,Rvf->Rvd", self.Rv, fv).reshape(y.shape)

    def run(self, Y: np.ndarray, start: int, steps: int, rng=None, sense_cov=None, reservoir_scale: float = 0.0):
        """Teacher-forced on the real readings Y (runs, T, n, d) up to `start`, then on its own for `steps` ticks: each
        prediction, plus a draw from N(0, sense_cov) over all 2n tilts if given, becomes the next reading; with
        `reservoir_scale`, every vertex reservoir unit also gets that much Gaussian noise per tick (either, or both).
        Returns the readings it generated, (runs, steps, n, d)."""
        runs, _, n, d = Y.shape
        self.reset(runs)
        y = np.zeros((runs, n, d))
        for t in range(start):
            y = self.step(Y[:, t])          # ends as the prediction of the reading at `start`
        out = np.empty((runs, steps, n, d))
        for t in range(steps):
            if sense_cov is not None:
                y = y + rng.multivariate_normal(np.zeros(n * d), sense_cov, size=runs).reshape(runs, n, d)
            out[:, t] = y
            noise = rng.normal(0.0, reservoir_scale, self.cv.shape) if reservoir_scale else None
            y = self.step(y, noise)
        return out


def energy(Y: torch.Tensor, yhat: torch.Tensor, runs, burn: int) -> torch.Tensor:
    """The vertices' prediction energy on the given runs: mean squared error against the next reading."""
    return ((Y[runs][..., burn + 1:] - yhat[runs][..., burn:-1]) ** 2).mean()


def granger_blocks(g: Graph, Y: torch.Tensor, fit, burn: int, U=None) -> dict:
    """The joint least-squares fit behind `granger_init`: every vertex's next reading from its own reservoir and from
    the differences to all its candidate sources, each through its own d x d block (and, with commands U, the vertex's
    own memory of its pushes). Returns {(target, source): block}."""
    d, s = g.spec.d, g.spec
    c = 1 if g.split else d                        # reading channels per vertex reservoir
    C = g.vertex_reservoirs[0].U.shape[1] // 2     # all its channels, before the ON/OFF pair
    if g.Gv.dim() == 3:        # a tank filters channel by channel: the same kernel serves the vertices alone
        Gv = g.Gv
    else:                      # a dense kernel: keep only the columns of the reading's ON and OFF channels
        Gv = g.Gv[:, :, torch.cat([torch.arange(0, c), torch.arange(C, C + c)])]
    with torch.no_grad():
        inputs, _ = g.vertex_view(Y[fit], None, None if U is None else U[fit])
        fv = features(filt(onoff(inputs, 2), Gv)).numpy()[..., burn:-1]     # (runs, copies, f, T')
    yp, yn = Y[fit].numpy()[..., burn:-1], Y[fit].numpy()[..., burn + 1:]
    runs, n = yp.shape[:2]
    f = fv.shape[2]
    if g.split:
        fv = fv.reshape(runs, n, d, f, -1)
    sources = {}                                   # target -> its candidate sources (every pair touching it)
    for a, b in s.ends:
        sources.setdefault(int(b), set()).add(int(a))
        sources.setdefault(int(a), set()).add(int(b))
    blocks = [(b, a) for b in range(n) for a in sorted(sources.get(b, ()))]
    # unknowns: the shared readout (f x d for whole vertices, one column per output direction; f for split ones, the
    # same for every direction), then 2 x 2 per block
    width = f if g.split else f * d
    rows, targets = [], []
    for b in range(n):
        for out in range(d):
            own = (fv[:, b, out] if g.split else fv[:, b]).transpose(0, 2, 1).reshape(-1, f)     # (rows, f)
            A = np.zeros((own.shape[0], width + 4 * len(blocks)))
            col = 0 if g.split else f * out
            A[:, col:col + f] = own
            for i, (bb, a) in enumerate(blocks):
                if bb == b:
                    diff = (yp[:, a] - yp[:, b]).transpose(0, 2, 1).reshape(-1, d)
                    A[:, width + 4 * i + 2 * out:width + 4 * i + 2 * out + 2] = diff
            rows.append(A)
            targets.append(yn[:, b, out].reshape(-1))
    A, y = np.concatenate(rows), np.concatenate(targets)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return {blk: coef[width + 4 * i:width + 4 * i + 4].reshape(d, d) for i, blk in enumerate(blocks)}


def block_strengths(spec: Spec, M: dict) -> np.ndarray:
    """Each edge's block strength in `granger_blocks`' fit, its top singular value (of the two directions' blocks
    averaged, for an edge that writes both ends): how strongly the data say one end drives the other. (m,)"""
    out = np.empty(spec.m)
    for j, (a, b) in enumerate(spec.ends):
        a, b = int(a), int(b)
        out[j] = np.linalg.svd(M[(b, a)] if spec.config == "free" else 0.5 * (M[(b, a)] + M[(a, b)]),
                               compute_uv=False)[0]
    return out


def granger_init(g: Graph, Y: torch.Tensor, fit, burn: int, rng, U=None, blocks: dict | None = None) -> Params:
    """Start each edge from the data, as "learned by causality on the covariance". One joint least-squares fit predicts
    every vertex's next reading from its own reservoir (one readout shared by all vertices, as in the graph) and from
    the differences to all its candidate sources at once, each through its own 2 x 2 block:

        y_b(t+1) ~ R^T f_b(t) + sum over sources a of  M_ba (y_a(t) - y_b(t))

    Fitting the blocks together with the vertex's own memory conditions on everything else: a body two springs away
    is not credited with its neighbour's pull, and the body's own past is not credited to a neighbour. An edge's axis
    is the top singular vector v of its block (of the two directions' blocks averaged, for an edge that writes both
    ends); it reads the difference along v, P^a = v / sqrt 2 and P^b = -v / sqrt 2, and writes along the top left
    singular vector u (into b; -u into a), scaled by the block's strength relative to the strongest block, so pairs
    with no spring start weak. Product channels start silent. Reading the difference matters: a readout shared by all
    vertices cannot apply each body's own spring axes to its own reading, so the edge has to carry them. A split graph
    is fitted the same way, with its own readout: one set of weights for every direction of every vertex."""
    s = g.spec
    M = granger_blocks(g, Y, fit, burn, U) if blocks is None else blocks      # `blocks`: that fit, already made
    p = Params.init(s, rng)
    Pa, Pb = p.Pa.clone(), p.Pb.clone()
    Ea, Eb = torch.zeros_like(p.Ea), torch.zeros_like(p.Eb)     # product channels start silent
    svd = {}
    for j, (a, b) in enumerate(s.ends):
        a, b = int(a), int(b)
        svd[j] = np.linalg.svd(M[(b, a)] if s.config == "free" else 0.5 * (M[(b, a)] + M[(a, b)]))
    top = max(S[0] for _, S, _ in svd.values())
    for j, (Ul, S, Vt) in svd.items():
        v, u = Vt[0], Ul[:, 0] * S[0] / top     # an edge starts as strong as its block: weak pairs start weak
        Pa[j, 0], Pb[j, 0] = torch.from_numpy(v / np.sqrt(2)), torch.from_numpy(-v / np.sqrt(2))
        Eb[j, :, 0], Ea[j, :, 0] = torch.from_numpy(u), torch.from_numpy(-u)
    return Params(Pa, Pb, p.Qa, p.Qb, Ea, Eb)


RIDGES = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
FINE_RIDGES = (1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4, 1e-2)
NONLINEAR = (1e-8, 1e-6, 1e-4, 1e-2, 1.0, math.inf)     # the nonlinear block's ridge; inf: a linear readout


def select_ridge(g: Graph, Y: torch.Tensor, fit, val, burn: int, grid=RIDGES, mus=None, U=None) -> float:
    """Choose the readouts' ridge on held-out runs: readouts solved on `fit`, the vertices' energy measured on `val`.
    Random reservoirs give nearly collinear features, so a ridge too small lets the readouts fit the noise. A graph
    whose readouts are linear by default (`g.mu` set) chooses its nonlinear block's ridge too, from `mus`, jointly."""
    pairs = [(lam, g.mu) for lam in grid] if mus is None or g.mu is None else [(lam, mu) for mu in mus for lam in grid]
    with torch.no_grad():
        scores = []
        if g.spec is None or g.send == "now":
            # nothing the vertices read depends on a readout: build their features once, try every ridge on them
            fv, targets, rows, _ = g.vertices(Y, fit, burn, U=U)
            G, C = gram(fv[fit][..., rows], targets[fit][..., rows + 1], g.share)
            for lam, mu in pairs:
                R = solve(G, C, lam, mu, None if mu is None else (fv.shape[2] - 1) // 4 + 1)
                R = R.expand(fv.shape[1], -1, -1) if g.share else R
                yv = torch.einsum("vfd,bvft->bvdt", R, fv[val][..., burn:-1])
                scores.append(float(((targets[val][..., burn + 1:] - yv) ** 2).mean()))
        else:
            for lam, mu in pairs:
                g.lam, g.mu = lam, mu
                scores.append(float(energy(Y, g.forward(Y, fit, burn, U=U)["yhat"], val, burn)))
    g.lam, g.mu = pairs[int(np.nanargmin(scores))]
    return g.lam


def train(g: Graph, Y: torch.Tensor, fit, val, burn: int, steps: int = 150, lr: float = 0.03, stride: int = 1,
          log=None, grid=RIDGES, mus=None, U=None) -> dict:
    """Learn the projections and embeddings by gradient of the vertices' energy on the held-out runs `val`, with
    every readout re-solved on the runs `fit` inside each step. Keeps the best maps seen. The readouts' ridge is chosen
    on the same held-out runs before and after (from `grid`, and `mus` for a readout linear by default). Returns the
    curve."""
    select_ridge(g, Y, fit, val, burn, grid, mus, U)
    if g.spec is None:
        return {"curve": [], "ridge": g.lam}
    leaves = [t.clone().requires_grad_(True) for t in g.params.tensors()]
    opt = torch.optim.Adam(leaves, lr=lr)
    best, curve = (float("inf"), None), []
    for step in range(steps + 1):
        opt.zero_grad()
        p = Params(*leaves)
        e = energy(Y, g.forward(Y, fit, burn, p, stride=stride, U=U)["yhat"], val, burn)
        curve.append(float(e.detach()))
        if curve[-1] < best[0]:
            best = (curve[-1], p.detached())
        if step == steps:
            break
        e.backward()
        opt.step()
        if log and step % 25 == 0:
            log(step, curve[-1])
    g.params = best[1]
    return {"curve": curve, "best": best[0], "ridge": select_ridge(g, Y, fit, val, burn, grid, mus, U)}


def predict_with(g: Graph, Y: torch.Tensor, burn: int, Rv: torch.Tensor, params: Params | None = None,
                 mask=None, U=None) -> torch.Tensor:
    """Every vertex's prediction with a readout given, not solved: Rv (copies or 1, f, k), as `forward` returns it,
    say from another layout (transfer). Index t of the result predicts t + 1."""
    fv, _, _, _ = g.vertices(Y, slice(None), burn, params, mask, U=U)
    R = Rv[:1].expand(fv.shape[1], -1, -1) if g.share else Rv
    return torch.einsum("vfd,bvft->bvdt", R, fv).reshape(Y.shape)


def train_with(g: Graph, Y: torch.Tensor, runs, burn: int, Rv: torch.Tensor, steps: int = 60, lr: float = 0.003,
               U=None) -> dict:
    """Learn the edges with the vertices' readout given (`predict_with`): Adam on the vertices' energy over `runs`.
    Nothing is solved on the runs, so none is held out. Keeps the best maps seen. Returns the curve."""
    leaves = [t.clone().requires_grad_(True) for t in g.params.tensors()]
    opt = torch.optim.Adam(leaves, lr=lr)
    best, curve = (float("inf"), None), []
    for step in range(steps + 1):
        opt.zero_grad()
        p = Params(*leaves)
        e = energy(Y, predict_with(g, Y, burn, Rv, p, U=U), runs, burn)
        curve.append(float(e.detach()))
        if curve[-1] < best[0]:
            best = (curve[-1], p.detached())
        if step == steps:
            break
        e.backward()
        opt.step()
    g.params = best[1]
    return {"curve": curve, "best": best[0]}


# --------------------------------------------------------------------------------------------------- cross-fitting

def parts(runs: int, count: int) -> list[np.ndarray]:
    """The training runs 0 .. runs-1 cut into `count` equal parts of consecutive runs, for cross-fitting. With 20 runs
    in 5 parts, the last part is the usual four held-out runs."""
    if runs % count:
        raise ValueError(f"{runs} runs do not split into {count} equal parts")
    return [np.arange(i * runs // count, (i + 1) * runs // count) for i in range(count)]


def _crossfit_grams(g: Graph, Y: torch.Tensor, folds, burn: int, params: Params | None, stride: int, mask=None,
                    U=None):
    """The vertices' features on every run, and the normal equations on all runs and on each part (`gram`)."""
    if g.spec is not None and g.send != "now":
        raise ValueError("cross-fitting needs the vertices' inputs free of every readout: send 'now'")
    fv, targets, rows, _ = g.vertices(Y, slice(None), burn, params, mask, stride=stride, U=U)
    F, Z = fv[..., rows], targets[..., rows + 1]
    whole = gram(F, Z, g.share)
    each = [gram(F[torch.as_tensor(idx)], Z[torch.as_tensor(idx)], g.share) for idx in folds]
    return fv, targets, whole, each


def _crossfit_from(g: Graph, fv, targets, whole, each, folds, burn: int, lam: float, mu) -> torch.Tensor:
    lin = None if mu is None else (fv.shape[2] - 1) // 4 + 1
    total, count = 0.0, 0
    for idx, (Gk, Ck) in zip(folds, each):
        R = solve(whole[0] - Gk, whole[1] - Ck, lam, mu, lin)
        R = R.expand(fv.shape[1], -1, -1) if g.share else R
        idx = torch.as_tensor(idx)
        err = (targets[idx][..., burn + 1:] - torch.einsum("vfd,bvft->bvdt", R, fv[idx][..., burn:-1])) ** 2
        total = total + err.sum()
        count += err.numel()
    return total / count


def crossfit_energy(g: Graph, Y: torch.Tensor, folds, burn: int, params: Params | None = None,
                    stride: int = 1, mask=None, U=None) -> torch.Tensor:
    """The vertices' energy, cross-fitted over the training runs Y: for each part in `folds`, every readout is solved on
    the other parts (rows burn .. T-2, every `stride`-th) and the energy is measured on that part's runs; the mean over
    every held-out row. Every run teaches the edges once, where `energy` on a fixed held-out set uses one part. With
    `send` "now" no input of the vertices depends on a readout, so one pass of features serves every part; the parts'
    normal equations are the whole set's minus their own. `mask` (m,) scales each edge's messages (a gate)."""
    fv, targets, whole, each = _crossfit_grams(g, Y, folds, burn, params, stride, mask, U)
    return _crossfit_from(g, fv, targets, whole, each, folds, burn, g.lam, g.mu)


def select_ridge_crossfit(g: Graph, Y: torch.Tensor, folds, burn: int, grid=RIDGES, mus=None,
                          stride: int = 1, U=None) -> float:
    """`select_ridge`, scored by the cross-fitted energy instead of one held-out part."""
    pairs = [(lam, g.mu) for lam in grid] if mus is None or g.mu is None else [(lam, mu) for mu in mus for lam in grid]
    with torch.no_grad():
        fv, targets, whole, each = _crossfit_grams(g, Y, folds, burn, None, stride, None, U)
        scores = [float(_crossfit_from(g, fv, targets, whole, each, folds, burn, lam, mu)) for lam, mu in pairs]
    g.lam, g.mu = pairs[int(np.nanargmin(scores))]
    return g.lam


def train_crossfit(g: Graph, Y: torch.Tensor, folds, burn: int, steps: int = 150, lr: float = 0.03,
                   stride: int = 1, grid=RIDGES, mus=None, U=None) -> dict:
    """`train`, with the cross-fitted energy (`crossfit_energy`) in place of one held-out part's: the same start, the
    same steps, the best maps kept, the ridges chosen by the same energy before and after."""
    select_ridge_crossfit(g, Y, folds, burn, grid, mus, stride, U)
    leaves = [t.clone().requires_grad_(True) for t in g.params.tensors()]
    opt = torch.optim.Adam(leaves, lr=lr)
    best, curve = (float("inf"), None), []
    for step in range(steps + 1):
        opt.zero_grad()
        p = Params(*leaves)
        e = crossfit_energy(g, Y, folds, burn, p, stride, None, U)
        curve.append(float(e.detach()))
        if curve[-1] < best[0]:
            best = (curve[-1], p.detached())
        if step == steps:
            break
        e.backward()
        opt.step()
    g.params = best[1]
    return {"curve": curve, "best": best[0], "ridge": select_ridge_crossfit(g, Y, folds, burn, grid, mus, stride, U)}


# --------------------------------------------------------------------------------------------------- gates: finding the edges

def gate_values(u: torch.Tensor) -> torch.Tensor:
    """One gate per edge in (0, 1], scaled so that the largest is 1. A shared readout sets the edges' overall
    strength, so only the gates' ratios mean anything; fixing the largest at 1 keeps a penalty on their sum from
    shrinking them all while the readout grows to match."""
    s = torch.sigmoid(u)
    return s / s.max()


def train_gated(g: Graph, objective, gates0, steps: int = 60, lr: float = 0.003, gate_lr: float = 0.1,
                l1: float = 1e-3, maps=None) -> dict:
    """Learn the edges' maps and one gate per edge together. Adam on `objective(params, gates)` (the vertices'
    energy with each edge's messages scaled by its gate, as `mask`), divided by its value at the start, plus `l1`
    times the sum of the gates: an edge whose messages do not pay for their gate is pushed shut, a penalty on whole
    edges. Gates start at `gates0` (in (0, 1]) and move faster than the maps (`gate_lr`). `maps` = (leaves, build)
    learns the maps through other numbers (`build(leaves)` -> Params; say, every axis from the vertices' positions);
    by default the maps' own tensors. Keeps the best point. Returns the curve, the gates, the energy (not divided)
    and the leaves at the best point."""
    if maps is None:
        leaves, build = [t.clone().requires_grad_(True) for t in g.params.tensors()], (lambda lv: Params(*lv))
    else:
        leaves, build = [t.clone().requires_grad_(True) for t in maps[0]], maps[1]
    start = torch.clamp(torch.as_tensor(np.asarray(gates0, float)), 1e-4, 1.0 - 1e-4)
    u = torch.logit(start).clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": leaves, "lr": lr}, {"params": [u], "lr": gate_lr}])
    with torch.no_grad():
        e0 = float(objective(build(leaves), gate_values(u)))
    best, curve = (float("inf"), None, None, None, None), []
    for step in range(steps + 1):
        opt.zero_grad()
        p, w = build(leaves), gate_values(u)
        e = objective(p, w)
        total = e / e0 + l1 * w.sum()
        curve.append(float(total.detach()))
        if curve[-1] < best[0]:
            best = (curve[-1], p.detached(), w.detach().clone(), float(e.detach()), [t.detach().clone() for t in leaves])
        if step == steps:
            break
        total.backward()
        opt.step()
    g.params = best[1]
    return {"curve": curve, "gates": best[2].numpy(), "energy": best[3], "start": e0, "leaves": best[4]}


# --------------------------------------------------------------------------------------------------- difference edges' angles

def angles(p: Params) -> torch.Tensor:
    """Each difference edge's one free number in the plane: the angle of P^a (radians). (m,)"""
    return torch.atan2(p.Pa[:, 0, 1], p.Pa[:, 0, 0])


def at_angles(p: Params, theta: torch.Tensor) -> Params:
    """The same edges, each turned to read along `theta` (P^a a unit vector at that angle, P^b = -P^a)."""
    Pa = torch.stack([torch.cos(theta), torch.sin(theta)], 1)[:, None, :]
    return Params(Pa, -Pa, p.Qa, p.Qb, p.Ea, p.Eb)


def wrap(delta: np.ndarray) -> np.ndarray:
    """Angle differences folded into [-pi/2, pi/2): an edge and its negative send the same messages."""
    return (np.asarray(delta) + np.pi / 2) % np.pi - np.pi / 2


def refine(g: Graph, objective, iterations: int = 40) -> dict:
    """Second-order refinement of difference edges in the plane: L-BFGS with a strong Wolfe line search on
    `objective(params)` over one angle per edge, from the edges as they are; the best point evaluated is kept. The
    objective is divided by its starting value, so tolerances mean the same at every noise level."""
    if g.spec is None or g.spec.config != "diff" or g.spec.r != 1 or g.spec.d != 2:
        raise ValueError("refine turns difference edges in the plane (one linear channel, d = 2)")
    base = g.params
    theta = angles(base).detach().clone().requires_grad_(True)
    with torch.no_grad():
        scale = float(objective(at_angles(base, theta)))
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=iterations, max_eval=iterations + iterations // 4,
                            tolerance_grad=1e-12, tolerance_change=1e-15, history_size=20,
                            line_search_fn="strong_wolfe")
    curve, best = [], [float("inf"), None]

    def closure():
        opt.zero_grad()
        e = objective(at_angles(base, theta)) / scale
        e.backward()
        curve.append(float(e.detach()) * scale)
        if curve[-1] < best[0]:
            best[0], best[1] = curve[-1], theta.detach().clone()
        return e

    opt.step(closure)
    g.params = at_angles(base, best[1]).detached()
    return {"curve": curve, "evaluations": len(curve), "best": best[0], "start": scale}


def angle_hessian(cost, theta0: torch.Tensor, h: float = 2e-4):
    """The gradient and Hessian of `cost(theta)` (a scalar tensor) over the edges' angles at theta0, the Hessian by
    central differences of the gradient (step h radians), symmetrized. Returns (gradient (m,), Hessian (m, m))."""
    def grad_at(th):
        th = th.detach().clone().requires_grad_(True)
        c = cost(th)
        (gth,) = torch.autograd.grad(c, th)
        return gth.detach().numpy()
    m = theta0.shape[0]
    g0 = grad_at(theta0)
    H = np.empty((m, m))
    for j in range(m):
        e = torch.zeros(m, dtype=theta0.dtype)
        e[j] = h
        H[:, j] = (grad_at(theta0 + e) - grad_at(theta0 - e)) / (2 * h)
    return g0, 0.5 * (H + H.T)


# --------------------------------------------------------------------------------------------------- reading the maps

def axis_alignment(spec: Spec, p: Params, axes: np.ndarray, pairs) -> dict:
    """How well each edge's learned maps line up with its spring's axis n (|cosine|, 1 = along the axis). For an edge
    with ends (a, b): the projection of each end and the embedding into b (and into a for pair edges)."""
    Pa, Pb, _, _ = (t.detach().numpy() for t in projections(p, spec.config))
    Ea, Eb = (None if t is None else t.detach().numpy() for t in embeddings(spec, p))
    index = {tuple(sorted(q)): i for i, q in enumerate(pairs)}
    cos = lambda x, n: float(min(abs(x @ n) / max(np.linalg.norm(x), 1e-300), 1.0))
    out = {"Pa": [], "Pb": [], "Eb": [], "Ea": []}
    for j, (a, b) in enumerate(spec.ends):
        i = index.get(tuple(sorted((int(a), int(b)))))
        if i is None:
            continue
        nvec = axes[i]
        out["Pa"].append(cos(Pa[j, 0], nvec))
        out["Pb"].append(cos(Pb[j, 0], nvec))
        out["Eb"].append(cos(Eb[j][:, 0], nvec))
        if Ea is not None:
            out["Ea"].append(cos(Ea[j][:, 0], nvec))
    return {k: v for k, v in out.items() if v}


def axis_errors(alignment: dict) -> dict:
    """The same, as angles off the spring's axis in degrees: median and largest per map."""
    deg = {k: np.degrees(np.arccos(np.clip(v, 0.0, 1.0))) for k, v in alignment.items()}
    return {k: {"median": float(np.median(v)), "max": float(np.max(v))} for k, v in deg.items()}


def edge_importance(g: Graph, Y: torch.Tensor, fit, val, burn: int) -> np.ndarray:
    """Each edge's worth as Granger would measure it: how much the vertices' held-out energy rises when that edge
    alone is cut and every readout is re-solved without it. (m,), in the energy's units."""
    with torch.no_grad():
        base = float(energy(Y, g.forward(Y, fit, burn)["yhat"], val, burn))
        out = np.empty(g.spec.m)
        for j in range(g.spec.m):
            mask = torch.ones(g.spec.m)
            mask[j] = 0.0
            out[j] = float(energy(Y, g.forward(Y, fit, burn, mask=mask)["yhat"], val, burn)) - base
    return out


def count_parameters(g: Graph) -> dict:
    """Numbers learned by gradient (projections, embeddings) and solved in closed form (readouts; shared readouts
    count once). A readout sees 2 x states + 1 features (the ON/OFF pair of every state, and a constant) and predicts
    its node's own next state; a linear readout (mu = inf) sees its linear block only, states / 2 + 1."""
    nodes = lambda count: 1 if g.share else count
    seen = lambda units: units // 2 + 1 if g.mu is not None and math.isinf(g.mu) else 2 * units + 1
    vr = g.vertex_reservoirs[0]
    outputs = 1 if g.split else (g.spec.d if g.spec is not None else vr.U.shape[1] // 2)
    readouts = nodes(len(g.vertex_reservoirs)) * seen(vr.W.shape[0]) * outputs
    if g.spec is None:
        return {"gradient": 0, "readouts": int(readouts)}
    s, er = g.spec, g.edge_reservoirs[0]
    grad = s.m * ((1 if s.config == "diff" else 2) * s.r * s.d + 2 * s.rb * s.d)
    grad += {"free": 1, "pair": 2, "tied": 0, "diff": 0}[s.config] * s.m * s.d * s.k
    edge = nodes(s.m) * seen(er.W.shape[0]) * g.hops * s.k
    return {"gradient": int(grad), "readouts": int(readouts + edge)}
