"""Action as inference (Part 3, S7): commands chosen by lowering the energy over the ticks ahead.

Goals are priors on future senses: a preferred reading x* for some copies, weighted by W. A command has a prior too,
zero-mean with weight rho (what a push costs). With a linear model s' = F s + B u + c and Gaussian beliefs, the
predicted readings of the ticks ahead are linear in the commands, so the energy those ticks add,

    E(u) = sum_{k=1}^{H} || G s(t+k) - x* ||_W^2  +  sum_{k=0}^{H-1} || u(t+k) ||_rho^2,

is a quadratic in u(t), ..., u(t+H-1). (The prediction errors' own terms do not depend on the commands: under the model
their expected value is the innovations' variance whatever u is.) Its exact minimiser is the backward Riccati recursion
of linear-quadratic control, so "planning by lowering E over H ticks", applied one command at a time and replanned
each tick, is the receding-horizon LQ controller, and with H unbounded it is the LQ regulator. With the Kalman filter
for the beliefs and the true model it is LQG, optimal for this cost in a linear Gaussian world (the separation
principle). The graph does the same with its own model and its own filter (`nsp.pgraph_ss`).

Notation: the stage cost is s^T Qc s - 2 q^T s + u^T Rc u (+ a constant), with Qc = G^T W G and q = G^T W x*; the
policy at each step is u = -K s + k.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

from . import pgraph_ss as ss


def goal_terms(G: np.ndarray, W: np.ndarray, xstar: np.ndarray):
    """Qc and q of the stage cost ||G s - x*||_W^2 = s^T Qc s - 2 q^T s + const."""
    return G.T @ W @ G, G.T @ W @ xstar


class TankStructure:
    """F = Ablk + U W^T, where Ablk applies the matrix Wc to each of the first G blocks of N states (the tanks, every
    block the same recursion) and zero to the rest, and U, W (D, r) carry the low-rank remainder. A product with F then
    costs D^2 (N + r) rather than D^3: what makes planning with the graph's own model, hundreds of states, cheap."""

    def __init__(self, Wc: np.ndarray, G: int, U: np.ndarray, W: np.ndarray):
        self.Wc, self.G, self.N = Wc, G, Wc.shape[0]
        self.U, self.W = U, W

    def right(self, X: np.ndarray) -> np.ndarray:
        """X @ Ablk, X (r, D)."""
        GN = self.G * self.N
        out = np.zeros_like(X)
        out[:, :GN] = (X[:, :GN].reshape(len(X), self.G, self.N) @ self.Wc).reshape(len(X), GN)
        return out

    def left(self, X: np.ndarray) -> np.ndarray:
        """Ablk^T @ X, X (D, r)."""
        return self.right(X.T).T

    def dense(self) -> np.ndarray:
        D = self.U.shape[0]
        return self.right(np.eye(D)) + self.U @ self.W.T


def tank_structure(lg: ss.LinearGraph) -> TankStructure:
    """The graph's model `ss.model(lg)` as a `TankStructure`: Phi = [[A + B1 R, B2], [R, 0]] with A = I (x) Wc, so
    U = [[B1, B2], [I, 0]] and W^T = [[R, 0], [0, I]]."""
    S, Q, N = lg.S, lg.Q, lg.N
    Wc = lg.A[:N, :N]
    U = np.block([[lg.B1, lg.B2], [np.eye(Q), np.zeros((Q, Q))]])
    W = np.block([[lg.R.T, np.zeros((S, Q))], [np.zeros((Q, Q)), np.eye(Q)]])
    return TankStructure(Wc, S // N, U, W)


def _step(F, B, c, Qc, q, Rc, P, p, structure: TankStructure | None = None):
    """One step of the backward recursion: the policy (K, k) for a command followed by a value s^T P s - 2 p^T s, and
    the value one step earlier. With `structure` (F's `TankStructure`), F is never formed."""
    PB = P @ B
    Gm = Rc + B.T @ PB
    if structure is None:
        K = np.linalg.solve(Gm, PB.T @ F)
    else:
        K = np.linalg.solve(Gm, structure.right(PB.T) + (PB.T @ structure.U) @ structure.W.T)
    e = P @ c - p
    k = -np.linalg.solve(Gm, B.T @ e)
    if structure is None:
        Acl = F - B @ K
        Pn = Qc + K.T @ Rc @ K + Acl.T @ P @ Acl
        return K, k, 0.5 * (Pn + Pn.T), q - Acl.T @ e
    s = structure                                  # Acl = Ablk + [U, -B] [W, K^T]^T
    Ut, Wt = np.hstack([s.U, -B]), np.hstack([s.W, K.T])
    M = s.right(P) + (P @ Ut) @ Wt.T               # P Acl
    Pn = Qc + K.T @ Rc @ K + s.left(M) + Wt @ (Ut.T @ M)
    return K, k, 0.5 * (Pn + Pn.T), q - (s.left(e[:, None])[:, 0] + Wt @ (Ut.T @ e))


def backward(F, B, c, Qc, q, Rc, steps: int, structure: TankStructure | None = None) -> list:
    """The backward recursion from a terminal cost on the last state alone, `steps` steps: entry h - 1 is the policy
    (K, k) of a command with h ticks to go, the exact minimiser of their costs. One pass gives every horizon at once:
    the receding-horizon controller of horizon H uses entry H - 1 at every tick; an episode ending at a fixed tick uses
    the entry for its ticks to go."""
    P, p = Qc.copy(), q.copy()
    out = []
    for _ in range(steps):
        K, k, P, p = _step(F, B, c, Qc, q, Rc, P, p, structure)
        out.append((K, k))
    return out


def plan(F, B, c, Qc, q, Rc, horizon: int, structure: TankStructure | None = None):
    """The first command's policy (K, k) from minimising the stage costs of the next `horizon` ticks exactly (the
    receding-horizon controller): u(t) = -K s(t) + k, the last tick's state cost as the terminal cost."""
    return backward(F, B, c, Qc, q, Rc, horizon, structure)[-1]


def regulator(F, B, c, Qc, q, Rc):
    """The policy (K, k) with the horizon unbounded: K from the discrete algebraic Riccati equation, k from the fixed
    point of the linear term, (I - Acl^T) p = q - Acl^T P c with Acl = F - B K (stable). It is the policy that holds the
    best equilibrium (`equilibrium`) and regulates around it: optimal for the average cost per tick."""
    P = solve_discrete_are(F, B, Qc, Rc)
    P = 0.5 * (P + P.T)
    Gm = Rc + B.T @ P @ B
    K = np.linalg.solve(Gm, B.T @ P @ F)
    Acl = F - B @ K
    p = np.linalg.solve(np.eye(len(F)) - Acl.T, q - Acl.T @ (P @ c))
    k = -np.linalg.solve(Gm, B.T @ (P @ c - p))
    return K, k


def equilibrium(F, B, c, G, W, xstar, Rc):
    """The equilibrium (s, u) with s = F s + B u + c of least stage cost ||G s - x*||_W^2 + u^T Rc u."""
    M = np.linalg.solve(np.eye(len(F)) - F, np.column_stack([B, c]))
    Mu, m0 = M[:, :-1], M[:, -1]
    GM = G @ Mu
    u = -np.linalg.solve(GM.T @ W @ GM + Rc, GM.T @ W @ (G @ m0 - xstar))
    return Mu @ u + m0, u


# --------------------------------------------------------------------------------------------------- the graph's own form

def control_form(lg: ss.LinearGraph, actuated):
    """The graph's model as a controlled system in its state just before the commands of a tick enter:
    s(t) = [z(t) without u(t); x(t)], s(t+1) = F s(t) + B u(t) + c (+ noise), u the actuated copies' commands.
    The command of a tick enters its copy's tank at that tick (`teacher_forced`), so F = Phi, B = Phi [Bu; 0] on the
    actuated copies' columns, c = kappa."""
    Phi, kappa, _ = ss.model(lg)
    E = np.vstack([lg.Bu, np.zeros((lg.Q, lg.Q))])[:, list(actuated)]          # (D, m): a command's step into the state
    return Phi, Phi @ E, kappa, E


class GraphFilter:
    """The graph's own inference run one tick at a time, so commands can be chosen from it as they are needed: the
    Kalman filter of `pgraph_ss.kalman` with its gains precomputed (`pgraph_ss.gains`), the commands entering as
    they are chosen. `state` is s(t) of `control_form` after the readings of tick t."""

    def __init__(self, lg: ss.LinearGraph, sensed: np.ndarray, sigma2, prior: float, T: int, runs: int,
                 actuated, gains: list | None = None):
        self.lg, self.obs = lg, np.flatnonzero(sensed)
        self.Phi, self.kappa, _ = ss.model(lg)
        self.gains = gains if gains is not None else ss.gains(lg, sensed, sigma2, prior, T)   # data-free: reusable
        self.E = np.vstack([lg.Bu, np.zeros((lg.Q, lg.Q))])[:, list(actuated)]
        self.t, self.runs = 0, runs
        S = lg.S
        self.state = np.zeros((runs, S + lg.Q))
        self.state[:, S:] = lg.r0
        self.state[:, :S] = self.state[:, S:] @ lg.B1.T

    def observe(self, x_obs: np.ndarray) -> np.ndarray:
        """Take tick t's readings of the sensed copies (runs, observed); returns s(t)."""
        S = self.lg.S
        if self.t > 0:
            self.state = self.state @ self.Phi.T + self.kappa
        G = self.gains[min(self.t, len(self.gains) - 1)]
        self.state = self.state + (x_obs - self.state[:, S + self.obs]) @ G.T
        return self.state

    def command(self, u: np.ndarray):
        """Tick t's commands (runs, actuated) enter the tanks; the filter moves to tick t + 1."""
        self.state = self.state + u @ self.E.T
        self.t += 1


class TrueFilter:
    """The exact Kalman filter of the world (true model) one tick at a time, with known commands: `kalman_partial`'s
    recursion, its gains precomputed (they depend on time only)."""

    def __init__(self, Phi: np.ndarray, Gam: np.ndarray, Cobs: np.ndarray, Qn: np.ndarray, s2: float, P0: np.ndarray,
                 T: int, runs: int):
        self.Phi, self.Gam, self.C = Phi, Gam, Cobs
        self.gains, P = [], P0.copy()
        for _ in range(T):
            K = P @ Cobs.T @ np.linalg.inv(Cobs @ P @ Cobs.T + s2 * np.eye(len(Cobs)))
            self.gains.append(K)
            P = (np.eye(len(P)) - K @ Cobs) @ P
            P = Phi @ P @ Phi.T + Qn
            P = 0.5 * (P + P.T)
        self.t = 0
        self.state = np.zeros((runs, Phi.shape[0]))

    def observe(self, y_obs: np.ndarray) -> np.ndarray:
        self.state = self.state + (y_obs - self.state @ self.C.T) @ self.gains[self.t].T
        return self.state

    def command(self, u: np.ndarray):
        self.state = self.state @ self.Phi.T + u @ self.Gam.T
        self.t += 1
