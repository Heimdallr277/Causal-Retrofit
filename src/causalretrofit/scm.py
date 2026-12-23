r"""Structural causal model of two-stage retrofit adoption with network interference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.special import expit

from .population import COVARIATES, Population


@dataclass(frozen=True)
class SCMParams:
    alpha1: float = -3.1
    alpha2: float = -3.4
    beta_income: float = 0.30
    beta_heat: float = 0.30
    beta_apartment: float = -0.50
    beta_age: float = -0.25
    beta_attitude: float = 0.70
    tau0: float = 1.20
    tau_heat: float = 0.35
    tau_low: float = 0.45
    tau_apartment: float = -0.55
    tau_age: float = -0.20
    theta: float = 0.0
    delta: float = 0.0
    use_block_shock: bool = True

    def with_(self, **kw) -> SCMParams:
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def beta(self) -> np.ndarray:
        # order follows COVARIATES = (income, low_income, heat_demand, apartment, age)
        return np.array([self.beta_income, 0.0, self.beta_heat, self.beta_apartment, self.beta_age])

    @property
    def gamma(self) -> np.ndarray:
        return np.array([0.0, self.tau_low, self.tau_heat, self.tau_apartment, self.tau_age])


def logistic_noise(rng: np.random.Generator, shape) -> np.ndarray:
    u = rng.random(shape)
    u = np.clip(u, 1e-12, 1 - 1e-12)
    return np.log(u) - np.log1p(-u)


class StructuralModel:
    """Potential-outcome engine for a fixed population and parameter vector."""

    def __init__(self, pop: Population, params: SCMParams):
        assert len(COVARIATES) == pop.X.shape[1]
        self.pop = pop
        self.params = params
        self.adj = pop.network.adj
        self.inv_deg = pop.network.inv_degree
        self.src, self.dst = pop.network.edges
        X = pop.X
        base = X @ params.beta + params.beta_attitude * pop.attitude
        if params.use_block_shock:
            base = base + pop.block_shock
        self.eta1 = params.alpha1 + base
        self.eta2 = params.alpha2 + base
        self.tau = np.maximum(0.0, params.tau0 + X @ params.gamma)
        self.theta = float(params.theta)
        self.delta = float(params.delta)

    @property
    def n(self) -> int:
        return self.pop.n

    # ------------------------------------------------------------------ noise
    def draw_noise(self, rng: np.random.Generator, reps: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        shape = (self.n,) if reps is None else (reps, self.n)
        return logistic_noise(rng, shape), logistic_noise(rng, shape)

    # ------------------------------------------------------------- exposures
    def frac_treated(self, z: np.ndarray) -> np.ndarray:
        """S_i(z): fraction of contacts treated. Works for z of shape (n,) or (R, n)."""
        z = np.asarray(z, dtype=float)
        if z.ndim == 1:
            return (self.adj @ z) * self.inv_deg
        return (self.adj @ z.T).T * self.inv_deg

    def count_neighbors(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if v.ndim == 1:
            return self.adj @ v
        return (self.adj @ v.T).T

    # --------------------------------------------------------------- outcomes
    def outcomes(self, z: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> dict[str, np.ndarray]:
        """Realized outcomes for assignment(s) ``z`` and error draw(s) ``(e1, e2)``.

        Shapes broadcast: z (n,) or (R, n); e1/e2 (n,) or (R, n).
        """
        z = np.asarray(z, dtype=float)
        if z.ndim == 1 and np.ndim(e1) == 2:
            z = np.broadcast_to(z, np.shape(e1))
        S = self.frac_treated(z)
        y1 = (self.eta1 + self.tau * z + self.theta * S + e1) > 0
        M = self.count_neighbors(y1)
        y2 = (self.eta2 + self.delta * M + e2) > 0
        y = y1 | y2
        return {"y": y.astype(np.int8), "y1": y1.astype(np.int8), "S": S, "M": M}

    def flip_outcomes(self, z: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact individual-flip potential outcomes for a single assignment and error draw.
        """
        z = np.asarray(z, dtype=float)
        S = self.frac_treated(z)
        src, dst = self.src, self.dst          # dst is a contact of src
        base_j = self.eta1[dst] + self.tau[dst] * z[dst] + e1[dst]
        S_j_wo_i = S[dst] - z[src] * self.inv_deg[dst]
        out = []
        for v in (1.0, 0.0):
            y1_j = (base_j + self.theta * (S_j_wo_i + v * self.inv_deg[dst])) > 0
            M_i = np.bincount(src, weights=y1_j, minlength=self.n)
            y1_i = (self.eta1 + self.tau * v + self.theta * S + e1) > 0
            y2_i = (self.eta2 + self.delta * M_i + e2) > 0
            out.append((y1_i | y2_i).astype(np.int8))
        return out[0], out[1]

    # ----------------------------------------------------- expected outcomes
    def expected_meanfield(self, z: np.ndarray, use_latent: bool = True) -> np.ndarray:
        """Mean-field approximation of P(Y_i(z)=1) integrating out logistic errors.
        """
        z = np.asarray(z, dtype=float)
        S = self.frac_treated(z)
        p1 = expit(self.eta1 + self.tau * z + self.theta * S)
        EM = self.count_neighbors(p1)
        p2 = expit(self.eta2 + self.delta * EM)
        return p1 + (1 - p1) * p2

    def expected_mc(self, z: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
        """Exact simulator averaged over error draws of shape (R, n): returns P_i estimates."""
        return self.outcomes(z, e1, e2)["y"].mean(axis=0)

    def direct_effect_prob(self) -> np.ndarray:
        """Unit-level stage-1 direct effect on the probability scale with no treated contacts."""
        return expit(self.eta1 + self.tau) - expit(self.eta1)


# ---------------------------------------------------------------------------
# Ground-truth estimands under a randomized design
# ---------------------------------------------------------------------------

def bernoulli(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(n) < p).astype(np.int8)


def saturation_design(clusters: np.ndarray, saturation: float, treated_cluster_share: float,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two-stage randomized saturation design.
    """
    labels = np.unique(clusters)
    sat = rng.random(labels.size) < treated_cluster_share
    if sat.all() or (~sat).all():  # guarantee both arms are present
        k = rng.integers(labels.size)
        sat[:] = ~sat[k] if sat.all() else sat
        sat[k] = not sat[k]
    sat_map = dict(zip(labels.tolist(), sat.tolist()))
    unit_sat = np.array([sat_map[c] for c in clusters.tolist()], dtype=bool)
    z = (unit_sat & (rng.random(clusters.size) < saturation)).astype(np.int8)
    return z, unit_sat.astype(np.int8)


def ground_truth_bernoulli(model: StructuralModel, e1: np.ndarray, e2: np.ndarray, p: float,
                           draws: int, rng: np.random.Generator) -> dict[str, float]:
    """Finite-population estimands for a Bernoulli(p) design and fixed errors.
    """
    n = model.n
    y_zero = model.outcomes(np.zeros(n), e1, e2)["y"].astype(float)
    sum_y1 = np.zeros(n)
    sum_y0 = np.zeros(n)
    sum_y = np.zeros(n)
    eate_d, oe_d = np.empty(draws), np.empty(draws)
    base = float(np.mean(y_zero))
    for k in range(draws):
        z = bernoulli(n, p, rng)
        y_if1, y_if0 = model.flip_outcomes(z, e1, e2)
        y_obs = np.where(z == 1, y_if1, y_if0)
        sum_y1 += y_if1
        sum_y0 += y_if0
        sum_y += y_obs
        eate_d[k] = np.mean(y_if1 - y_if0)
        oe_d[k] = np.mean(y_obs) - base
    m1, m0, my = sum_y1 / draws, sum_y0 / draws, sum_y / draws
    eate = float(np.mean(m1 - m0))
    oe = float(np.mean(my) - np.mean(y_zero))
    se0 = float(np.mean(m0) - np.mean(y_zero))
    return {
        "p": p,
        "draws": draws,
        "baseline_rate": float(np.mean(y_zero)),
        "mean_outcome": float(np.mean(my)),
        "EATE": eate,
        "OE": oe,
        "SE0": se0,
        "per_voucher": oe / p,
        "multiplier": (oe / p) / eate if eate > 0 else np.nan,
        # Monte Carlo standard errors of the truths (draws are independent assignments)
        "EATE_mc_se": float(eate_d.std(ddof=1) / np.sqrt(draws)),
        "per_voucher_mc_se": float(oe_d.std(ddof=1) / np.sqrt(draws) / p),
    }


