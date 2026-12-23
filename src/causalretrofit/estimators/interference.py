"""Estimators that account for (or are evaluated under) network interference.
"""

from __future__ import annotations

import numpy as np

from .ate import Estimate
from .linear import ols


def mean_spill_weight(adj, inv_deg: np.ndarray) -> float:
    """c_bar = mean_j sum_{i in N(j)} 1/d_i: expected increase in sum_i S_i per treated unit."""
    c = adj @ inv_deg
    return float(np.mean(c))


def exposure_regression(y, z, S, X, degree, adj, inv_deg) -> Estimate:
    """Linear 1-hop exposure model with HC2 covariance (ignores network dependence)."""
    z = np.asarray(z, float)
    D = np.column_stack([np.ones_like(z), z, S, X, np.log1p(degree)])
    r = ols(y, D, cov="HC2")
    cbar = mean_spill_weight(adj, inv_deg)
    g = np.zeros(D.shape[1])
    g[1], g[2] = 1.0, cbar
    est = float(g @ r.coef)
    se = float(np.sqrt(g @ r.cov @ g))
    return Estimate(est, se, "exposure_regression",
                    {"b_direct": float(r.coef[1]), "b_spill": float(r.coef[2]), "cbar": cbar})


def hajek_overall_effect(y, z, n_treated_nbrs, degree, p: float) -> Estimate:
    """Per-voucher overall effect using the 1-hop 'no treated in closed neighborhood' exposure.
    """
    y = np.asarray(y, float)
    unexposed = (np.asarray(z) == 0) & (np.asarray(n_treated_nbrs) == 0)
    pi = (1 - p) ** (np.asarray(degree) + 1)
    if unexposed.sum() == 0:
        return Estimate(np.nan, np.nan, "hajek_overall_effect", {"n_unexposed": 0})
    w = 1.0 / pi[unexposed]
    mu0 = float(np.sum(w * y[unexposed]) / np.sum(w))
    p_hat = float(np.mean(z))
    est = (y.mean() - mu0) / p_hat
    ess = float(w.sum() ** 2 / np.sum(w**2))
    return Estimate(float(est), np.nan, "hajek_overall_effect",
                    {"mu0": mu0, "n_unexposed": int(unexposed.sum()), "ess": ess})


def two_hop_overlap(adj, p: float) -> dict[str, float]:
    """Diagnostics for a 2-hop exposure mapping: probability that no unit within two hops is treated."""
    import scipy.sparse as sp

    a = sp.csr_matrix(adj)
    reach = (a + a @ a).tocsr()
    reach.setdiag(0)
    reach.eliminate_zeros()
    size2 = np.asarray((reach > 0).sum(axis=1)).ravel() + 1
    pi2 = (1 - p) ** size2
    return {"median_2hop_size": float(np.median(size2)), "median_pi": float(np.median(pi2)),
            "expected_unexposed_units": float(pi2.sum()), "min_pi": float(pi2.min())}


def saturation_contrast(y, z, saturated, clusters) -> Estimate:
    """Per-voucher overall effect from a randomized saturation design with pure controls."""
    y = np.asarray(y, float)
    sat = np.asarray(saturated, float)
    D = np.column_stack([np.ones_like(sat), sat])
    r = ols(y, D, cov="CR1", clusters=clusters)
    s_hat = float(np.mean(np.asarray(z)[sat == 1]))
    est = r.coef[1] / s_hat
    se = r.se[1] / s_hat
    # direct and spillover-on-untreated contrasts inside the design
    zz = np.asarray(z).astype(bool)
    sat_b = sat.astype(bool)
    direct = y[sat_b & zz].mean() - y[sat_b & ~zz].mean()
    spill = y[sat_b & ~zz].mean() - y[~sat_b].mean()
    return Estimate(float(est), float(se), "saturation_contrast",
                    {"saturation_hat": s_hat, "direct_within": float(direct), "spill_untreated": float(spill)})
