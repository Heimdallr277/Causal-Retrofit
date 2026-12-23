"""Average-treatment-effect estimators for binary treatments (no-interference targets).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from .linear import ols


@dataclass
class Estimate:
    est: float
    se: float = np.nan
    name: str = ""
    extra: dict | None = None

    def ci(self, z: float = 1.959963984540054) -> tuple[float, float]:
        return self.est - z * self.se, self.est + z * self.se


def diff_in_means(y: np.ndarray, z: np.ndarray) -> Estimate:
    """Difference in means with the conservative Neyman variance."""
    y = np.asarray(y, float)
    z = np.asarray(z).astype(bool)
    y1, y0 = y[z], y[~z]
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / y1.size + y0.var(ddof=1) / y0.size)
    return Estimate(float(est), float(se), "diff_in_means")


def lin_adjusted(y: np.ndarray, z: np.ndarray, X: np.ndarray) -> Estimate:
    """Regression adjustment with treatment-by-centerd-covariate interactions (Lin, 2013), HC2 SE."""
    X = np.asarray(X, float)
    Xc = X - X.mean(axis=0)
    z = np.asarray(z, float)
    D = np.column_stack([np.ones_like(z), z, Xc, Xc * z[:, None]])
    r = ols(y, D, cov="HC2")
    return Estimate(float(r.coef[1]), float(r.se[1]), "lin_adjusted")


def ols_adjusted(y: np.ndarray, z: np.ndarray, X: np.ndarray) -> Estimate:
    """Additive OLS adjustment (no interactions), HC2 SE. Biased under effect heterogeneity
    combined with confounding; included as the 'default practice' comparator."""
    z = np.asarray(z, float)
    D = np.column_stack([np.ones_like(z), z, np.asarray(X, float)])
    r = ols(y, D, cov="HC2")
    return Estimate(float(r.coef[1]), float(r.se[1]), "ols_adjusted")


def _fit_propensity(X: np.ndarray, z: np.ndarray) -> np.ndarray:
    m = LogisticRegression(C=1e4, max_iter=2000)
    m.fit(X, z)
    return m.predict_proba(X)[:, 1]


def ipw_hajek(y: np.ndarray, z: np.ndarray, X: np.ndarray | None = None,
              e: np.ndarray | None = None, clip: float = 1e-3) -> Estimate:
    """Hájek (normalized) inverse-probability weighting.
    """
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    if e is None:
        e = _fit_propensity(X, z)
    e = np.clip(e, clip, 1 - clip)
    w1, w0 = z / e, (1 - z) / (1 - e)
    mu1 = np.sum(w1 * y) / np.sum(w1)
    mu0 = np.sum(w0 * y) / np.sum(w0)
    n = y.size
    psi = w1 * (y - mu1) / np.mean(w1) - w0 * (y - mu0) / np.mean(w0)
    se = np.sqrt(np.var(psi, ddof=1) / n)
    ess = np.sum(w1) ** 2 / np.sum(w1**2) + np.sum(w0) ** 2 / np.sum(w0**2)
    return Estimate(float(mu1 - mu0), float(se), "ipw_hajek",
                    {"min_e": float(e.min()), "max_e": float(e.max()), "ess": float(ess)})


def default_learners(seed: int = 0):
    """Gradient-boosting nuisance learners (moderately regularized)."""
    outcome = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.08, max_leaf_nodes=8,
                                            min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    propensity = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08, max_leaf_nodes=8,
                                                min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    return outcome, propensity


def make_folds(n: int, k: int, rng: np.random.Generator, groups: np.ndarray | None = None) -> np.ndarray:
    """Fold labels; with ``groups`` whole groups are kept in the same fold (cluster cross-fitting)."""
    if groups is None:
        return rng.permutation(np.arange(n) % k)
    labels = np.unique(groups)
    g_fold = dict(zip(labels.tolist(), rng.permutation(np.arange(labels.size) % k).tolist()))
    return np.array([g_fold[g] for g in groups.tolist()])


def crossfit_nuisances(y: np.ndarray, z: np.ndarray, X: np.ndarray, folds: np.ndarray,
                       outcome_learner=None, propensity_learner=None,
                       known_propensity: np.ndarray | None = None,
                       clip: float = 0.01) -> dict[str, np.ndarray]:
    """Cross-fitted outcome regressions mu0, mu1 and propensity e (Chernozhukov et al., 2018)."""
    y = np.asarray(y, float)
    z = np.asarray(z).astype(int)
    n = y.size
    if outcome_learner is None or propensity_learner is None:
        o, p = default_learners()
        outcome_learner = outcome_learner or o
        propensity_learner = propensity_learner or p
    mu0, mu1, e = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        for arm, target in ((0, mu0), (1, mu1)):
            idx = tr & (z == arm)
            m = clone(outcome_learner).fit(X[idx], y[idx])
            target[te] = m.predict(X[te])
        if known_propensity is None:
            pm = clone(propensity_learner).fit(X[tr], z[tr])
            e[te] = pm.predict_proba(X[te])[:, 1]
    if known_propensity is not None:
        e = np.asarray(known_propensity, float) * np.ones(n)
    return {"mu0": mu0, "mu1": mu1, "e": np.clip(e, clip, 1 - clip)}


def aipw_scores(y: np.ndarray, z: np.ndarray, nuis: dict[str, np.ndarray]) -> np.ndarray:
    """Doubly robust (AIPW) pseudo-outcomes Γ_i whose mean is the ATE."""
    mu0, mu1, e = nuis["mu0"], nuis["mu1"], nuis["e"]
    return mu1 - mu0 + z * (y - mu1) / e - (1 - z) * (y - mu0) / (1 - e)


def aipw(y: np.ndarray, z: np.ndarray, X: np.ndarray, rng: np.random.Generator, k: int = 2,
         known_propensity: np.ndarray | None = None, groups: np.ndarray | None = None,
         outcome_learner=None, propensity_learner=None) -> Estimate:
    """Cross-fitted AIPW / DML estimator of the ATE with influence-function SE."""
    folds = make_folds(len(y), k, rng, groups)
    nuis = crossfit_nuisances(y, z, X, folds, outcome_learner, propensity_learner, known_propensity)
    g = aipw_scores(np.asarray(y, float), np.asarray(z, float), nuis)
    if groups is None:
        se = np.std(g, ddof=1) / np.sqrt(g.size)
    else:  # cluster-robust variance of the mean of scores
        _, inv = np.unique(groups, return_inverse=True)
        s = np.bincount(inv, weights=g - g.mean())
        G = s.size
        se = np.sqrt(G / (G - 1) * np.sum(s**2)) / g.size
    return Estimate(float(g.mean()), float(se), "aipw", {"scores": g, "nuisances": nuis, "folds": folds})


def logit_safe(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(p, eps, 1 - eps))


__all__ = ["Estimate", "diff_in_means", "lin_adjusted", "ols_adjusted", "ipw_hajek", "aipw",
           "aipw_scores", "crossfit_nuisances", "make_folds", "default_learners", "expit", "logit_safe"]
