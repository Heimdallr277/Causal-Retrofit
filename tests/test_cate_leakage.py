"""Leakage checks for out-of-fold CATE priorities used in targeting evaluation."""

import numpy as np
import pytest
from sklearn.base import clone

from causalretrofit.estimators.ate import aipw_scores, crossfit_nuisances, make_folds
from causalretrofit.estimators.cate import default_final_learner, dr_learner, foldwise_targeting


def _data(n=600, seed=0, heterogeneity=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    z = rng.binomial(1, 0.5, n).astype(float)
    tau = 0.1 * heterogeneity * X[:, 0]
    p = 1 / (1 + np.exp(-(-0.3 + 0.5 * X[:, 1] + (0.4 + tau) * z)))
    y = rng.binomial(1, p).astype(float)
    groups = np.repeat(np.arange(n // 6), 6)
    return y, z, X, groups


def _leaky_oof(y, z, X, rng, k, groups):
    """The previous procedure: cross-fitted nuisances on all data, then a cross-fitted second stage."""
    folds = make_folds(y.size, k, rng, groups)
    phi = aipw_scores(y, z, crossfit_nuisances(y, z, X, folds, known_propensity=0.5))
    tau = np.zeros_like(y)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        tau[te] = clone(default_final_learner()).fit(X[tr], phi[tr]).predict(X[te])
    return tau, folds


def test_priorities_do_not_depend_on_own_fold_outcomes():
    y, z, X, groups = _data()
    base = dr_learner(y, z, X, np.random.default_rng(7), k=3, known_propensity=0.5, groups=groups)
    folds = base["folds"]
    y2 = y.copy()
    y2[folds == 0] = 1 - y2[folds == 0]           # rewrite every outcome in fold 0
    alt = dr_learner(y2, z, X, np.random.default_rng(7), k=3, known_propensity=0.5, groups=groups)
    assert np.array_equal(alt["folds"], folds)
    np.testing.assert_allclose(alt["tau_oof"][folds == 0], base["tau_oof"][folds == 0], rtol=0, atol=1e-12)
    assert not np.allclose(alt["tau_oof"][folds != 0], base["tau_oof"][folds != 0])


def test_leakage_check_detects_the_non_nested_procedure():
    y, z, X, groups = _data()
    tau, folds = _leaky_oof(y, z, X, np.random.default_rng(7), 3, groups)
    y2 = y.copy()
    y2[folds == 0] = 1 - y2[folds == 0]
    tau2, folds2 = _leaky_oof(y2, z, X, np.random.default_rng(7), 3, groups)
    assert np.array_equal(folds, folds2)
    assert np.max(np.abs(tau2[folds == 0] - tau[folds == 0])) > 1e-6


@pytest.mark.slow
def test_foldwise_autoc_centered_without_heterogeneity():
    """With no effect heterogeneity the honest AUTOC is centered at zero."""
    qs = np.linspace(0.1, 1.0, 10)
    vals = []
    for s in range(24):
        y, z, X, groups = _data(n=480, seed=100 + s, heterogeneity=0.0)
        r = dr_learner(y, z, X, np.random.default_rng(s), k=3, known_propensity=0.5, groups=groups)
        vals.append(foldwise_targeting(r["tau_oof"], r["scores"], r["folds"], qs)["AUTOC"])
    vals = np.array(vals)
    assert abs(vals.mean()) < 3 * vals.std(ddof=1) / np.sqrt(vals.size)
