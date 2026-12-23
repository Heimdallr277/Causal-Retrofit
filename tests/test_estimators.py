"""Numerical tests of estimators against known truths and reference implementations."""

import numpy as np
import pytest

from causalretrofit.estimators.ate import aipw, diff_in_means, ipw_hajek, lin_adjusted
from causalretrofit.estimators.cate import rate_metrics, toc_curve
from causalretrofit.estimators.interference import hajek_overall_effect, saturation_contrast
from causalretrofit.estimators.linear import anderson_rubin_ci, ols, tsls


def _linear_dgp(n=4000, seed=0, confounded=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    e = 1 / (1 + np.exp(-(0.8 * X[:, 0] - 0.5 * X[:, 1]))) if confounded else np.full(n, 0.4)
    z = (rng.random(n) < e).astype(float)
    tau = 1.0 + 0.5 * X[:, 2]
    y = 2 * X[:, 0] + X[:, 1] + tau * z + rng.normal(size=n)
    return y, z, X, e


def test_rct_estimators_unbiased():
    ests = {"dim": [], "lin": [], "ipw": []}
    for s in range(60):
        y, z, X, e = _linear_dgp(seed=s)
        ests["dim"].append(diff_in_means(y, z).est)
        ests["lin"].append(lin_adjusted(y, z, X).est)
        ests["ipw"].append(ipw_hajek(y, z, e=e).est)
    for k, v in ests.items():
        assert abs(np.mean(v) - 1.0) < 0.03, k


def test_aipw_corrects_observed_confounding():
    y, z, X, e = _linear_dgp(n=6000, seed=1, confounded=True)
    naive = diff_in_means(y, z).est
    dr = aipw(y, z, X, np.random.default_rng(0), k=2)
    assert abs(naive - 1.0) > 0.5            # confounding is real
    assert abs(dr.est - 1.0) < 3 * dr.se + 0.05


def test_ols_matches_numpy_lstsq_and_hc2_positive():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(500), rng.normal(size=(500, 2))])
    y = X @ np.array([1.0, 2.0, -1.0]) + rng.normal(size=500)
    r = ols(y, X, cov="HC2")
    assert np.allclose(r.coef, np.linalg.lstsq(X, y, rcond=None)[0])
    assert np.all(r.se > 0)


def test_cr1_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(40), 25)
    X = np.column_stack([np.ones(g.size), rng.normal(size=g.size)])
    y = X @ np.array([0.5, 1.0]) + rng.normal(size=40)[g] + rng.normal(size=g.size)
    r = ols(y, X, cov="CR1", clusters=g)
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g})
    assert np.allclose(r.se, ref.bse, rtol=1e-8)


def test_tsls_matches_linearmodels():
    lm = pytest.importorskip("linearmodels.iv")
    rng = np.random.default_rng(4)
    n, g = 1500, np.repeat(np.arange(100), 15)
    inst = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.6 * inst + 0.5 * u + rng.normal(size=n)
    w = rng.normal(size=n)
    y = 1.5 * d + 0.3 * w + u
    W = np.column_stack([np.ones(n), w])
    r = tsls(y, d, inst, W, cov="CR1", clusters=g)
    ref = lm.IV2SLS(y, W, d, inst).fit(cov_type="clustered", clusters=g, debiased=False)
    assert r.coef[0] == pytest.approx(ref.params.iloc[-1], rel=1e-10)
    # linearmodels' default clustered SE applies no small-sample factor; CR1 = G/(G-1) * (N-1)/(N-K)
    G, k = 100, 3
    adj = np.sqrt(G / (G - 1) * (n - 1) / (n - k))
    assert r.se[0] == pytest.approx(ref.std_errors.iloc[-1] * adj, rel=1e-6)


def test_anderson_rubin_contains_truth_and_estimate():
    rng = np.random.default_rng(5)
    n = 2000
    inst = rng.normal(size=n)
    u = rng.normal(size=n)
    d = 0.3 * inst + 0.5 * u + rng.normal(size=n)
    y = 1.0 * d + u
    W = np.ones((n, 1))
    cl = np.arange(n) // 10
    ar = anderson_rubin_ci(y, d, inst, W, cl, np.linspace(-2, 4, 1201))
    b = tsls(y, d, inst, W, cov="CR1", clusters=cl).coef[0]
    assert ar["lower"] <= 1.0 <= ar["upper"]
    assert ar["lower"] <= b <= ar["upper"]


def test_hajek_overall_effect_without_interference():
    """With no interference the exposure estimator targets the ordinary ATE (up to Hájek bias)."""
    from causalretrofit.population import PopulationParams, make_population
    from causalretrofit.scm import SCMParams, StructuralModel, bernoulli, ground_truth_bernoulli

    pop = make_population(PopulationParams(n=3000, topology="small_world"), np.random.default_rng(6))
    m = StructuralModel(pop, SCMParams())
    e1, e2 = m.draw_noise(np.random.default_rng(7))
    gt = ground_truth_bernoulli(m, e1, e2, 0.2, 200, np.random.default_rng(8))
    rng = np.random.default_rng(9)
    vals = []
    for _ in range(150):
        z = bernoulli(m.n, 0.2, rng)
        y = m.outcomes(z, e1, e2)["y"]
        vals.append(hajek_overall_effect(y, z, m.count_neighbors(z), pop.network.degree, 0.2).est)
    assert abs(np.mean(vals) - gt["per_voucher"]) < 0.02


def test_saturation_contrast_recovers_effect_without_leakage():
    rng = np.random.default_rng(10)
    clusters = np.repeat(np.arange(200), 20)
    est = []
    for _ in range(100):
        sat_c = rng.random(200) < 0.5
        sat = sat_c[clusters].astype(int)
        z = (sat == 1) & (rng.random(clusters.size) < 0.3)
        # partial interference: outcome rises with share treated in own cluster
        share = np.bincount(clusters, weights=z)[clusters] / 20
        y = (rng.random(clusters.size) < 0.1 + 0.1 * z + 0.2 * share).astype(float)
        est.append(saturation_contrast(y, z.astype(int), sat, clusters).est)
    # per-voucher overall effect = 0.1 (direct) + 0.2 (spillover per unit of share / saturation)
    assert np.mean(est) == pytest.approx(0.3, abs=0.02)


def test_toc_and_rate_perfect_and_random_priorities():
    rng = np.random.default_rng(11)
    tau = rng.normal(size=5000)
    scores = tau + rng.normal(scale=0.1, size=5000)
    good = rate_metrics(tau, scores)["AUTOC"]
    rand = rate_metrics(rng.random(5000), scores)["AUTOC"]
    assert good > 0.5 and abs(rand) < 0.1
    toc = toc_curve(tau, scores, np.array([1.0]))
    assert toc["toc"][0] == pytest.approx(0.0, abs=1e-12)


def test_closed_form_anderson_rubin_matches_grid_inversion():
    from causalretrofit.estimators.linear import anderson_rubin_closed_form, reduced_form_first_stage

    rng = np.random.default_rng(9)
    n = 1500
    cl = np.arange(n) // 15
    inst = rng.binomial(1, 0.5, n // 15).repeat(15).astype(float)
    u = rng.normal(size=n)
    d = 0.25 * inst + 0.4 * u + rng.normal(size=n)
    y = 0.8 * d + u
    W = np.column_stack([np.ones(n), rng.normal(size=n)])
    grid = np.linspace(-3, 5, 3201)
    ar_grid = anderson_rubin_ci(y, d, inst, W, cl, grid)
    j = reduced_form_first_stage(y, d, inst, W, cl)
    ar = anderson_rubin_closed_form(j["rf"], j["fs"], j["V"])
    assert ar["type"] == "bounded"
    assert abs(ar["lower"] - ar_grid["lower"]) < 2 * (grid[1] - grid[0])
    assert abs(ar["upper"] - ar_grid["upper"]) < 2 * (grid[1] - grid[0])
    rf = ols(y, np.column_stack([inst, W]), cov="CR1", clusters=cl)
    assert np.isclose(np.sqrt(j["V"][0, 0]), rf.se[0])


def test_tf_critical_values():
    from causalretrofit.estimators.linear import tf_critical_value

    assert tf_critical_value(200.0) == 1.96
    assert np.isclose(tf_critical_value(11.766), 3.161)
    assert 3.161 < tf_critical_value(11.5) < 3.234
    assert np.isnan(tf_critical_value(5.0))
