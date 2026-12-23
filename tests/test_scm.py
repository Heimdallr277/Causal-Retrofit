"""Tests of the structural causal model and its ground-truth machinery."""

import numpy as np
import pytest

from causalretrofit.population import PopulationParams, make_population
from causalretrofit.scm import (
    SCMParams,
    StructuralModel,
    bernoulli,
    ground_truth_bernoulli,
    saturation_design,
)


def brute_force_flip(model, z, e1, e2):
    n = model.n
    y1, y0 = np.zeros(n, int), np.zeros(n, int)
    for i in range(n):
        zz = z.copy()
        zz[i] = 1
        y1[i] = model.outcomes(zz, e1, e2)["y"][i]
        zz[i] = 0
        y0[i] = model.outcomes(zz, e1, e2)["y"][i]
    return y1, y0


def test_flip_outcomes_match_brute_force(small_model):
    rng = np.random.default_rng(0)
    for _ in range(3):
        e1, e2 = small_model.draw_noise(rng)
        z = bernoulli(small_model.n, 0.3, rng).astype(float)
        f1, f0 = small_model.flip_outcomes(z, e1, e2)
        b1, b0 = brute_force_flip(small_model, z, e1, e2)
        assert np.array_equal(f1, b1)
        assert np.array_equal(f0, b0)


def test_monotone_in_assignment(small_model):
    rng = np.random.default_rng(1)
    e1, e2 = small_model.draw_noise(rng)
    for _ in range(20):
        z = bernoulli(small_model.n, 0.25, rng)
        z_more = np.maximum(z, bernoulli(small_model.n, 0.25, rng))
        y = small_model.outcomes(z, e1, e2)["y"]
        y_more = small_model.outcomes(z_more, e1, e2)["y"]
        assert np.all(y_more >= y)


def test_no_interference_when_theta_delta_zero(small_pop):
    m = StructuralModel(small_pop, SCMParams(theta=0.0, delta=0.0))
    rng = np.random.default_rng(2)
    e1, e2 = m.draw_noise(rng)
    z = bernoulli(m.n, 0.4, rng)
    f1, f0 = m.flip_outcomes(z, e1, e2)
    y1 = m.outcomes(np.ones(m.n), e1, e2)["y"]
    y0 = m.outcomes(np.zeros(m.n), e1, e2)["y"]
    assert np.array_equal(f1, y1) and np.array_equal(f0, y0)


def test_ground_truth_decomposition(small_model):
    rng = np.random.default_rng(4)
    e1, e2 = small_model.draw_noise(rng)
    gt = ground_truth_bernoulli(small_model, e1, e2, 0.2, 300, np.random.default_rng(5))
    # OE/p = EATE + SE0/p holds draw by draw (law of total expectation within each draw)
    assert gt["per_voucher"] == pytest.approx(gt["EATE"] + gt["SE0"] / 0.2, abs=0.03)
    assert gt["SE0"] >= 0  # monotone model with positive spillover parameters


def test_meanfield_close_to_monte_carlo_without_contagion(small_pop):
    m = StructuralModel(small_pop, SCMParams(theta=2.0, delta=0.0))
    rng = np.random.default_rng(6)
    E1, E2 = m.draw_noise(rng, reps=4000)
    z = bernoulli(m.n, 0.3, rng)
    mf = m.expected_meanfield(z)
    mc = m.expected_mc(z, E1, E2)
    # without contagion the mean-field formula is exact up to Monte Carlo error
    assert np.max(np.abs(mf - mc)) < 0.03


def test_saturation_design_arms(small_pop):
    rng = np.random.default_rng(7)
    z, sat = saturation_design(small_pop.network.clusters, 0.5, 0.5, rng)
    assert z[sat == 0].sum() == 0
    assert 0 < sat.mean() < 1


@pytest.mark.parametrize("topology", ["spatial", "sbm", "small_world", "scale_free", "erdos_renyi"])
def test_topologies_have_target_degree(topology):
    pop = make_population(PopulationParams(n=600, block_size=30, topology=topology), np.random.default_rng(8))
    net = pop.network
    assert net.adj.shape == (600, 600)
    assert abs(net.degree.mean() - 8.0) < 1.0
    assert (net.adj != net.adj.T).nnz == 0
    assert net.adj.diagonal().sum() == 0
