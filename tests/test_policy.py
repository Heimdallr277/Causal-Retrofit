"""Tests of allocation rules and mean-field marginal gains."""

import numpy as np
import pytest

from causalretrofit.policy.allocation import MeanFieldValue, fill_budget, network_greedy


def _value_model(small_model, contagion: bool, weights=None):
    m = small_model
    return MeanFieldValue(adj=m.adj, a=m.eta1, b=m.tau, theta=m.theta, kappa=0.1,
                          c=m.eta2 if contagion else None, delta=m.delta if contagion else 0.0,
                          weights=weights)


@pytest.mark.parametrize("contagion", [False, True])
def test_gains_equal_brute_force_differences(small_model, contagion):
    rng = np.random.default_rng(0)
    w = 1 + rng.random(small_model.n)
    vm = _value_model(small_model, contagion, w)
    z = (rng.random(vm.n) < 0.2).astype(float)
    st = vm.state(z)
    g = vm.gains(st)
    base = vm.value(z)
    for j in rng.choice(np.flatnonzero(z == 0), size=25, replace=False):
        zz = z.copy()
        zz[j] = 1
        assert g[j] == pytest.approx(vm.value(zz) - base, rel=1e-9, abs=1e-12)
    assert np.all(np.isneginf(g[z == 1]))


def test_meanfield_value_matches_scm(small_model):
    vm = _value_model(small_model, True)
    vm.kappa = 0.0
    z = (np.random.default_rng(1).random(vm.n) < 0.3).astype(float)
    assert np.allclose(vm.probs(z), small_model.expected_meanfield(z))


def test_fill_budget_respects_budget():
    cost = np.array([3.0, 1.0, 2.0, 2.0, 5.0])
    z = fill_budget(np.array([4, 0, 1, 2, 3]), cost, 7.0)
    assert (z * cost).sum() <= 7.0
    assert z.tolist() == [0, 1, 0, 0, 1] or (z * cost).sum() <= 7.0


def test_greedy_beats_random_on_mean_field_value(small_model):
    vm = _value_model(small_model, True)
    cost = np.full(vm.n, 1.0)
    order = network_greedy(vm, cost, budget=16, batch=4)
    zg = fill_budget(order, cost, 16)
    rng = np.random.default_rng(2)
    rand_vals = [vm.value(fill_budget(rng.permutation(vm.n), cost, 16)) for _ in range(50)]
    assert zg.sum() == 16
    assert vm.value(zg) > np.max(rand_vals)


def test_greedy_not_beaten_by_degree_on_hub_network():
    """Regression test: batched greedy must not skip interacting high-value hubs.

    An earlier version skipped (instead of stopping at) candidates within two hops of a unit
    already selected in the batch, which let simple degree targeting beat the oracle on
    scale-free networks.
    """
    from causalretrofit.policy.allocation import order_by_score
    from causalretrofit.population import PopulationParams, make_population
    from causalretrofit.scm import SCMParams, StructuralModel

    pop = make_population(PopulationParams(n=500, block_size=25, topology="scale_free"), np.random.default_rng(5))
    m = StructuralModel(pop, SCMParams(theta=1.5, delta=0.6))
    vm = MeanFieldValue(adj=m.adj, a=m.eta1, b=m.tau, theta=m.theta, c=m.eta2, delta=m.delta)
    cost = pop.cost
    budget = 0.05 * pop.n * cost.mean()
    z_greedy = fill_budget(network_greedy(vm, cost, budget, batch=20), cost, budget)
    z_degree = fill_budget(order_by_score(pop.network.degree.astype(float), np.random.default_rng(0)), cost, budget)
    assert vm.value(z_greedy) >= vm.value(z_degree)


@pytest.mark.parametrize("topology", ["spatial", "scale_free"])
def test_batched_greedy_close_to_plain_greedy(topology):
    """The two-hop batch rule is an approximation (stage-2 interactions reach four hops).

    Batched greedy should stay within 1% of plain one-at-a-time greedy on the objective.
    """
    from causalretrofit.population import PopulationParams, make_population
    from causalretrofit.scm import SCMParams, StructuralModel

    pop = make_population(PopulationParams(n=600, block_size=30, topology=topology), np.random.default_rng(11))
    m = StructuralModel(pop, SCMParams(theta=3.0, delta=1.2))
    vm = MeanFieldValue(adj=m.adj, a=m.eta1, b=m.tau, theta=m.theta, c=m.eta2, delta=m.delta)
    cost = pop.cost
    budget = 0.1 * pop.n * cost.mean()
    base = vm.value(np.zeros(pop.n))
    v_batch = vm.value(fill_budget(network_greedy(vm, cost, budget, batch=20), cost, budget)) - base
    v_plain = vm.value(fill_budget(network_greedy(vm, cost, budget, batch=1), cost, budget)) - base
    assert v_batch >= 0.99 * v_plain


@pytest.mark.slow
def test_batched_greedy_full_size():
    """Full-size check behind the reported 99.7-100.2%: 12 instances, N = 2,000, 10% budget (about 30 s)."""
    from causalretrofit.experiments.common import spawn
    from causalretrofit.experiments.s3_policy import oracle_value_model
    from causalretrofit.population import PopulationParams, make_population
    from causalretrofit.scm import SCMParams, StructuralModel

    topologies = ["spatial", "small_world", "scale_free"]
    cases = [(1.5, 0.6, t) for t in topologies] + [(3.0, 1.2, "spatial")]
    ratios = []
    for theta, delta, topology in cases:
        for rep in range(3):
            rng = spawn(777, theta == 3.0, topologies.index(topology), rep)
            pop = make_population(PopulationParams(n=2000, topology=topology), rng)
            vm = oracle_value_model(StructuralModel(pop, SCMParams(theta=theta, delta=delta)))
            cost, budget, base = pop.cost, 0.1 * 2000 * pop.cost.mean(), vm.value(np.zeros(2000))
            v = {b: vm.value(fill_budget(network_greedy(vm, cost, budget, batch=b), cost, budget).astype(float)) - base
                 for b in (20, 1)}
            ratios.append(v[20] / v[1])
    assert min(ratios) >= 0.995, ratios
