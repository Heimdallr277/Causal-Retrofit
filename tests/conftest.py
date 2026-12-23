import numpy as np
import pytest

from causalretrofit.population import PopulationParams, make_population
from causalretrofit.scm import SCMParams, StructuralModel


@pytest.fixture(scope="session")
def small_pop():
    return make_population(PopulationParams(n=160, block_size=20, topology="spatial"), np.random.default_rng(3))


@pytest.fixture(scope="session")
def small_model(small_pop):
    return StructuralModel(small_pop, SCMParams(theta=2.0, delta=0.9))
