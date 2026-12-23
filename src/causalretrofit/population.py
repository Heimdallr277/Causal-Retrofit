"""Synthetic household populations for retrofit-program experiments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .network import Network, build_network

#: Observed covariates, in the column order of ``Population.X``.
COVARIATES = ("income", "low_income", "heat_demand", "apartment", "age")


@dataclass(frozen=True)
class PopulationParams:
    n: int = 2000
    block_size: int = 40
    apartment_block_share: float = 0.35
    income_block_loading: float = 0.6
    vintage_block_loading: float = 0.6
    attitude_block_loading: float = 0.5
    block_shock_sd: float = 0.35
    cost_single_family: float = 2500.0
    cost_apartment: float = 1500.0
    topology: str = "spatial"
    mean_degree: float = 8.0
    homophily: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Population:
    """A finite population of households embedded in a social network."""

    X: np.ndarray                 # (n, 5) observed covariates, see COVARIATES
    attitude: np.ndarray          # latent environmental attitude (unobserved)
    block: np.ndarray             # block id per household
    block_xy: np.ndarray          # block centroid coordinates in [0,1]^2
    block_shock: np.ndarray       # per-household block-level adoption shock (unobserved)
    cost: np.ndarray              # program cost per household (EUR)
    network: Network
    params: PopulationParams
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.X.shape[0]

    def col(self, name: str) -> np.ndarray:
        return self.X[:, COVARIATES.index(name)]

    @property
    def low_income(self) -> np.ndarray:
        return self.col("low_income").astype(bool)

    def household_xy(self, rng: np.random.Generator | None = None, jitter: float = 0.035) -> np.ndarray:
        """Household coordinates for plotting: block centroid plus deterministic jitter."""
        rng = rng or np.random.default_rng(0)
        return self.block_xy[self.block] + rng.normal(0, jitter, size=(self.n, 2))


def _standardize(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / v.std()


def make_population(params: PopulationParams, rng: np.random.Generator) -> Population:
    n, bs = params.n, params.block_size
    n_blocks = int(np.ceil(n / bs))
    block = np.repeat(np.arange(n_blocks), bs)[:n]
    rng.shuffle(block)  # household index carries no block information

    side = int(np.ceil(np.sqrt(n_blocks)))
    gx, gy = np.meshgrid((np.arange(side) + 0.5) / side, (np.arange(side) + 0.5) / side)
    cells = np.c_[gx.ravel(), gy.ravel()]
    block_xy = cells[rng.permutation(cells.shape[0])[:n_blocks]]

    apt_block = rng.random(n_blocks) < params.apartment_block_share
    inc_b = rng.normal(size=n_blocks)
    vint_b = rng.normal(size=n_blocks)
    att_b = rng.normal(size=n_blocks)
    shock_b = rng.normal(0.0, params.block_shock_sd, size=n_blocks)

    li, lv, la = params.income_block_loading, params.vintage_block_loading, params.attitude_block_loading
    income = _standardize(li * inc_b[block] + np.sqrt(1 - li**2) * rng.normal(size=n))
    low_income = (income <= np.quantile(income, 1 / 3)).astype(float)
    apartment = apt_block[block].astype(float)
    heat = _standardize(lv * vint_b[block] + np.sqrt(1 - lv**2) * rng.normal(size=n) - 0.5 * apartment)
    age = _standardize(rng.normal(size=n))
    attitude = la * att_b[block] + np.sqrt(1 - la**2) * rng.normal(size=n)

    X = np.c_[income, low_income, heat, apartment, age]
    cost = np.where(apartment == 1, params.cost_apartment, params.cost_single_family)
    net = build_network(params.topology, block, block_xy, attitude, rng,
                        mean_degree=params.mean_degree, homophily=params.homophily)
    return Population(X=X, attitude=attitude, block=block, block_xy=block_xy,
                      block_shock=shock_b[block], cost=cost, network=net, params=params)
