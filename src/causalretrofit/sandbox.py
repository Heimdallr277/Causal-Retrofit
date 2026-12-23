"""Reference implementation of the browser sandbox (``site/assets/js/sandbox-core.mjs``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import write_json
from .population import PopulationParams, make_population
from .scm import SCMParams, StructuralModel

SANDBOX_SEED = 20261212
NOISE_SEED = 1234567
RANDOM_ORDER_SEED = 7
STRATEGIES = ("random", "needs", "degree", "response", "cate", "network")


# ----------------------------------------------------------------------------- PRNG
def _imul(a: int, b: int) -> int:
    return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF


class Mulberry32:
    """Bit-exact port of the mulberry32 generator used in the browser."""

    def __init__(self, seed: int):
        self.a = seed & 0xFFFFFFFF

    def next(self) -> float:
        self.a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
        a = self.a
        t = _imul(a ^ (a >> 15), 1 | a)
        t = ((t + _imul(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0


def logistic_noise_stream(n: int, reps: int, seed: int = NOISE_SEED) -> tuple[np.ndarray, np.ndarray]:
    g = Mulberry32(seed)
    e1 = np.empty((reps, n))
    e2 = np.empty((reps, n))
    for r in range(reps):
        for arr in (e1, e2):
            for i in range(n):
                u = min(max(g.next(), 1e-12), 1 - 1e-12)
                arr[r, i] = np.log(u) - np.log1p(-u)
    return e1, e2


def random_order(n: int, seed: int = RANDOM_ORDER_SEED) -> np.ndarray:
    """Fisher-Yates shuffle driven by mulberry32 (identical in JS)."""
    g = Mulberry32(seed)
    order = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(g.next() * (i + 1))
        order[i], order[j] = order[j], order[i]
    return np.array(order)


# ----------------------------------------------------------------------------- model
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Sandbox:
    def __init__(self, data: dict, theta: float, delta: float):
        self.n = len(data["eta1"])
        self.eta1 = np.array(data["eta1"])
        self.eta2 = np.array(data["eta2"])
        self.tau = np.array(data["tau"])
        self.cost = np.array(data["cost"], float)
        self.low = np.array(data["low_income"], bool)
        self.heat = np.array(data["heat_demand"])
        self.income = np.array(data["income"])
        self.nbrs = [list(v) for v in data["neighbors"]]
        self.deg = np.array([len(v) for v in self.nbrs])
        self.inv_deg = np.where(self.deg > 0, 1.0 / np.maximum(self.deg, 1), 0.0)
        self.A = np.zeros((self.n, self.n))
        for i, nb in enumerate(self.nbrs):
            self.A[i, nb] = 1.0
        self.theta, self.delta = float(theta), float(delta)

    # exact outcome for one error draw (vectorized; same arithmetic as the JS loops)
    def outcome(self, z: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
        s = (self.A @ z) * self.inv_deg
        y1 = self.eta1 + self.tau * z + self.theta * s + e1 > 0
        m = self.A @ y1.astype(float)
        return y1 | (self.eta2 + self.delta * m + e2 > 0)

    def meanfield_value(self, z: np.ndarray) -> float:
        return float(self.meanfield_values(z[None, :])[0])

    def meanfield_values(self, Z: np.ndarray) -> np.ndarray:
        """Mean-field value for each row of ``Z`` (shape (k, n))."""
        S = (Z @ self.A) * self.inv_deg
        p1 = _sigmoid(self.eta1 + self.tau * Z + self.theta * S)
        EM = p1 @ self.A
        P = p1 + (1 - p1) * _sigmoid(self.eta2 + self.delta * EM)
        return P.sum(axis=1)

    # allocation rules (all deterministic)
    def order(self, strategy: str, budget: float) -> list[int]:
        idx = np.arange(self.n)
        if strategy == "random":
            return random_order(self.n).tolist()
        if strategy == "needs":
            score = self.heat - self.income
        elif strategy == "degree":
            score = self.deg.astype(float)
        elif strategy == "response":
            score = _sigmoid(self.eta1 + self.tau) / self.cost
        elif strategy == "cate":
            score = (_sigmoid(self.eta1 + self.tau) - _sigmoid(self.eta1)) / self.cost
        elif strategy == "network":
            return self.greedy(budget)
        else:
            raise ValueError(strategy)
        # descending score, ties by index (stable)
        return sorted(idx.tolist(), key=lambda i: (-round(float(score[i]), 12), i))

    def greedy(self, budget: float) -> list[int]:
        """Pure greedy on the mean-field value per euro (brute-force marginal gains)."""
        z = np.zeros(self.n)
        spent, order = 0.0, []
        base = self.meanfield_value(z)
        while True:
            cand = np.flatnonzero((z == 0) & (spent + self.cost <= budget + 1e-9))
            if cand.size == 0:
                break
            Z = np.repeat(z[None, :], cand.size, axis=0)
            Z[np.arange(cand.size), cand] = 1.0
            vals = self.meanfield_values(Z)
            ratio = (vals - base) / self.cost[cand]
            k = int(np.argmax(ratio))  # first maximum = lowest index among exact ties
            if ratio[k] <= 0:
                break
            j = int(cand[k])
            z[j] = 1
            spent += self.cost[j]
            base = float(vals[k])
            order.append(j)
        return order + [i for i in range(self.n) if z[i] == 0]

    def fill(self, order: list[int], budget: float) -> np.ndarray:
        z = np.zeros(self.n)
        rem = budget
        cmin = self.cost.min()
        for i in order:
            if self.cost[i] <= rem + 1e-9:
                z[i] = 1
                rem -= self.cost[i]
            if rem < cmin:
                break
        return z

    def evaluate(self, z: np.ndarray, E1: np.ndarray, E2: np.ndarray) -> dict:
        reps = E1.shape[0]
        inc = inc_low = inc_untr = 0.0
        for r in range(reps):
            yz = self.outcome(z, E1[r], E2[r])
            y0 = self.outcome(np.zeros(self.n), E1[r], E2[r])
            d = yz.astype(int) - y0.astype(int)
            inc += d.sum()
            inc_low += d[self.low].sum()
            inc_untr += d[z == 0].sum()
        return {"incremental": inc / reps, "incremental_low": inc_low / reps,
                "incremental_untreated": inc_untr / reps, "n_treated": int(z.sum()),
                "spent": float((self.cost * z).sum())}


# ----------------------------------------------------------------------------- export
def build_sandbox_data(n: int = 300, block_size: int = 20, seed: int = SANDBOX_SEED) -> dict:
    rng = np.random.default_rng(seed)
    pop = make_population(PopulationParams(n=n, block_size=block_size, topology="spatial"), rng)
    m = StructuralModel(pop, SCMParams())
    xy = pop.household_xy(np.random.default_rng(seed + 1), jitter=0.045)
    src, dst = pop.network.edges
    nbrs = [sorted(dst[src == i].tolist()) for i in range(n)]
    r6 = lambda a: [round(float(v), 6) for v in a]  # noqa: E731
    return {
        "n": n, "seed": seed, "noise_seed": NOISE_SEED, "random_order_seed": RANDOM_ORDER_SEED,
        "params": SCMParams().to_dict(),
        "x": r6(xy[:, 0]), "y": r6(xy[:, 1]),
        "block": pop.block.tolist(),
        "income": r6(pop.col("income")), "low_income": pop.col("low_income").astype(int).tolist(),
        "heat_demand": r6(pop.col("heat_demand")), "apartment": pop.col("apartment").astype(int).tolist(),
        "cost": pop.cost.astype(int).tolist(),
        "eta1": r6(m.eta1), "eta2": r6(m.eta2), "tau": r6(m.tau),
        "neighbors": nbrs,
    }


def parity_fixture(data: dict, cases: list[dict], reps: int = 40) -> dict:
    E1, E2 = logistic_noise_stream(data["n"], reps, data["noise_seed"])
    out = {"reps": reps, "noise_check": {"e1_first5": E1[0, :5].tolist(), "e2_last": float(E2[-1, -1])},
           "cases": []}
    for case in cases:
        sb = Sandbox(data, case["theta"], case["delta"])
        budget = case["budget_share"] * sb.n * sb.cost.mean()
        res = {**case, "budget": budget, "strategies": {}}
        for s in STRATEGIES:
            z = sb.fill(sb.order(s, budget), budget)
            res["strategies"][s] = {"treated": np.flatnonzero(z).tolist(), **sb.evaluate(z, E1, E2)}
        out["cases"].append(res)
    return out


def export(site_dir: str | Path, fixture_path: str | Path | None = None) -> dict:
    data = build_sandbox_data()
    write_json(data, Path(site_dir) / "sandbox.json")
    if fixture_path is not None:
        cases = [{"theta": 0.0, "delta": 0.0, "budget_share": 0.10},
                 {"theta": 1.5, "delta": 0.6, "budget_share": 0.10},
                 {"theta": 3.0, "delta": 1.2, "budget_share": 0.05}]
        write_json(parity_fixture(data, cases), fixture_path)
    return data
