"""Budget-constrained allocation rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.special import expit


def fill_budget(order: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    """Walk ``order`` and treat each unit whose cost fits the remaining budget."""
    z = np.zeros(cost.size, dtype=np.int8)
    remaining = float(budget)
    for i in order:
        c = cost[i]
        if c <= remaining + 1e-9:
            z[i] = 1
            remaining -= c
        if remaining < cost.min():
            break
    return z


def order_by_score(score: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Descending order with random tie-breaking."""
    jitter = rng.random(score.size) * 1e-12
    return np.lexsort((jitter, -score))


@dataclass
class MeanFieldValue:
    adj: sp.csr_matrix
    a: np.ndarray                  # stage-1 index without treatment terms
    b: np.ndarray                  # own-treatment effect on the stage-1 index
    theta: float = 0.0             # fraction-of-treated-contacts coefficient
    kappa: float = 0.0             # count-of-treated-contacts coefficient
    c: np.ndarray | None = None    # stage-2 index (None = single-stage model)
    delta: float = 0.0             # contagion coefficient on expected adopting contacts
    weights: np.ndarray | None = None

    def __post_init__(self):
        self.adj = sp.csr_matrix(self.adj)
        n = self.adj.shape[0]
        deg = np.asarray(self.adj.sum(axis=1)).ravel()
        self.inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0)
        self.w = np.ones(n) if self.weights is None else np.asarray(self.weights, float)
        coo = self.adj.tocoo()
        self.src, self.dst = coo.row.astype(np.int64), coo.col.astype(np.int64)
        self.n = n

    # -------------------------------------------------------------- evaluation
    def state(self, z: np.ndarray) -> dict:
        z = np.asarray(z, float)
        nz = self.adj @ z
        L1 = self.a + self.b * z + self.theta * nz * self.inv_deg + self.kappa * nz
        p1 = expit(L1)
        if self.c is None:
            p2 = np.zeros(self.n)
            EM = np.zeros(self.n)
        else:
            EM = self.adj @ p1
            p2 = expit(self.c + self.delta * EM)
        P = p1 + (1 - p1) * p2
        return {"z": z, "L1": L1, "p1": p1, "EM": EM, "p2": p2, "P": P}

    def value(self, z: np.ndarray) -> float:
        return float(np.sum(self.w * self.state(z)["P"]))

    def probs(self, z: np.ndarray) -> np.ndarray:
        return self.state(z)["P"]

    # ----------------------------------------------------------- marginal gains
    def gains(self, st: dict) -> np.ndarray:
        """Exact mean-field marginal value of treating each currently untreated unit."""
        z, L1, p1, P = st["z"], st["L1"], st["p1"], st["P"]
        n = self.n
        free = z == 0
        # stage-1 deltas: own (j -> j) and via contacts (j -> k)
        own = np.where(free, expit(L1 + self.b) - p1, 0.0)
        src, dst = self.src, self.dst  # j = src treated, k = dst affected
        edge_shift = self.theta * self.inv_deg[dst] + self.kappa
        edge = np.where(free[src], expit(L1[dst] + edge_shift) - p1[dst], 0.0)
        if self.c is None:
            g = self.w * own * (1 - st["p2"])
            g += np.bincount(src, weights=self.w[dst] * edge, minlength=n)
            return np.where(free, g, -np.inf)
        rows = np.r_[np.arange(n), src]
        cols = np.r_[np.arange(n), dst]
        vals = np.r_[own, edge]
        D1 = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        DEM = (D1 @ self.adj).tocoo()
        D1c = D1.tocoo()
        k1 = D1c.row.astype(np.int64) * n + D1c.col
        k2 = DEM.row.astype(np.int64) * n + DEM.col
        keys = np.union1d(k1, k2)
        d1 = np.zeros(keys.size)
        d1[np.searchsorted(keys, k1)] = D1c.data
        dem = np.zeros(keys.size)
        dem[np.searchsorted(keys, k2)] = DEM.data
        r, cidx = keys // n, keys % n
        p1n = p1[cidx] + d1
        p2n = expit(self.c[cidx] + self.delta * (st["EM"][cidx] + dem))
        Pn = p1n + (1 - p1n) * p2n
        g = np.bincount(r, weights=self.w[cidx] * (Pn - P[cidx]), minlength=n)
        return np.where(free, g, -np.inf)


def network_greedy(model: MeanFieldValue, cost: np.ndarray, budget: float, batch: int = 20,
                   hop_exclusion: int = 2) -> np.ndarray:
    """Batched greedy maximization of ``model.value`` per euro; returns the selection order.
    """
    n = model.n
    z = np.zeros(n)
    order: list[int] = []
    spent = 0.0
    A = model.adj
    reach = A if hop_exclusion == 1 else (A + A @ A)
    reach = sp.csr_matrix(reach)
    while spent + cost.min() <= budget + 1e-9:
        st = model.state(z)
        g = model.gains(st)
        ratio = g / cost
        ratio[z == 1] = -np.inf
        cand = np.argsort(-ratio)
        blocked = np.zeros(n, dtype=bool)
        picked = 0
        for j in cand:
            if not np.isfinite(ratio[j]) or ratio[j] <= 0:
                break
            if spent + cost[j] > budget + 1e-9:
                continue
            if blocked[j]:
                break
            z[j] = 1
            order.append(int(j))
            spent += cost[j]
            picked += 1
            nb = reach.indices[reach.indptr[j]:reach.indptr[j + 1]]
            blocked[nb] = True
            blocked[j] = True
            if picked >= batch:
                break
        if picked == 0:
            break
    rest = [i for i in np.argsort(-model.b) if z[i] == 0]  # no positive gain left: append by own effect
    return np.array(order + rest, dtype=np.int64)
