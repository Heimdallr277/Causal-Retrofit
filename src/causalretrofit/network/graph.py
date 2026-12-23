"""Lightweight undirected network container built on a symmetric CSR adjacency matrix."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import networkx as nx
import numpy as np
import scipy.sparse as sp


@dataclass
class Network:
    """Undirected, unweighted simple graph.
    """

    adj: sp.csr_matrix
    clusters: np.ndarray
    name: str = "network"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        a = sp.csr_matrix(self.adj, dtype=np.float64)
        a.setdiag(0)
        a.eliminate_zeros()
        a.data[:] = 1.0
        if (a != a.T).nnz != 0:
            raise ValueError("adjacency matrix must be symmetric")
        self.adj = a
        self.clusters = np.asarray(self.clusters, dtype=np.int64)
        if self.clusters.shape[0] != a.shape[0]:
            raise ValueError("clusters must have one label per node")

    @property
    def n(self) -> int:
        return self.adj.shape[0]

    @cached_property
    def degree(self) -> np.ndarray:
        return np.asarray(self.adj.sum(axis=1)).ravel().astype(np.int64)

    @cached_property
    def inv_degree(self) -> np.ndarray:
        """1/d_i, with 0 for isolated nodes (their fraction exposure is defined as 0)."""
        d = self.degree.astype(float)
        out = np.zeros_like(d)
        nz = d > 0
        out[nz] = 1.0 / d[nz]
        return out

    @cached_property
    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Directed edge list containing both (i, j) and (j, i) for every undirected edge."""
        coo = self.adj.tocoo()
        return coo.row.astype(np.int64), coo.col.astype(np.int64)

    @property
    def n_edges(self) -> int:
        return int(self.adj.nnz // 2)

    def to_networkx(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        src, dst = self.edges
        mask = src < dst
        g.add_edges_from(zip(src[mask].tolist(), dst[mask].tolist()))
        return g

    def cross_cluster_edge_share(self) -> float:
        src, dst = self.edges
        if src.size == 0:
            return 0.0
        return float(np.mean(self.clusters[src] != self.clusters[dst]))

    def summary(self) -> dict:
        g = self.to_networkx()
        deg = self.degree
        return {
            "name": self.name,
            "n": self.n,
            "edges": self.n_edges,
            "mean_degree": float(deg.mean()),
            "sd_degree": float(deg.std()),
            "max_degree": int(deg.max()),
            "isolated": int((deg == 0).sum()),
            "avg_clustering": float(nx.average_clustering(g)),
            "n_clusters": int(np.unique(self.clusters).size),
            "cross_cluster_edge_share": self.cross_cluster_edge_share(),
        }


def from_edges(n: int, src: np.ndarray, dst: np.ndarray, clusters: np.ndarray, name: str) -> Network:
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    data = np.ones(src.size * 2)
    a = sp.coo_matrix((data, (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
    a.data[:] = 1.0  # collapse duplicate edges
    return Network(a, clusters, name)


def from_networkx(g: nx.Graph, clusters: np.ndarray, name: str) -> Network:
    n = g.number_of_nodes()
    a = nx.to_scipy_sparse_array(g, nodelist=range(n), format="csr", dtype=float)
    return Network(sp.csr_matrix(a), clusters, name)
