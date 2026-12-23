"""Social-network generators with matched mean degree.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from .graph import Network, from_edges, from_networkx

TOPOLOGIES = ("spatial", "sbm", "small_world", "scale_free", "erdos_renyi")


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def _louvain_clusters(g: nx.Graph, rng: np.random.Generator) -> np.ndarray:
    comms = nx.community.louvain_communities(g, seed=_seed(rng), resolution=1.0)
    labels = np.empty(g.number_of_nodes(), dtype=np.int64)
    for k, members in enumerate(sorted(comms, key=lambda c: min(c))):
        labels[list(members)] = k
    return labels


def spatial_blocks(
    blocks: np.ndarray,
    block_xy: np.ndarray,
    attitude: np.ndarray,
    rng: np.random.Generator,
    mean_degree: float = 8.0,
    within_share: float = 0.55,
    distance_scale: float = 0.15,
    homophily: float = 1.0,
) -> Network:
    """Spatial block network with attitude homophily.
    """
    n = blocks.size
    src_list, dst_list = [], []
    k_in = within_share * mean_degree
    for b in np.unique(blocks):
        members = np.flatnonzero(blocks == b)
        m = members.size
        if m < 2:
            continue
        p_in = min(1.0, k_in / (m - 1))
        iu, ju = np.triu_indices(m, k=1)
        keep = rng.random(iu.size) < p_in
        src_list.append(members[iu[keep]])
        dst_list.append(members[ju[keep]])

    k_out = (1.0 - within_share) * mean_degree
    n_init = rng.poisson(k_out / 2.0, size=n)
    bxy = block_xy[blocks]
    for i in np.flatnonzero(n_init > 0):
        d = np.sqrt(((bxy - bxy[i]) ** 2).sum(axis=1))
        w = np.exp(-d / distance_scale) * np.exp(-homophily * np.abs(attitude - attitude[i]))
        w[blocks == blocks[i]] = 0.0
        s = w.sum()
        if s <= 0:
            continue
        partners = rng.choice(n, size=n_init[i], replace=False, p=w / s)
        src_list.append(np.full(partners.size, i))
        dst_list.append(partners)

    src = np.concatenate(src_list) if src_list else np.array([], dtype=np.int64)
    dst = np.concatenate(dst_list) if dst_list else np.array([], dtype=np.int64)
    net = from_edges(n, src, dst, blocks, "spatial")
    net.meta.update(within_share=within_share, distance_scale=distance_scale, homophily=homophily)
    return net


def stochastic_block(blocks: np.ndarray, rng: np.random.Generator, mean_degree: float = 8.0,
                     within_share: float = 0.75) -> Network:
    """SBM on the residential blocks; ties independent of attributes and geography."""
    n = blocks.size
    labels, sizes = np.unique(blocks, return_counts=True)
    k_in = within_share * mean_degree
    k_out = (1 - within_share) * mean_degree
    avg_size = sizes.mean()
    p_in = k_in / (avg_size - 1)
    p_out = k_out / (n - avg_size)
    probs = np.full((labels.size, labels.size), p_out)
    np.fill_diagonal(probs, p_in)
    order = np.argsort(blocks, kind="stable")
    g = nx.stochastic_block_model(sizes.tolist(), probs.tolist(), seed=_seed(rng))
    # SBM nodes are ordered by block; map back to household indices
    mapping = {k: int(order[k]) for k in range(n)}
    g = nx.relabel_nodes(g, mapping)
    return from_networkx(g, blocks, "sbm")


def build_network(
    topology: str,
    blocks: np.ndarray,
    block_xy: np.ndarray,
    attitude: np.ndarray,
    rng: np.random.Generator,
    mean_degree: float = 8.0,
    homophily: float = 1.0,
) -> Network:
    """Dispatch to a topology generator. All topologies target the same mean degree."""
    n = blocks.size
    if topology == "none":  # no social ties (used by the no-interference validation experiment)
        return from_edges(n, np.array([], dtype=np.int64), np.array([], dtype=np.int64), blocks, "none")
    if topology == "spatial":
        return spatial_blocks(blocks, block_xy, attitude, rng, mean_degree=mean_degree, homophily=homophily)
    if topology == "sbm":
        return stochastic_block(blocks, rng, mean_degree=mean_degree)
    if topology == "small_world":
        k = int(round(mean_degree))
        g = nx.watts_strogatz_graph(n, k, 0.1, seed=_seed(rng))
    elif topology == "scale_free":
        m = int(round(mean_degree / 2))
        g = nx.barabasi_albert_graph(n, m, seed=_seed(rng))
    elif topology == "erdos_renyi":
        g = nx.fast_gnp_random_graph(n, mean_degree / (n - 1), seed=_seed(rng))
    else:
        raise ValueError(f"unknown topology {topology!r}; choose from {TOPOLOGIES}")
    # Shuffle node labels so that position in the generator's construction order
    # (e.g. ring position in Watts-Strogatz) is unrelated to household index.
    perm = rng.permutation(n)
    g = nx.relabel_nodes(g, {k: int(perm[k]) for k in range(n)})
    clusters = _louvain_clusters(g, rng)
    return from_networkx(g, clusters, topology)
