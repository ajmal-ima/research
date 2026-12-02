"""Community detection on noise-correlation data.

louvain_graph
    NetworkX Louvain (Blondel et al. 2008) on a thresholded graph with
    weights |r|. Uses the standard configuration-model null, which is not
    designed for correlation matrices: even independent noise gives a dense
    matrix of small correlations, and a common mode makes every node look
    alike.

correlation_communities
    The approach of MacMahon and Garlaschelli (Phys. Rev. X 5, 021006, 2015):
    use the structured part of the correlation matrix (eigenvalues above the
    Marchenko-Pastur edge, minus the largest "market" mode) as the
    modularity matrix B, and maximise Q = sum_ij B_ij delta(c_i, c_j) / sum_ij R_ij.
    The optimiser here is a Louvain-style local-move and aggregation
    heuristic written for a signed matrix, with several random restarts.
    It finds a good partition, not a guaranteed optimum.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from qnge.analysis.spectral import filtered_correlation


def louvain_graph(g: nx.Graph, seed: int = 0, resolution: float = 1.0) -> np.ndarray:
    comms = nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=seed)
    labels = np.zeros(g.number_of_nodes(), int)
    for k, c in enumerate(sorted(comms, key=min)):
        labels[list(c)] = k
    return labels


def _relabel(labels: np.ndarray) -> np.ndarray:
    _, inv = np.unique(labels, return_inverse=True)
    return inv


def _local_moves(b: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    labels = labels.copy()
    n = b.shape[0]
    improved = True
    while improved:
        improved = False
        for i in rng.permutation(n):
            k = labels.max() + 1
            sums = np.bincount(labels, weights=b[i], minlength=k)
            own = labels[i]
            sums[own] -= b[i, i]
            # moving i into an empty community gains 0 relative to leaving it
            best = int(np.argmax(sums))
            target_gain = sums[best]
            if 0.0 > target_gain:
                best, target_gain = k, 0.0
            if target_gain > sums[own] + 1e-12:
                labels[i] = best
                improved = True
        labels = _relabel(labels)
    return labels


def maximise_modularity(b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Louvain-style heuristic on a symmetric (possibly signed) matrix b."""
    n = b.shape[0]
    membership = np.arange(n)  # node -> current super-node
    level_b = b.copy()
    while True:
        labels = _local_moves(level_b, np.arange(level_b.shape[0]), rng)
        if labels.max() + 1 == level_b.shape[0]:
            break  # no merge happened at this level
        membership = labels[membership]
        p = np.zeros((level_b.shape[0], labels.max() + 1))
        p[np.arange(level_b.shape[0]), labels] = 1.0
        level_b = p.T @ level_b @ p
    return _relabel(membership)


def modularity(b: np.ndarray, labels: np.ndarray, norm: float) -> float:
    same = labels[:, None] == labels[None, :]
    return float((b * same).sum() / norm)


@dataclass
class CommunityResult:
    labels: np.ndarray
    modularity: float
    n_structured_modes: int
    has_market_mode: bool


def correlation_communities(r: np.ndarray, n_steps: int, restarts: int = 10,
                            seed: int = 0) -> CommunityResult:
    _, market, structured = filtered_correlation(r, n_steps)
    w = np.linalg.eigvalsh(structured)
    n_modes = int((np.abs(w) > 1e-9).sum())
    has_market = bool(np.abs(market).max() > 0)
    norm = float(r.sum())
    n = r.shape[0]
    if n_modes == 0:
        return CommunityResult(np.zeros(n, int), 0.0, 0, has_market)
    rng = np.random.default_rng(seed)
    best, best_q = None, -np.inf
    for _ in range(restarts):
        labels = maximise_modularity(structured, rng)
        q = modularity(structured, labels, norm)
        if q > best_q + 1e-12:
            best, best_q = labels, q
    return CommunityResult(best, best_q, n_modes, has_market)
