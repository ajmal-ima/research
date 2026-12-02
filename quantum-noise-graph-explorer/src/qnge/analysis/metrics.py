"""Graph metrics for noise-correlation networks, and comparison with the
physical connectivity graph.

degree      number of correlated partners
strength    sum of |r| over a node's edges (total correlated noise)
clustering  weighted clustering in the geometric-mean form of Onnela et
            al. (Phys. Rev. E 71, 065103, 2005), as implemented by
            networkx.clustering(weight=...): weights are scaled by the
            largest weight in the graph.
components  separate noise domains at the chosen sparsification
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import curve_fit


def degree(g: nx.Graph) -> np.ndarray:
    return np.array([d for _, d in sorted(g.degree())], dtype=float)


def strength(g: nx.Graph) -> np.ndarray:
    return np.array([d for _, d in sorted(g.degree(weight="weight"))], dtype=float)


def clustering(g: nx.Graph) -> np.ndarray:
    c = nx.clustering(g, weight="weight")
    return np.array([c[i] for i in sorted(g.nodes())], dtype=float)


def summary(g: nx.Graph) -> dict[str, float]:
    n = g.number_of_nodes()
    m = g.number_of_edges()
    comps = list(nx.connected_components(g))
    corr = np.array([d["corr"] for *_, d in g.edges(data=True)]) if m else np.array([])
    return {
        "nodes": n,
        "edges": m,
        "density": 2.0 * m / (n * (n - 1)) if n > 1 else 0.0,
        "mean_degree": float(degree(g).mean()) if n else 0.0,
        "mean_strength": float(strength(g).mean()) if n else 0.0,
        "mean_clustering": float(clustering(g).mean()) if n else 0.0,
        "components": len(comps),
        "largest_component_fraction": max(len(c) for c in comps) / n if n else 0.0,
        "mean_abs_corr_on_edges": float(np.abs(corr).mean()) if m else 0.0,
        "negative_edge_fraction": float((corr < 0).mean()) if m else 0.0,
    }


@dataclass
class DistanceDecay:
    bin_centres: np.ndarray
    mean_corr: np.ndarray
    std_corr: np.ndarray
    counts: np.ndarray


def distance_decay(r: np.ndarray, distances: np.ndarray, n_bins: int = 10) -> DistanceDecay:
    iu = np.triu_indices(r.shape[0], 1)
    d, c = distances[iu], r[iu]
    edges = np.linspace(d.min(), d.max() + 1e-9, n_bins + 1)
    idx = np.digitize(d, edges) - 1
    centres, means, stds, counts = [], [], [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            centres.append(d[sel].mean())
            means.append(c[sel].mean())
            stds.append(c[sel].std())
            counts.append(int(sel.sum()))
    return DistanceDecay(np.array(centres), np.array(means), np.array(stds), np.array(counts))


def fit_correlation_length(r: np.ndarray, distances: np.ndarray) -> tuple[float, float]:
    """Least-squares fit of r_ij = A exp(-d_ij / l) over all pairs.

    Returns (A, l). For the exponential spatial model, A estimates the
    shared fraction c (when sigma is uniform) and l the correlation length.
    """
    iu = np.triu_indices(r.shape[0], 1)
    d, c = distances[iu], r[iu]
    (a, length), _ = curve_fit(lambda x, a, l: a * np.exp(-x / l), d, c,
                               p0=(max(c.max(), 0.1), max(np.median(d), 0.1)),
                               bounds=([0.0, 1e-6], [1.0, 1e6]))
    return float(a), float(length)


def compare_with_physical(g_corr: nx.Graph, g_phys: nx.Graph) -> dict[str, object]:
    """How the noise-correlation graph differs from the physical wiring."""
    ec = {tuple(sorted(e)) for e in g_corr.edges()}
    ep = {tuple(sorted(e)) for e in g_phys.edges()}
    union = ec | ep
    return {
        "shared": len(ec & ep),
        "corr_only": sorted(ec - ep),
        "phys_only": sorted(ep - ec),
        "jaccard": len(ec & ep) / len(union) if union else 1.0,
        "phys_recall": len(ec & ep) / len(ep) if ep else float("nan"),
    }
