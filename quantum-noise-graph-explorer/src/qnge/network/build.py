"""From a correlation matrix to a weighted NetworkX graph.

Sparsification rules (each changes the graph, so they are reported side by
side rather than one being hidden as a default):

threshold     keep |r_ij| > tau
significance  keep edges discovered at false-discovery rate q
density       keep the strongest fraction of all N(N-1)/2 pairs
mst           Mantegna's minimum spanning tree on d_ij = sqrt(2 (1 - r_ij)),
              a parameter-free backbone with N - 1 edges

Edges carry: weight = |r| (non-negative, as most weighted metrics assume),
corr = signed r, sign, and, when supplied, pvalue and a confidence interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np

from qnge.network import nulls

Rule = Literal["threshold", "significance", "density", "mst"]


def threshold_mask(r: np.ndarray, tau: float) -> np.ndarray:
    m = np.abs(r) > tau
    np.fill_diagonal(m, False)
    return m


def density_mask(r: np.ndarray, fraction: float) -> np.ndarray:
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    n = r.shape[0]
    iu = np.triu_indices(n, 1)
    k = int(round(fraction * iu[0].size))
    keep = np.zeros(iu[0].size, bool)
    if k:
        keep[np.argsort(-np.abs(r[iu]), kind="stable")[:k]] = True
    m = np.zeros((n, n), bool)
    m[iu] = keep
    return m | m.T


def mst_mask(r: np.ndarray) -> np.ndarray:
    n = r.shape[0]
    d = np.sqrt(np.clip(2.0 * (1.0 - r), 0.0, None))
    g = nx.Graph()
    g.add_nodes_from(range(n))
    iu = np.triu_indices(n, 1)
    g.add_weighted_edges_from(zip(iu[0].tolist(), iu[1].tolist(), d[iu].tolist()))
    m = np.zeros((n, n), bool)
    for u, v in nx.minimum_spanning_edges(g, algorithm="kruskal", data=False):
        m[u, v] = m[v, u] = True
    return m


def select_edges(r: np.ndarray, rule: Rule, *, tau: float = 0.2, fraction: float = 0.1,
                 pvalues: np.ndarray | None = None, q: float = 0.05) -> np.ndarray:
    if rule == "threshold":
        return threshold_mask(r, tau)
    if rule == "density":
        return density_mask(r, fraction)
    if rule == "mst":
        return mst_mask(r)
    if rule == "significance":
        if pvalues is None:
            raise ValueError("significance rule needs p-values")
        return nulls.benjamini_hochberg(pvalues, q)
    raise ValueError(f"unknown rule: {rule}")


def to_graph(r: np.ndarray, mask: np.ndarray, *, pvalues: np.ndarray | None = None,
             t_eff: np.ndarray | float | None = None,
             node_attrs: dict[str, np.ndarray] | None = None) -> nx.Graph:
    n = r.shape[0]
    g = nx.Graph()
    for i in range(n):
        attrs = {k: float(v[i]) for k, v in (node_attrs or {}).items()}
        g.add_node(i, **attrs)
    lo = hi = None
    if t_eff is not None:
        lo, hi = nulls.fisher_interval(r, t_eff)
    for i, j in zip(*np.nonzero(np.triu(mask, 1))):
        e = {"weight": float(abs(r[i, j])), "corr": float(r[i, j]), "sign": int(np.sign(r[i, j]))}
        if pvalues is not None:
            e["pvalue"] = float(pvalues[i, j])
        if lo is not None:
            e["ci_low"], e["ci_high"] = float(np.broadcast_to(lo, r.shape)[i, j]), float(np.broadcast_to(hi, r.shape)[i, j])
        g.add_edge(int(i), int(j), **e)
    return g


@dataclass
class NodeStats:
    variance: np.ndarray
    autocorr_time: np.ndarray
    kurtosis: np.ndarray
    spectral_slope: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return dict(self.__dict__)


def node_statistics(x: np.ndarray, max_lag: int | None = None) -> NodeStats:
    """Per-qubit noise characteristics of the raw series.

    autocorr_time: integrated, 1 + 2 sum_k rho(k), summed until rho first
                   drops below zero (a standard truncation)
    spectral_slope: least-squares slope of log periodogram against log f
                   over 2/T < f < 0.4 (about -alpha for 1/f^alpha noise)
    """
    x = np.asarray(x, dtype=float)
    n, t = x.shape
    k = nulls.default_max_lag(t) if max_lag is None else max_lag
    rho = nulls.autocorrelation(x, k)[:, 1:]
    neg = rho <= 0
    first = np.where(neg.any(axis=1), neg.argmax(axis=1), k)
    cut = np.arange(k)[None, :] < first[:, None]
    tau = 1.0 + 2.0 * (rho * cut).sum(axis=1)
    xc = x - x.mean(axis=1, keepdims=True)
    var = xc.var(axis=1)
    kurt = (xc**4).mean(axis=1) / var**2
    psd = np.abs(np.fft.rfft(xc, axis=1)) ** 2
    f = np.arange(psd.shape[1]) / t
    sel = (f > 2.0 / t) & (f < 0.4)
    lf = np.log(f[sel])
    slope = np.polyfit(lf, np.log(psd[:, sel] + 1e-300).T, 1)[0]
    return NodeStats(var, tau, kurt, slope)
