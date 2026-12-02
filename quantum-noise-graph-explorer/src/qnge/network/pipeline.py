"""One call from data to a noise-correlation network.

    result = analyse(x, NetworkConfig(...))

Steps: preprocess -> estimate -> significance -> sparsify -> graph, with
per-node noise statistics attached. Every choice sits in NetworkConfig so
the dashboard, experiments and tests run exactly the same code.

On p-values for estimators other than Pearson or Spearman: the Fisher
test uses T_eff minus the number of variables conditioned on (N - 2 for
partial correlation, k for k removed modes). Ledoit-Wolf shrinkage pulls
correlations toward zero, so its Fisher p-values are conservative. The
surrogate test applies the chosen estimator to every surrogate and needs
no such correction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial as bind
from typing import Literal

import networkx as nx
import numpy as np

from qnge.network import build, estimators, nulls
from qnge.network.preprocess import prepare


@dataclass(frozen=True)
class NetworkConfig:
    diff_order: int = 0
    detrend_degree: int = -1  # -1 = off
    estimator: Literal["pearson", "spearman", "ledoit_wolf", "partial", "remove_modes"] = "pearson"
    partial_method: Literal["sample", "ledoit_wolf", "glasso"] = "ledoit_wolf"
    glasso_alpha: float = 0.05
    modes_removed: int = 1
    significance: Literal["none", "fisher", "fisher_teff", "surrogate"] = "fisher_teff"
    n_surrogates: int = 200
    rule: build.Rule = "significance"
    q: float = 0.05
    tau: float = 0.2
    fraction: float = 0.1
    seed: int = 0


@dataclass
class NetworkResult:
    config: NetworkConfig
    corr: np.ndarray
    pvalues: np.ndarray | None
    t_eff: np.ndarray | float
    mask: np.ndarray
    graph: nx.Graph
    node_stats: build.NodeStats
    n_steps_used: int = field(default=0)


def _estimator_fn(cfg: NetworkConfig):
    if cfg.estimator == "partial":
        return bind(estimators.partial, method=cfg.partial_method, alpha=cfg.glasso_alpha)
    if cfg.estimator == "remove_modes":
        return lambda z: estimators.remove_modes(z, cfg.modes_removed)[0]
    return estimators.ESTIMATORS[cfg.estimator]


def _conditioned(cfg: NetworkConfig, n: int) -> int:
    if cfg.estimator == "partial":
        return n - 2
    if cfg.estimator == "remove_modes":
        return cfg.modes_removed
    return 0


def analyse(x: np.ndarray, cfg: NetworkConfig = NetworkConfig()) -> NetworkResult:
    x = np.asarray(x, dtype=float)
    z = prepare(x, cfg.diff_order, cfg.detrend_degree)
    n, t = z.shape
    fn = _estimator_fn(cfg)
    r = fn(z)

    pvalues = None
    t_eff: np.ndarray | float = float(t)
    if cfg.significance in ("fisher", "fisher_teff"):
        t_eff = nulls.effective_samples(z) if cfg.significance == "fisher_teff" else float(t)
        t_eff = np.maximum(np.asarray(t_eff) - _conditioned(cfg, n), 4.0)
        pvalues = nulls.fisher_pvalues(r, t_eff)
    elif cfg.significance == "surrogate":
        pvalues = nulls.surrogate_pvalues(z, cfg.n_surrogates, np.random.default_rng(cfg.seed), fn)
    elif cfg.significance != "none":
        raise ValueError(f"unknown significance test: {cfg.significance}")

    mask = build.select_edges(r, cfg.rule, tau=cfg.tau, fraction=cfg.fraction, pvalues=pvalues, q=cfg.q)
    stats = build.node_statistics(x)
    g = build.to_graph(r, mask, pvalues=pvalues,
                       t_eff=t_eff if cfg.significance in ("fisher", "fisher_teff") else None,
                       node_attrs=stats.as_dict())
    return NetworkResult(cfg, r, pvalues, t_eff, mask, g, stats, t)
