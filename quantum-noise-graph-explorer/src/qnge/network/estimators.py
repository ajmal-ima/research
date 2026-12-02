"""Association estimators. Each takes an (N, T) array and returns an
(N, N) symmetric matrix with unit diagonal.

pearson      sample correlation
spearman     Pearson on within-series ranks (robust to heavy tails)
ledoit_wolf  correlation from the Ledoit-Wolf shrinkage covariance
partial      partial correlation -Theta_ij / sqrt(Theta_ii Theta_jj) from the
             precision matrix of a covariance estimate (sample, Ledoit-Wolf
             or graphical lasso). Separates direct association from
             association routed through other qubits or a shared source.
remove_modes correlation of the residuals after projecting out the top k
             principal components (the simplest common-mode correction)
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import rankdata

from qnge.network.preprocess import standardise


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(cov))
    c = cov / np.outer(d, d)
    c = 0.5 * (c + c.T)
    np.fill_diagonal(c, 1.0)
    return np.clip(c, -1.0, 1.0)


def pearson(x: np.ndarray) -> np.ndarray:
    z = standardise(x)
    return cov_to_corr(z @ z.T / z.shape[1])


def spearman(x: np.ndarray) -> np.ndarray:
    return pearson(rankdata(x, axis=1))


def ledoit_wolf(x: np.ndarray) -> np.ndarray:
    from sklearn.covariance import LedoitWolf

    z = standardise(x)
    return cov_to_corr(LedoitWolf(assume_centered=True).fit(z.T).covariance_)


def precision(x: np.ndarray, method: Literal["sample", "ledoit_wolf", "glasso"] = "ledoit_wolf",
              alpha: float = 0.05) -> np.ndarray:
    z = standardise(x)
    if method == "sample":
        n, t = z.shape
        if t <= n:
            raise ValueError("sample precision needs more time steps than series")
        return np.linalg.inv(z @ z.T / t)
    if method == "ledoit_wolf":
        from sklearn.covariance import LedoitWolf

        return LedoitWolf(assume_centered=True).fit(z.T).precision_
    if method == "glasso":
        from sklearn.covariance import GraphicalLasso

        return GraphicalLasso(alpha=alpha, assume_centered=True, max_iter=200).fit(z.T).precision_
    raise ValueError(f"unknown precision method: {method}")


def partial(x: np.ndarray, method: Literal["sample", "ledoit_wolf", "glasso"] = "ledoit_wolf",
            alpha: float = 0.05) -> np.ndarray:
    theta = precision(x, method, alpha)
    d = np.sqrt(np.diag(theta))
    p = -theta / np.outer(d, d)
    p = 0.5 * (p + p.T)
    np.fill_diagonal(p, 1.0)
    return np.clip(p, -1.0, 1.0)


def remove_modes(x: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Project out the top-k eigenvectors of the correlation matrix.

    Returns (residual correlation, residual series). k = 0 returns Pearson.
    """
    z = standardise(x)
    if k == 0:
        return pearson(z), z
    c = z @ z.T / z.shape[1]
    w, v = np.linalg.eigh(c)
    top = v[:, np.argsort(w)[::-1][:k]]  # (N, k)
    resid = z - top @ (top.T @ z)
    return pearson(resid), resid


ESTIMATORS = {
    "pearson": pearson,
    "spearman": spearman,
    "ledoit_wolf": ledoit_wolf,
    "partial": partial,
}


def estimate(x: np.ndarray, method: str = "pearson", **kwargs) -> np.ndarray:
    if method == "remove_modes":
        return remove_modes(x, **kwargs)[0]
    try:
        fn = ESTIMATORS[method]
    except KeyError:
        raise ValueError(f"unknown estimator: {method}") from None
    return fn(x, **kwargs)
