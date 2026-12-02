"""Time-resolved correlation networks from sliding windows.

For each window [s, s + w) the correlation matrix is estimated, and the
change between consecutive windows is tracked with:

frobenius  ||R(t) - R(t - step)||_F / N
jaccard    overlap of thresholded edge sets (1 = identical)
top_eig    largest eigenvalue of R(t) (strength of the collective mode)

Under independence each entry of a windowed correlation has standard
deviation about 1 / sqrt(w). null_frobenius gives the matching level of
pure sampling flicker, so real change can be told from noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qnge.network.estimators import estimate


@dataclass
class RollingResult:
    starts: np.ndarray  # window start index
    centres: np.ndarray  # window centre (time step)
    matrices: np.ndarray  # (W, N, N)
    frobenius: np.ndarray  # (W,), first entry NaN
    jaccard: np.ndarray  # (W,), first entry NaN
    top_eig: np.ndarray  # (W,)
    window: int
    null_frobenius: float


def windows(n_steps: int, window: int, step: int) -> np.ndarray:
    if window < 4 or window > n_steps:
        raise ValueError("window must be between 4 and n_steps")
    if step < 1:
        raise ValueError("step must be positive")
    return np.arange(0, n_steps - window + 1, step)


def null_frobenius(n: int, window: int) -> float:
    """Expected ||R1 - R2||_F / N for two independent windows of
    independent white noise: sqrt(N (N - 1) * 2 / w) / N."""
    return float(np.sqrt(n * (n - 1) * 2.0 / window) / n)


def rolling(x: np.ndarray, window: int, step: int | None = None, *, method: str = "pearson",
            tau: float = 0.2) -> RollingResult:
    n, t = x.shape
    step = window // 2 if step is None else step
    st = windows(t, window, step)
    mats = np.stack([estimate(x[:, s : s + window], method) for s in st])
    iu = np.triu_indices(n, 1)
    edges = np.abs(mats[:, iu[0], iu[1]]) > tau
    fro = np.full(len(st), np.nan)
    jac = np.full(len(st), np.nan)
    for k in range(1, len(st)):
        fro[k] = np.linalg.norm(mats[k] - mats[k - 1]) / n
        union = (edges[k] | edges[k - 1]).sum()
        jac[k] = (edges[k] & edges[k - 1]).sum() / union if union else 1.0
    top = np.linalg.eigvalsh(mats)[:, -1]
    return RollingResult(st, st + window / 2.0, mats, fro, jac, top, window, null_frobenius(n, window))
