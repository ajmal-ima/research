"""Significance of individual correlations, and multiple-testing control.

fisher_pvalues     Two-sided p-values from the Fisher transform
                   z = artanh(r), standard error 1 / sqrt(T_eff - 3).
effective_samples  Pairwise T_eff from Bartlett's approximation for the
                   variance of a sample correlation between two
                   autocorrelated, mutually independent series:
                   T_eff = T / (1 + 2 sum_{k=1}^{K} rho_i(k) rho_j(k)).
                   With white noise T_eff = T. For two AR(1) series this
                   approaches T (1 - phi_i phi_j) / (1 + phi_i phi_j).
phase_surrogates   Null distribution from Fourier phase randomisation:
                   each series keeps its power spectrum (so its
                   autocorrelation) but loses any cross-correlation.
benjamini_hochberg False-discovery-rate control over the N(N-1)/2 edges.

The null hypothesis throughout is zero correlation. Rejecting it says
the association is unlikely to be sampling noise; it says nothing about
mechanism or direction.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from qnge.network.estimators import pearson
from qnge.network.preprocess import standardise


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample autocorrelation of each row at lags 0..max_lag (FFT based)."""
    z = standardise(x)
    n = z.shape[1]
    size = 1 << int(np.ceil(np.log2(2 * n - 1)))
    f = np.fft.rfft(z, size, axis=1)
    acov = np.fft.irfft(f * np.conj(f), size, axis=1)[:, : max_lag + 1] / n
    return acov / acov[:, :1]


def default_max_lag(n_steps: int) -> int:
    """Lags summed in the Bartlett correction: one tenth of the record."""
    return max(1, n_steps // 10)


def effective_samples(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Pairwise effective sample size, clipped to [4, T]."""
    n_steps = x.shape[1]
    k = default_max_lag(n_steps) if max_lag is None else max_lag
    rho = autocorrelation(x, k)[:, 1:]  # (N, K)
    s = rho @ rho.T
    t_eff = n_steps / (1.0 + 2.0 * s)
    return np.clip(t_eff, 4.0, n_steps)


def fisher_pvalues(r: np.ndarray, t_eff: np.ndarray | float) -> np.ndarray:
    r = np.clip(r, -0.999999, 0.999999)
    se = 1.0 / np.sqrt(np.asarray(t_eff, dtype=float) - 3.0)
    p = 2.0 * norm.sf(np.abs(np.arctanh(r)) / se)
    p = np.asarray(p, dtype=float)
    if p.ndim == 2:
        np.fill_diagonal(p, 0.0)
    return p


def fisher_interval(r: np.ndarray, t_eff: np.ndarray | float, level: float = 0.95):
    """Confidence interval for each correlation via the Fisher transform."""
    q = norm.ppf(0.5 + level / 2.0)
    se = 1.0 / np.sqrt(np.asarray(t_eff, dtype=float) - 3.0)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return np.tanh(z - q * se), np.tanh(z + q * se)


def phase_randomise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One surrogate per row: same amplitude spectrum, independent phases."""
    n = x.shape[1]
    f = np.fft.rfft(x, axis=1)
    phases = rng.uniform(0.0, 2.0 * np.pi, f.shape)
    phases[:, 0] = 0.0
    if n % 2 == 0:
        phases[:, -1] = 0.0  # keep the Nyquist term real
    return np.fft.irfft(np.abs(f) * np.exp(1j * phases), n=n, axis=1)


def surrogate_pvalues(x: np.ndarray, n_surrogates: int = 200,
                      rng: np.random.Generator | None = None, estimator=pearson) -> np.ndarray:
    """Two-sided p-values for every pair from phase-randomised surrogates.

    p_ij = (1 + #{s : |r_ij^(s)| >= |r_ij|}) / (1 + n_surrogates)

    `estimator` maps an (N, T) array to an (N, N) matrix; the same estimator
    is applied to the data and to every surrogate.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    z = standardise(x)
    r = np.abs(estimator(z))
    exceed = np.zeros_like(r)
    for _ in range(n_surrogates):
        exceed += np.abs(estimator(phase_randomise(z, rng))) >= r
    p = (1.0 + exceed) / (1.0 + n_surrogates)
    np.fill_diagonal(p, 0.0)
    return p


def benjamini_hochberg(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Boolean (N, N) mask of edges discovered at false-discovery rate q,
    using the upper-triangle p-values of a symmetric matrix."""
    if not 0 < q < 1:
        raise ValueError("q must be in (0, 1)")
    n = p.shape[0]
    iu = np.triu_indices(n, 1)
    pv = p[iu]
    m = pv.size
    order = np.argsort(pv)
    passed = pv[order] <= q * np.arange(1, m + 1) / m
    keep = np.zeros(m, bool)
    if passed.any():
        last = np.flatnonzero(passed).max()
        keep[order[: last + 1]] = True
    mask = np.zeros((n, n), bool)
    mask[iu] = keep
    return mask | mask.T
