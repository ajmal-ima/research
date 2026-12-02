"""Preprocessing of an (N, T) data matrix before correlation.

Order: optional differencing (for non-stationary series such as random
walks), optional polynomial detrending, then per-series standardisation.
Constant series cannot be standardised and are refused.
"""

from __future__ import annotations

import numpy as np


def difference(x: np.ndarray, order: int = 1) -> np.ndarray:
    if order < 0:
        raise ValueError("order must be non-negative")
    return np.diff(x, n=order, axis=1) if order else np.asarray(x, dtype=float)


def detrend(x: np.ndarray, degree: int = 1) -> np.ndarray:
    """Remove a least-squares polynomial of `degree` in time from each series."""
    x = np.asarray(x, dtype=float)
    if degree < 0:
        return x
    t = np.linspace(-1.0, 1.0, x.shape[1])
    basis = np.vander(t, degree + 1)  # (T, degree + 1)
    coef, *_ = np.linalg.lstsq(basis, x.T, rcond=None)
    return x - (basis @ coef).T


def standardise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    if np.any(sd == 0):
        bad = np.flatnonzero(sd[:, 0] == 0).tolist()
        raise ValueError(f"series {bad} are constant and cannot be standardised")
    return (x - mu) / sd


def prepare(x: np.ndarray, diff_order: int = 0, detrend_degree: int = -1) -> np.ndarray:
    """Difference, detrend (degree -1 = off), then standardise."""
    y = difference(x, diff_order)
    y = detrend(y, detrend_degree)
    return standardise(y)
