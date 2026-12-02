"""Eigenvalue spectrum of a correlation matrix against random-matrix theory.

For N independent series of length T, the eigenvalues of the sample
correlation matrix fill the Marchenko-Pastur interval
[(1 - sqrt(q))^2, (1 + sqrt(q))^2], q = N / T (for q <= 1).
Eigenvalues above the upper edge point to collective modes; a common
mode shows as one large eigenvalue (it separates from the bulk once its
strength passes the BBP threshold).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def mp_bounds(n: int, n_steps: int) -> tuple[float, float]:
    q = n / n_steps
    if q > 1:
        raise ValueError("Marchenko-Pastur bounds here assume N <= T")
    return (1.0 - np.sqrt(q)) ** 2, (1.0 + np.sqrt(q)) ** 2


def mp_density(lam: np.ndarray, q: float) -> np.ndarray:
    """Marchenko-Pastur density for unit-variance entries, ratio q = N / T."""
    lo, hi = (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2
    lam = np.asarray(lam, dtype=float)
    out = np.zeros_like(lam)
    inside = (lam > lo) & (lam < hi)
    out[inside] = np.sqrt((hi - lam[inside]) * (lam[inside] - lo)) / (2 * np.pi * q * lam[inside])
    return out


@dataclass
class Spectrum:
    eigenvalues: np.ndarray  # descending
    eigenvectors: np.ndarray  # columns, same order
    mp_low: float
    mp_high: float

    @property
    def n_signal(self) -> int:
        """Eigenvalues above the Marchenko-Pastur upper edge."""
        return int((self.eigenvalues > self.mp_high).sum())

    @property
    def participation(self) -> np.ndarray:
        """Inverse participation ratio of each eigenvector: 1/N for a mode
        spread evenly over all qubits, 1 for a mode on a single qubit."""
        return (self.eigenvectors**4).sum(axis=0)


def spectrum(r: np.ndarray, n_steps: int) -> Spectrum:
    w, v = np.linalg.eigh(r)
    order = np.argsort(w)[::-1]
    lo, hi = mp_bounds(r.shape[0], n_steps)
    return Spectrum(w[order], v[:, order], lo, hi)


def filtered_correlation(r: np.ndarray, n_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split R into random, market and structured parts (MacMahon and
    Garlaschelli, Phys. Rev. X 5, 021006, 2015):

    R = R_random + R_market + R_structured

    R_random      eigenvalues at or below the Marchenko-Pastur upper edge
    R_market      the single largest eigenvalue, if above the edge
    R_structured  the remaining eigenvalues above the edge
    """
    sp = spectrum(r, n_steps)
    parts = []
    lam, vec = sp.eigenvalues, sp.eigenvectors
    above = lam > sp.mp_high
    market = np.zeros_like(above)
    if above[0]:
        market[0] = True
    structured = above & ~market
    random = ~above
    for sel in (random, market, structured):
        parts.append((vec[:, sel] * lam[sel]) @ vec[:, sel].T)
    return parts[0], parts[1], parts[2]
