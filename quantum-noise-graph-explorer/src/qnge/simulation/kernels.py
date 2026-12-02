"""Spatial correlation kernels and covariance factorisation.

Exponential kernel  K_ij = exp(-|r_i - r_j| / length)
    Positive definite for Euclidean distances in any dimension, so it is
    safe for chain, lattice and ring (chord distance on an embedded circle).

Diffusion kernel    K = exp(-beta L), L the graph Laplacian
    Positive definite by construction for any graph. Used for the random
    topology, where exp(-d_graph / length) with shortest-path distance is
    not guaranteed to be positive semidefinite. Rescaled to unit diagonal.

The mixed matrix (1 - c) I + c K is a convex combination of correlation
matrices, so it is itself a valid correlation matrix for 0 <= c <= 1.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.linalg

PSD_TOL = 1e-10


def exponential_kernel(distances: np.ndarray, length: float) -> np.ndarray:
    if length < 0:
        raise ValueError("correlation length must be non-negative")
    if length == 0:
        return np.eye(distances.shape[0])
    return np.exp(-np.asarray(distances, dtype=float) / length)


def diffusion_kernel(graph: nx.Graph, beta: float) -> np.ndarray:
    if beta < 0:
        raise ValueError("beta must be non-negative")
    n = graph.number_of_nodes()
    lap = nx.laplacian_matrix(graph, nodelist=range(n)).toarray().astype(float)
    k = scipy.linalg.expm(-beta * lap)
    k = 0.5 * (k + k.T)
    d = np.sqrt(np.diag(k))
    return k / np.outer(d, d)


def mix_with_identity(kernel: np.ndarray, c: float) -> np.ndarray:
    if not 0.0 <= c <= 1.0:
        raise ValueError("c must be in [0, 1]")
    n = kernel.shape[0]
    return (1.0 - c) * np.eye(n) + c * kernel


def check_psd(matrix: np.ndarray, tol: float = PSD_TOL) -> float:
    """Raise ValueError unless `matrix` is symmetric positive semidefinite.

    Returns the smallest eigenvalue. A matrix that fails is refused, never
    silently clipped, so an invalid model cannot pass unnoticed.
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("matrix must be square")
    if not np.allclose(m, m.T, atol=1e-12):
        raise ValueError("matrix is not symmetric")
    lam_min = float(np.linalg.eigvalsh(m).min())
    scale = max(1.0, float(np.abs(np.diag(m)).max()))
    if lam_min < -tol * scale:
        raise ValueError(f"matrix is not positive semidefinite (min eigenvalue {lam_min:.3e})")
    return lam_min


def covariance_factor(cov: np.ndarray) -> np.ndarray:
    """Return S with S @ S.T == cov, via the symmetric eigendecomposition.

    Works for singular PSD matrices (e.g. c = 1 with a long correlation
    length), where a plain Cholesky factorisation can fail.
    """
    check_psd(cov)
    w, v = np.linalg.eigh(cov)
    w = np.clip(w, 0.0, None)  # only rounding-level negatives remain after check_psd
    return v * np.sqrt(w)
