"""Noise sources. Each returns its contribution to xi (shape (n, T)) and
the ground-truth quantities needed to score recovery later.

xi_i(t) = eta_i(t) + a_i g(t) + b_i h(t) + u_i(t)
          spatial    common     local      anomalies
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from qnge.config import AnomalySpec, CommonModeSpec, LocalSpec, SpatialSpec
from qnge.simulation import kernels, temporal
from qnge.topology import Layout


# ------------------------------------------------------------- spatial (A, B)

def spatial_covariance(spec: SpatialSpec, layout: Layout) -> np.ndarray:
    """Sigma = sigma^2 [(1 - c) I + c K]."""
    if spec.sigma < 0:
        raise ValueError("sigma must be non-negative")
    if spec.kernel == "exponential":
        k = kernels.exponential_kernel(layout.distances(), spec.length)
    elif spec.kernel == "diffusion":
        k = kernels.diffusion_kernel(layout.graph, spec.beta)
    else:
        raise ValueError(f"unknown kernel: {spec.kernel}")
    cov = spec.sigma**2 * kernels.mix_with_identity(k, spec.c)
    kernels.check_psd(cov)
    return cov


def spatial_field(
    spec: SpatialSpec, layout: Layout, n_steps: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """eta(t) = S z(t), with S S^T = Sigma and z independent unit-variance
    channels following spec.temporal. For linear Gaussian laws (white, ou,
    power_law, random_walk increments) eta keeps the same time law; for
    periodic and telegraph laws the mixture does not stay two-state or
    single-phase."""
    cov = spatial_covariance(spec, layout)
    s = kernels.covariance_factor(cov)
    z = temporal.sample(spec.temporal, layout.n, n_steps, rng)
    return s @ z, cov


# ----------------------------------------------------------- common mode (C)

def common_loadings(spec: CommonModeSpec, layout: Layout) -> np.ndarray:
    n = layout.n
    if spec.loading == "uniform":
        return np.ones(n)
    if spec.loading == "radial":
        if spec.decay <= 0:
            raise ValueError("decay must be positive")
        if spec.center is None:
            r_c = layout.positions.mean(axis=0)
        else:
            _check_index(spec.center, n)
            r_c = layout.positions[spec.center]
        d = np.linalg.norm(layout.positions - r_c, axis=1)
        return np.exp(-d / spec.decay)
    raise ValueError(f"unknown loading: {spec.loading}")


def common_mode(
    spec: CommonModeSpec, layout: Layout, n_steps: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return (contribution, effective loadings strength * a)."""
    if spec.strength < 0:
        raise ValueError("strength must be non-negative")
    a = spec.strength * common_loadings(spec, layout)
    g = temporal.sample(spec.temporal, 1, n_steps, rng)[0]
    return a[:, None] * g[None, :], a


# ------------------------------------------------------------ localised (E)

@dataclass(frozen=True)
class LocalTruth:
    loadings: np.ndarray  # b_i
    profile: np.ndarray  # h(t)
    burst_times: np.ndarray
    region: np.ndarray  # bool mask of planted region


def burst_profile(times: np.ndarray, tau: float, n_steps: int) -> np.ndarray:
    """h(t) = sum_k Theta(t - t_k) exp(-(t - t_k) / tau), Theta(0) = 1."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    impulses = np.zeros(n_steps)
    np.add.at(impulses, times, 1.0)
    return lfilter([1.0], [1.0, -np.exp(-1.0 / tau)], impulses)


def local_disturbance(
    spec: LocalSpec, layout: Layout, n_steps: int, rng: np.random.Generator
) -> tuple[np.ndarray, LocalTruth]:
    n = layout.n
    _check_index(spec.center, n)
    if spec.footprint <= 0:
        raise ValueError("footprint must be positive")
    times = np.asarray(spec.burst_times, dtype=int)
    if times.size and (times.min() < 0 or times.max() >= n_steps):
        raise ValueError("burst_times must lie in [0, n_steps)")
    if spec.burst_rate < 0 or spec.burst_rate > 1:
        raise ValueError("burst_rate must be in [0, 1] per step")
    poisson = np.flatnonzero(rng.random(n_steps) < spec.burst_rate)
    times = np.unique(np.concatenate([times, poisson])).astype(int)

    d = np.linalg.norm(layout.positions - layout.positions[spec.center], axis=1)
    shape = np.exp(-d / spec.footprint)
    b = spec.amplitude * shape
    h = burst_profile(times, spec.tau, n_steps)
    region = (shape >= spec.region_cut) if spec.amplitude > 0 else np.zeros(n, bool)
    return b[:, None] * h[None, :], LocalTruth(b, h, times, region)


# ------------------------------------------------------------- anomalies (F)

def anomaly(
    spec: AnomalySpec, n: int, n_steps: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return (additive contribution u, its lag-0 covariance).

    regime_change is not additive; it is handled by the generator.
    """
    u = np.zeros((n, n_steps))
    cov = np.zeros((n, n))
    q = list(spec.qubits)
    for i in q:
        _check_index(i, n)
    amp = spec.amplitude
    if spec.kind == "heavy_tail":
        if spec.df <= 2:
            raise ValueError("df must exceed 2 for finite variance")
        scale = np.sqrt((spec.df - 2.0) / spec.df)  # unit variance
        for i in q:
            u[i] = amp * scale * rng.standard_t(spec.df, n_steps)
            cov[i, i] += amp**2
    elif spec.kind == "telegraph":
        tspec = temporal.TemporalSpec(law="telegraph", switch_prob=spec.switch_prob)
        if spec.shared:
            s = temporal.sample(tspec, 1, n_steps, rng)[0]
            for i in q:
                u[i] = amp * s
            cov[np.ix_(q, q)] += amp**2
        else:
            s = temporal.sample(tspec, len(q), n_steps, rng)
            for k, i in enumerate(q):
                u[i] = amp * s[k]
                cov[i, i] += amp**2
    elif spec.kind == "hidden_coupling":
        if len(q) < 2:
            raise ValueError("hidden_coupling needs at least two qubits")
        w = rng.standard_normal(n_steps)
        for i in q:
            u[i] = amp * w
        cov[np.ix_(q, q)] += amp**2
    elif spec.kind == "regime_change":
        pass
    else:
        raise ValueError(f"unknown anomaly kind: {spec.kind}")
    return u, cov


def _check_index(i: int, n: int) -> None:
    if not 0 <= int(i) < n:
        raise ValueError(f"qubit index {i} out of range for {n} qubits")
