"""Temporal laws for driving processes.

`sample(spec, m, T, rng)` returns an (m, T) array of m independent
channels. Every law is normalised to unit stationary variance, except the
random walk, which has unit increment variance (it has no stationary
variance).

Notes for analysis (see docs/noise-models.md):
- random_walk is non-stationary. Correlating two independent random walks
  gives large spurious values; analyse increments instead.
- ou is an AR(1) process, x_t = phi x_{t-1} + sqrt(1 - phi^2) eps_t,
  started from its stationary distribution.
- power_law is Gaussian noise with S(f) ~ f^-alpha, built in Fourier space
  with independent Gaussian real and imaginary parts at each frequency.
  The zero-frequency term is set to zero.
- periodic channels share one frequency with independent uniform phases.
  Their ensemble covariance is zero, but within one realisation two
  channels correlate as cos(phi_i - phi_j). That gap is deliberate: it is
  one of the effects the project studies.
- telegraph is a symmetric two-state (+1/-1) Markov chain.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from qnge.config import TemporalSpec


def sample(spec: TemporalSpec, m: int, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    if m < 0 or n_steps < 2:
        raise ValueError("need m >= 0 channels and at least 2 steps")
    law = spec.law
    if law == "white":
        return rng.standard_normal((m, n_steps))
    if law == "random_walk":
        return np.cumsum(rng.standard_normal((m, n_steps)), axis=1)
    if law == "ou":
        return _ar1(spec.phi, m, n_steps, rng)
    if law == "power_law":
        return _power_law(spec.alpha, m, n_steps, rng)
    if law == "periodic":
        return _periodic(spec.frequency, m, n_steps, rng)
    if law == "telegraph":
        return _telegraph(spec.switch_prob, m, n_steps, rng)
    raise ValueError(f"unknown temporal law: {law}")


def _ar1(phi: float, m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if not 0.0 <= phi < 1.0:
        raise ValueError("phi must be in [0, 1)")
    eps = rng.standard_normal((m, n))
    x_prev = rng.standard_normal(m)  # stationary start
    gain = np.sqrt(1.0 - phi**2)
    zi = (phi * x_prev)[:, None]
    out, _ = lfilter([gain], [1.0, -phi], eps, axis=1, zi=zi)
    return out


def power_law_variance(alpha: float, n: int) -> float:
    """Expected per-sample variance of the unnormalised power-law construction."""
    k = np.arange(1, n // 2 + 1)
    s2 = (k / n) ** (-alpha)  # |amplitude|^2 at f_k = k / n
    # With irfft(norm="ortho") an interior term contributes 2 Re(X_k e^{i theta}),
    # whose variance is 4 |A_k|^2 when Re and Im of X_k / A_k are N(0, 1).
    # The real Nyquist term (even n only) contributes |A|^2.
    if n % 2 == 0:
        total = 4.0 * s2[:-1].sum() + s2[-1]
    else:
        total = 4.0 * s2.sum()
    return total / n


def _power_law(alpha: float, m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    n_freq = n // 2 + 1
    f = np.arange(n_freq) / n
    amp = np.zeros(n_freq)
    amp[1:] = f[1:] ** (-alpha / 2.0)
    spec = rng.standard_normal((m, n_freq)) + 1j * rng.standard_normal((m, n_freq))
    if n % 2 == 0:
        spec[:, -1] = spec[:, -1].real  # Nyquist term must be real
    spec = spec * amp
    x = np.fft.irfft(spec, n=n, axis=1, norm="ortho")
    return x / np.sqrt(power_law_variance(alpha, n))


def _periodic(freq: float, m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if not 0.0 < freq < 0.5:
        raise ValueError("frequency must be in (0, 0.5) cycles per step")
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(m, 1))
    t = np.arange(n)[None, :]
    return np.sqrt(2.0) * np.sin(2.0 * np.pi * freq * t + phase)


def _telegraph(p: float, m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if not 0.0 < p < 1.0:
        raise ValueError("switch_prob must be in (0, 1)")
    s0 = np.where(rng.random((m, 1)) < 0.5, -1.0, 1.0)
    flips = rng.random((m, n)) < p
    flips[:, 0] = False
    parity = np.cumsum(flips, axis=1) % 2
    return s0 * (1.0 - 2.0 * parity)
