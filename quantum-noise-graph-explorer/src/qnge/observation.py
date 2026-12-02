"""Observation layer: what an experimenter would actually record.

identity  y = xi                         (idealised direct access)
additive  y = xi + sigma_m * eps         (noisy estimate of xi)
binary    y ~ Bernoulli(p), p = clip(p0 + kappa xi^2, 0, 1)
          (a stand-in for per-shot error events; larger excursions of xi
          in either direction make an error more likely)
"""

from __future__ import annotations

import numpy as np

from qnge.config import ObservationSpec


def observe(xi: np.ndarray, spec: ObservationSpec, rng: np.random.Generator) -> np.ndarray:
    if spec.kind == "identity":
        return np.array(xi, copy=True)
    if spec.kind == "additive":
        if spec.sigma_m < 0:
            raise ValueError("sigma_m must be non-negative")
        return xi + spec.sigma_m * rng.standard_normal(xi.shape)
    if spec.kind == "binary":
        if not 0 <= spec.p0 <= 1 or spec.kappa < 0:
            raise ValueError("need 0 <= p0 <= 1 and kappa >= 0")
        p = error_probability(xi, spec)
        return (rng.random(xi.shape) < p).astype(np.int8)
    raise ValueError(f"unknown observation kind: {spec.kind}")


def error_probability(xi: np.ndarray, spec: ObservationSpec) -> np.ndarray:
    return np.clip(spec.p0 + spec.kappa * xi**2, 0.0, 1.0)
