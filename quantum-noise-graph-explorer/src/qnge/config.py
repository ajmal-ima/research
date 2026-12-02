"""Scenario configuration as plain, frozen data.

A Scenario fully determines a dataset: the same Scenario (including its
seed) always produces the same arrays. Its `config_hash` names results.

All quantities are dimensionless. Time is counted in sample steps.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal

TopologyKind = Literal["chain", "lattice", "ring", "random"]
TemporalLaw = Literal["white", "random_walk", "ou", "power_law", "periodic", "telegraph"]
KernelKind = Literal["exponential", "diffusion"]
AnomalyKind = Literal["heavy_tail", "telegraph", "hidden_coupling", "regime_change"]
ObservationKind = Literal["identity", "additive", "binary"]


@dataclass(frozen=True)
class Topology:
    """Physical layout of the qubits.

    kind: chain | lattice (n must be a perfect square) | ring | random
    spacing: distance between physical neighbours
    p_edge: edge probability for the random (Erdos-Renyi) graph
    """

    kind: TopologyKind = "lattice"
    n: int = 16
    spacing: float = 1.0
    p_edge: float = 0.2


@dataclass(frozen=True)
class TemporalSpec:
    """Time law of one driving process. Each law has unit stationary
    variance; the random walk has unit increment variance instead.

    phi: AR(1) coefficient for `ou` (slow drift), 0 <= phi < 1
    alpha: spectral exponent for `power_law`, S(f) ~ 1/f^alpha
    frequency: cycles per step for `periodic`, 0 < f < 0.5
    switch_prob: flip probability per step for `telegraph`
    """

    law: TemporalLaw = "white"
    phi: float = 0.9
    alpha: float = 1.0
    frequency: float = 0.05
    switch_prob: float = 0.02


@dataclass(frozen=True)
class SpatialSpec:
    """Spatially correlated Gaussian field (models A and B).

    Covariance: Sigma = sigma^2 [(1 - c) I + c K], with K the kernel.
    c = 0 gives independent noise (model A).
    length: correlation length for the exponential kernel
    beta: diffusion time for the diffusion kernel (graph Laplacian)
    """

    sigma: float = 1.0
    c: float = 0.0
    kernel: KernelKind = "exponential"
    length: float = 1.0
    beta: float = 1.0
    temporal: TemporalSpec = field(default_factory=TemporalSpec)


@dataclass(frozen=True)
class CommonModeSpec:
    """One shared source g(t) with loadings a_i (model C).

    strength: standard deviation of the common-mode term (0 = off)
    loading: uniform (a_i = 1) or radial (a_i = exp(-|r_i - r_c| / decay))
    center: qubit index used as r_c for radial loading (None = layout centroid)
    """

    strength: float = 0.0
    loading: Literal["uniform", "radial"] = "uniform"
    center: int | None = None
    decay: float = 2.0
    temporal: TemporalSpec = field(default_factory=TemporalSpec)


@dataclass(frozen=True)
class LocalSpec:
    """Localised disturbance (model E).

    b_i = amplitude * exp(-|r_i - r_0| / footprint), r_0 = position of `center`
    h(t) = sum_k Theta(t - t_k) exp(-(t - t_k) / tau)
    Bursts occur at `burst_times` plus Poisson events at `burst_rate` per step.
    region_cut: qubits with b_i / amplitude >= region_cut form the planted region.
    """

    amplitude: float = 0.0
    center: int = 0
    footprint: float = 1.0
    tau: float = 20.0
    burst_times: tuple[int, ...] = ()
    burst_rate: float = 0.0
    region_cut: float = 0.3


@dataclass(frozen=True)
class AnomalySpec:
    """One planted anomaly (model F).

    heavy_tail: add amplitude * Student-t(df) noise (unit variance) to `qubits`
    telegraph: add amplitude * random telegraph signal; one shared signal for
        all `qubits` if shared, else one each
    hidden_coupling: `qubits` (two or more) share an extra white source
    regime_change: from step `change_time` on, the spatial field switches to
        `after` (a SpatialSpec); `qubits` is ignored
    """

    kind: AnomalyKind
    qubits: tuple[int, ...] = ()
    amplitude: float = 1.0
    df: float = 3.0
    shared: bool = False
    switch_prob: float = 0.02
    change_time: int | None = None
    after: SpatialSpec | None = None


@dataclass(frozen=True)
class ObservationSpec:
    """How the latent signal xi is seen.

    identity: y = xi
    additive: y = xi + sigma_m * eps
    binary: y ~ Bernoulli(clip(p0 + kappa * xi^2, 0, 1)), a stand-in for
        per-shot error events
    """

    kind: ObservationKind = "identity"
    sigma_m: float = 0.0
    p0: float = 0.01
    kappa: float = 0.01


@dataclass(frozen=True)
class Scenario:
    name: str = "independent"
    topology: Topology = field(default_factory=Topology)
    n_steps: int = 1000
    spatial: SpatialSpec = field(default_factory=SpatialSpec)
    common: CommonModeSpec = field(default_factory=CommonModeSpec)
    local: LocalSpec = field(default_factory=LocalSpec)
    anomalies: tuple[AnomalySpec, ...] = ()
    observation: ObservationSpec = field(default_factory=ObservationSpec)
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def config_hash(self) -> str:
        """Short stable hash of the full configuration (seed included)."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

    def with_seed(self, seed: int) -> "Scenario":
        from dataclasses import replace

        return replace(self, seed=seed)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scenario":
        return _build(cls, data)


# ---------------------------------------------------------------- loading

_NESTED: dict[tuple[type, str], type] = {
    (Scenario, "topology"): Topology,
    (Scenario, "spatial"): SpatialSpec,
    (Scenario, "common"): CommonModeSpec,
    (Scenario, "local"): LocalSpec,
    (Scenario, "observation"): ObservationSpec,
    (SpatialSpec, "temporal"): TemporalSpec,
    (CommonModeSpec, "temporal"): TemporalSpec,
    (AnomalySpec, "after"): SpatialSpec,
}


def _build(cls: type, data: dict[str, Any]):
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__} expects a mapping, got {type(data).__name__}")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown field(s) for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        sub = _NESTED.get((cls, key))
        if sub is not None and value is not None and not is_dataclass(value):
            value = _build(sub, value)
        elif cls is Scenario and key == "anomalies":
            value = tuple(v if is_dataclass(v) else _build(AnomalySpec, v) for v in value)
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def load_scenario(path: str | Path) -> Scenario:
    """Load a Scenario from a TOML file."""
    with open(path, "rb") as fh:
        return Scenario.from_dict(tomllib.load(fh))
