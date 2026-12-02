"""Scenario -> Dataset.

The generator returns the data together with its ground truth, so later
scoring never depends on the code that produced the data.

Ground-truth covariance covers the stationary parts only: spatial field,
common mode and additive anomalies. The localised disturbance is a
transient and is described separately (loadings, profile, region). For a
random-walk law the covariance refers to increments; for periodic laws it
is the ensemble covariance, which can differ strongly from what one
realisation shows (see temporal.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

from qnge import observation as obs
from qnge.config import Scenario
from qnge.rng import stream
from qnge.simulation import sources
from qnge.topology import Layout, build_layout


@dataclass
class GroundTruth:
    covariance: np.ndarray  # lag-0, before any regime change
    covariance_after: np.ndarray | None  # after the regime change, if any
    change_time: int | None
    common_loadings: np.ndarray  # strength * a_i
    local_loadings: np.ndarray  # b_i
    local_profile: np.ndarray  # h(t)
    burst_times: np.ndarray
    region: np.ndarray  # bool, planted local region
    anomaly_qubits: tuple[int, ...]

    @property
    def correlation(self) -> np.ndarray:
        return cov_to_corr(self.covariance)

    @property
    def correlation_after(self) -> np.ndarray | None:
        return None if self.covariance_after is None else cov_to_corr(self.covariance_after)


@dataclass
class Dataset:
    scenario: Scenario
    layout: Layout
    latent: np.ndarray  # xi, (n, T)
    observed: np.ndarray  # y, (n, T)
    truth: GroundTruth
    components: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.latent.shape[0]

    @property
    def n_steps(self) -> int:
        return self.latent.shape[1]

    def save(self, path: str | Path) -> Path:
        """Write a compressed .npz; the scenario is stored as JSON inside."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        t = self.truth
        edges = np.array(sorted(self.layout.graph.edges()), dtype=int).reshape(-1, 2)
        np.savez_compressed(
            path,
            scenario_json=np.array(json.dumps(self.scenario.to_dict(), sort_keys=True)),
            positions=self.layout.positions,
            edges=edges,
            latent=self.latent,
            observed=self.observed,
            covariance=t.covariance,
            covariance_after=t.covariance_after if t.covariance_after is not None else np.empty((0, 0)),
            change_time=np.array(-1 if t.change_time is None else t.change_time),
            common_loadings=t.common_loadings,
            local_loadings=t.local_loadings,
            local_profile=t.local_profile,
            burst_times=t.burst_times,
            region=t.region,
            anomaly_qubits=np.array(t.anomaly_qubits, dtype=int),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        with np.load(path, allow_pickle=False) as z:
            scenario = Scenario.from_dict(json.loads(str(z["scenario_json"])))
            g = nx.Graph()
            g.add_nodes_from(range(z["positions"].shape[0]))
            g.add_edges_from(map(tuple, z["edges"]))
            layout = Layout(positions=z["positions"], graph=g)
            ct = int(z["change_time"])
            cov_after = z["covariance_after"]
            truth = GroundTruth(
                covariance=z["covariance"],
                covariance_after=cov_after if cov_after.size else None,
                change_time=None if ct < 0 else ct,
                common_loadings=z["common_loadings"],
                local_loadings=z["local_loadings"],
                local_profile=z["local_profile"],
                burst_times=z["burst_times"],
                region=z["region"],
                anomaly_qubits=tuple(int(i) for i in z["anomaly_qubits"]),
            )
            return cls(scenario, layout, z["latent"], z["observed"], truth)


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(d, d)
    corr[~np.isfinite(corr)] = 0.0
    np.fill_diagonal(corr, 1.0)
    return corr


def generate(scenario: Scenario) -> Dataset:
    sc = scenario
    T = sc.n_steps
    if T < 2:
        raise ValueError("n_steps must be at least 2")
    seed = sc.seed
    layout = build_layout(sc.topology, stream(seed, "topology"))
    n = layout.n

    # A/B: spatial field (with optional regime change)
    eta, cov_spatial = sources.spatial_field(sc.spatial, layout, T, stream(seed, "spatial"))
    change_time = None
    cov_spatial_after = None
    regime = [a for a in sc.anomalies if a.kind == "regime_change"]
    if len(regime) > 1:
        raise ValueError("at most one regime_change anomaly per scenario")
    if regime:
        r = regime[0]
        if r.after is None or r.change_time is None or not 0 < r.change_time < T:
            raise ValueError("regime_change needs `after` and 0 < change_time < n_steps")
        eta_after, cov_spatial_after = sources.spatial_field(
            r.after, layout, T, stream(seed, "regime_after")
        )
        eta = eta.copy()
        eta[:, r.change_time :] = eta_after[:, r.change_time :]
        change_time = r.change_time

    # C: common mode
    common, a = sources.common_mode(sc.common, layout, T, stream(seed, "common"))
    cov_common = np.outer(a, a)

    # E: localised disturbance
    local, local_truth = sources.local_disturbance(sc.local, layout, T, stream(seed, "local"))

    # F: additive anomalies
    u = np.zeros((n, T))
    cov_anom = np.zeros((n, n))
    anomaly_qubits: list[int] = []
    for k, spec in enumerate(sc.anomalies):
        if spec.kind == "regime_change":
            continue
        uk, ck = sources.anomaly(spec, n, T, stream(seed, f"anomaly-{k}"))
        u += uk
        cov_anom += ck
        anomaly_qubits.extend(int(i) for i in spec.qubits)

    xi = eta + common + local + u
    y = obs.observe(xi, sc.observation, stream(seed, "observation"))

    cov = cov_spatial + cov_common + cov_anom
    cov_after = None if cov_spatial_after is None else cov_spatial_after + cov_common + cov_anom
    truth = GroundTruth(
        covariance=cov,
        covariance_after=cov_after,
        change_time=change_time,
        common_loadings=a,
        local_loadings=local_truth.loadings,
        local_profile=local_truth.profile,
        burst_times=local_truth.burst_times,
        region=local_truth.region,
        anomaly_qubits=tuple(sorted(set(anomaly_qubits))),
    )
    components = {"spatial": eta, "common": common, "local": local, "anomaly": u}
    return Dataset(sc, layout, xi, y, truth, components)
