"""Compute layer behind the dashboard.

Everything here is plain Python and NumPy, so it can be tested without
Streamlit. Scenarios and analysis settings travel as plain dicts, which
makes them easy to cache, to show and to copy into a TOML file.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from qnge.analysis import metrics, recovery
from qnge.analysis.communities import CommunityResult, correlation_communities
from qnge.analysis.spectral import Spectrum, spectrum
from qnge.config import Scenario, load_scenario
from qnge.network.pipeline import NetworkConfig, NetworkResult, analyse
from qnge.network.rolling import RollingResult, rolling
from qnge.simulation.generate import Dataset, generate

PRESET_DIR = Path(__file__).resolve().parents[2] / "configs" / "scenarios"

# Short, plain descriptions shown next to each preset.
PRESET_NOTES = {
    "a-independent": "No correlation at all. Any edge you see is a false positive.",
    "b-spatial": "Noise shared between nearby qubits, fading with distance.",
    "c-common-mode": "A spatial field plus one source felt by every qubit, which correlates every pair.",
    "d-slow-drift": "Independent qubits whose noise drifts slowly. A naive test sees many false edges.",
    "d-power-law": "Spatially correlated 1/f noise on a ring.",
    "e-local-burst": "Independent noise plus bursts that hit one region of the chip.",
    "f-anomalies": "A heavy-tailed qubit, a shared two-level fluctuator and a hidden coupling.",
    "f-regime-change": "The correlation length jumps from 0.5 to 3 spacings halfway through.",
    "obs-binary": "Spatial noise seen only through rare binary error events.",
}


def presets() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.toml"))


def preset_dict(name: str) -> dict[str, Any]:
    return load_scenario(PRESET_DIR / f"{name}.toml").to_dict()


def apply_overrides(scenario: dict[str, Any], *, seed: int | None = None, n_steps: int | None = None,
                    c: float | None = None, length: float | None = None, law: str | None = None,
                    phi: float | None = None, alpha: float | None = None,
                    common_strength: float | None = None, observation: str | None = None,
                    sigma_m: float | None = None, kappa: float | None = None) -> dict[str, Any]:
    """Return a copy of a scenario dict with the dashboard's adjustable fields replaced."""
    d = copy.deepcopy(scenario)
    if seed is not None:
        d["seed"] = int(seed)
    if n_steps is not None:
        d["n_steps"] = int(n_steps)
        # keep planted events inside the record
        d["local"]["burst_times"] = [t for t in d["local"]["burst_times"] if t < n_steps]
        for a in d["anomalies"]:
            if a.get("kind") == "regime_change" and a.get("change_time", 0) >= n_steps:
                a["change_time"] = n_steps // 2
    sp = d["spatial"]
    if c is not None:
        sp["c"] = float(c)
    if length is not None:
        sp["length"] = float(length)
    if law is not None:
        sp["temporal"]["law"] = law
    if phi is not None:
        sp["temporal"]["phi"] = float(phi)
    if alpha is not None:
        sp["temporal"]["alpha"] = float(alpha)
    if common_strength is not None:
        d["common"]["strength"] = float(common_strength)
    if observation is not None:
        d["observation"]["kind"] = observation
    if sigma_m is not None:
        d["observation"]["sigma_m"] = float(sigma_m)
    if kappa is not None:
        d["observation"]["kappa"] = float(kappa)
    Scenario.from_dict(d)  # validates
    return d


@dataclass
class Exploration:
    dataset: Dataset
    result: NetworkResult
    spectrum: Spectrum
    communities: CommunityResult
    summary: dict[str, float]
    physical: dict[str, object]
    fit: tuple[float, float] | None
    truth_corr: np.ndarray
    edge_auc: float | None
    distances: np.ndarray

    @property
    def n(self) -> int:
        return self.dataset.observed.shape[0]

    def degree(self) -> np.ndarray:
        return metrics.degree(self.result.graph)

    def strength(self) -> np.ndarray:
        return metrics.strength(self.result.graph)

    def t_eff_scalar(self) -> float:
        t = self.result.t_eff
        if np.ndim(t) == 0:
            return float(t)
        iu = np.triu_indices(self.n, 1)
        return float(np.median(np.asarray(t)[iu]))

    def edge_table(self) -> list[dict[str, float]]:
        rows = []
        for u, v, d in sorted(self.result.graph.edges(data=True), key=lambda e: -e[2]["weight"]):
            rows.append({"qubit_a": u, "qubit_b": v, "r": round(d["corr"], 4),
                         "p_value": d.get("pvalue", np.nan), "ci_low": d.get("ci_low", np.nan),
                         "ci_high": d.get("ci_high", np.nan),
                         "physical_distance": round(float(self.distances[u, v]), 3),
                         "planted_r": round(float(self.truth_corr[u, v]), 4)})
        return rows


def explore(scenario: dict[str, Any], config: dict[str, Any]) -> Exploration:
    sc = Scenario.from_dict(scenario)
    ds = generate(sc)
    cfg = NetworkConfig(**config)
    res = analyse(ds.observed, cfg)
    t_used = res.n_steps_used or ds.observed.shape[1]
    spec = spectrum(res.corr, t_used)
    comm = correlation_communities(res.corr, t_used, seed=cfg.seed)
    dist = ds.layout.distances()
    try:
        fit = metrics.fit_correlation_length(res.corr, dist)
        if not np.all(np.isfinite(fit)) or fit[1] <= 0 or fit[0] < 0.05 \
                or fit[1] > 2 * dist.max():  # flat or degenerate fit: no length scale
            fit = None
    except (RuntimeError, ValueError):
        fit = None
    truth = ds.truth.correlation
    planted = recovery.true_edges(truth, 0.1)
    iu = np.triu_indices(truth.shape[0], 1)
    auc = None
    if 0 < planted[iu].sum() < len(iu[0]):
        auc = float(recovery.edge_auc(np.abs(res.corr), planted))
    return Exploration(ds, res, spec, comm, metrics.summary(res.graph),
                       metrics.compare_with_physical(res.graph, ds.layout.graph), fit, truth, auc, dist)


def explore_rolling(observed: np.ndarray, window: int, diff_order: int = 0) -> RollingResult:
    x = np.diff(observed, n=diff_order, axis=1) if diff_order else observed
    return rolling(x, window)


def default_config() -> dict[str, Any]:
    return asdict(NetworkConfig())


def cautions(scenario: dict[str, Any], ex: Exploration) -> list[str]:
    """Plain warnings about what this particular result can and cannot show."""
    out = []
    law = scenario["spatial"]["temporal"]["law"]
    sig = ex.result.config.significance
    if law != "white" and sig in ("none", "fisher"):
        out.append("The noise is autocorrelated but the test assumes independent samples, "
                   "so many edges are likely to be false. Try the effective-sample-size test or surrogates.")
    if law == "random_walk" and ex.result.config.diff_order == 0:
        out.append("Random walks are not stationary. Only differencing (order 1) gives trustworthy edges here.")
    if law == "periodic" and sig == "fisher_teff":
        out.append("Same-frequency periodic noise correlates within one record by chance of phase. "
                   "The effective-sample-size test cannot correct that; phase surrogates can.")
    if law != "white" and ex.spectrum.n_signal:
        out.append("The Marchenko-Pastur noise edge assumes white noise, so eigenvalues above it "
                   "are weaker evidence of shared structure for this time law.")
    if scenario["common"]["strength"] > 0 and ex.result.config.estimator in ("pearson", "spearman", "ledoit_wolf"):
        out.append("A common mode correlates every pair and hides the spatial pattern. "
                   "Partial correlation or mode removal separates them better.")
    if scenario["observation"]["kind"] == "binary":
        out.append("Binary error events carry little information about the underlying noise at these record lengths.")
    out.append("A correlation edge says two qubits' noise moves together. It does not show that one causes the other, "
               "and it is not the same as a physical link.")
    return out


def graph_without_weak(g: nx.Graph, min_abs: float) -> nx.Graph:
    h = nx.Graph()
    h.add_nodes_from(g.nodes(data=True))
    h.add_edges_from((u, v, d) for u, v, d in g.edges(data=True) if d["weight"] >= min_abs)
    return h


def drawing_threshold(g: nx.Graph, n: int, per_node: int = 3) -> float:
    """Smallest |r| (rounded up to 0.01) that leaves about per_node * n edges
    to draw. Past that, straight-line drawings turn into a solid mesh."""
    w = np.sort([d["weight"] for *_, d in g.edges(data=True)])[::-1]
    cap = per_node * n
    if len(w) <= cap:
        return 0.0
    return float(min(0.9, np.floor(w[cap] * 100) / 100 + 0.01))
