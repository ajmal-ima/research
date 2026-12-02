"""Validation experiments E1 to E8.

Each experiment plants a known structure, runs the pipeline and scores the
result against the truth. An experiment is:

    grid(profile) -> list of parameter dicts
    trial(params, seed) -> dict of metrics for one repeat
    criteria(summary) -> list of Criterion, evaluated on the aggregated table

The pass marks below were written into this file before any experiment was
run, following section 5 of the phase 1 proposal, and are reported whether
or not the method meets them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from qnge.analysis import communities, metrics, recovery, spectral
from qnge.config import (
    AnomalySpec, CommonModeSpec, LocalSpec, ObservationSpec, Scenario, SpatialSpec, TemporalSpec, Topology,
)
from qnge.network import build, estimators, nulls, rolling
from qnge.network.pipeline import NetworkConfig, analyse
from qnge.simulation.generate import generate

Q = 0.05  # false-discovery rate used throughout
DEFAULT_CFG = NetworkConfig(significance="fisher_teff", rule="significance", q=Q)


@dataclass
class Criterion:
    experiment: str
    description: str
    value: float
    target: str
    passed: bool | None  # None = reported, no pass mark

    def __post_init__(self):
        self.value = float(self.value)
        if self.passed is not None:
            self.passed = bool(self.passed)


@dataclass
class Experiment:
    key: str
    title: str
    grid: Callable[[str], list[dict]]
    trial: Callable[[dict, int], dict]
    criteria: Callable[[pd.DataFrame], list[Criterion]]


def _offdiag(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices(m.shape[0], 1)]


def _row(summary: pd.DataFrame, **where) -> pd.Series:
    sel = np.ones(len(summary), bool)
    for k, v in where.items():
        sel &= summary[k].to_numpy() == v
    rows = summary[sel]
    if len(rows) != 1:
        raise KeyError(f"expected one summary row for {where}, found {len(rows)}")
    return rows.iloc[0]


# ------------------------------------------------------------------ E1

def e1_grid(profile: str) -> list[dict]:
    ns = [16, 36, 64] if profile == "full" else [16, 36]
    ts = [100, 300, 1000, 3000, 10000] if profile == "full" else [100, 1000, 3000]
    return [{"n": n, "t": t} for n in ns for t in ts]


def e1_trial(p: dict, seed: int) -> dict:
    ds = generate(Scenario(topology=Topology("lattice", p["n"]), n_steps=p["t"], seed=seed))
    res = analyse(ds.latent, DEFAULT_CFG)
    r = res.corr
    sp = spectral.spectrum(r, p["t"])
    pv = _offdiag(res.pvalues)
    return {
        "sd_r_sqrt_t": float(_offdiag(r).std() * math.sqrt(p["t"])),
        "top_eig_over_mp_edge": float(sp.eigenvalues[0] / sp.mp_high),
        "pairwise_fpr": float((pv < 0.05).mean()),
        "false_edges": int(res.graph.number_of_edges()),
        "any_false_edge": float(res.graph.number_of_edges() > 0),
    }


def e1_criteria(s: pd.DataFrame) -> list[Criterion]:
    out = []
    for _, row in s.iterrows():
        v = row["sd_r_sqrt_t_mean"]
        out.append(Criterion("E1", f"std of r x sqrt(T), N={int(row.n)}, T={int(row.t)}", v, "within 10% of 1", abs(v - 1) <= 0.1))
    for _, row in s.iterrows():
        v = row["any_false_edge_mean"]
        tol = 2 * math.sqrt(Q * (1 - Q) / row["repeats"])
        out.append(Criterion("E1", f"runs with any false edge at FDR {Q}, N={int(row.n)}, T={int(row.t)}", v,
                             f"<= {Q} (+{tol:.3f} Monte Carlo)", v <= Q + tol))
    return out


# ------------------------------------------------------------------ E2

E2_EDGE_CUT = 0.1


def e2_grid(profile: str) -> list[dict]:
    cs = [0.25, 0.5, 0.75] if profile == "full" else [0.5]
    ls = [0.5, 1.0, 2.0]
    ts = [300, 1000, 3000, 10000] if profile == "full" else [1000, 3000]
    return [{"c": c, "length": l, "t": t} for c in cs for l in ls for t in ts]


def e2_trial(p: dict, seed: int) -> dict:
    sc = Scenario(topology=Topology("lattice", 36), n_steps=p["t"], seed=seed,
                  spatial=SpatialSpec(c=p["c"], length=p["length"]))
    ds = generate(sc)
    res = analyse(ds.latent, DEFAULT_CFG)
    a, l_hat = metrics.fit_correlation_length(res.corr, ds.layout.distances())
    truth = recovery.true_edges(ds.truth.correlation, E2_EDGE_CUT)
    es = recovery.edge_scores(res.mask, truth)
    err = recovery.estimation_error(res.corr, ds.truth.correlation)
    return {
        "length_hat": l_hat,
        "length_rel_err": (l_hat - p["length"]) / p["length"],
        "abs_length_rel_err": abs(l_hat - p["length"]) / p["length"],
        "c_hat": a,
        "edge_precision": es["precision"],
        "edge_recall": es["recall"],
        "edge_f1": es["f1"],
        "edge_auc": recovery.edge_auc(res.corr, truth),
        "corr_rel_frobenius": err["rel_frobenius"],
    }


def e2_criteria(s: pd.DataFrame) -> list[Criterion]:
    out = []
    for _, row in s[(s.c == 0.5) & (s.t == 3000)].iterrows():
        v = row["abs_length_rel_err_mean"]
        out.append(Criterion("E2", f"mean abs. relative error of fitted length, c=0.5, T=3000, l={row.length:g}",
                             v, "< 0.15", v < 0.15))
    return out


# ------------------------------------------------------------------ E3a: BBP

E3_N, E3_T = 36, 3000


def bbp_threshold_strength(n: int, t: int) -> float:
    """Common-mode strength s at which the spike crosses the BBP threshold.

    Uniform loadings give pairwise correlation rho = s^2 / (1 + s^2), one
    population eigenvalue lambda = 1 + (n - 1) rho over a bulk at 1 - rho.
    Relative to the bulk the spike is l = lambda / (1 - rho); the sample
    eigenvalue separates from the bulk when l > 1 + sqrt(q), q = n / t.
    """
    q = n / t
    lo, hi = 0.0, 1.0
    for _ in range(100):
        s = 0.5 * (lo + hi)
        rho = s * s / (1 + s * s)
        ell = (1 + (n - 1) * rho) / (1 - rho)
        lo, hi = (s, hi) if ell < 1 + math.sqrt(q) else (lo, s)
    return 0.5 * (lo + hi)


def bbp_prediction(s: float, n: int, t: int) -> tuple[float, float]:
    """(spike relative to bulk, predicted top sample eigenvalue)."""
    q = n / t
    rho = s * s / (1 + s * s)
    bulk = 1 - rho
    ell = (1 + (n - 1) * rho) / bulk
    if ell > 1 + math.sqrt(q):
        top = bulk * ell * (1 + q / (ell - 1))
    else:
        top = bulk * (1 + math.sqrt(q)) ** 2
    return ell, top


def e3a_grid(profile: str) -> list[dict]:
    return [{"strength": s} for s in [0.0, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]]


def e3a_trial(p: dict, seed: int) -> dict:
    ds = generate(Scenario(topology=Topology("lattice", E3_N), n_steps=E3_T, seed=seed,
                           common=CommonModeSpec(strength=p["strength"])))
    sp = spectral.spectrum(estimators.pearson(ds.latent), E3_T)
    ell, pred = bbp_prediction(p["strength"], E3_N, E3_T)
    return {
        "top_eig": float(sp.eigenvalues[0]),
        "detected": float(sp.eigenvalues[0] > sp.mp_high),
        "predicted_top": pred,
        "spike_over_threshold": ell / (1 + math.sqrt(E3_N / E3_T)),
    }


def e3a_criteria(s: pd.DataFrame) -> list[Criterion]:
    s = s.sort_values("strength")
    x, y = s["strength"].to_numpy(), s["detected_mean"].to_numpy()
    s_star = bbp_threshold_strength(E3_N, E3_T)
    idx = np.flatnonzero(y >= 0.5)
    if idx.size == 0:
        s50 = float("nan")
    elif idx[0] == 0:
        s50 = float(x[0])
    else:
        i = idx[0]
        s50 = float(x[i - 1] + (0.5 - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))
    step = float(np.diff(x).max())
    out = [Criterion("E3", f"strength where detection reaches 50% (theory s* = {s_star:.3f})", s50,
                     f"within one grid step ({step:.2f}) of s*", abs(s50 - s_star) <= step)]
    well = s[s["spike_over_threshold_mean"] > 1.5]
    if len(well):
        rel = float(np.max(np.abs(well["top_eig_mean"] / well["predicted_top_mean"] - 1)))
        out.append(Criterion("E3", "max relative error of mean top eigenvalue vs BBP prediction (spike > 1.5x threshold)",
                             rel, "< 0.05", rel < 0.05))
    return out


# ------------------------------------------------------------------ E3b: spatial under common mode

E3B_METHODS = {
    "pearson": NetworkConfig(significance="fisher_teff", rule="significance", q=Q),
    "remove_modes": NetworkConfig(estimator="remove_modes", modes_removed=1, significance="fisher_teff", rule="significance", q=Q),
    "partial": NetworkConfig(estimator="partial", partial_method="ledoit_wolf", significance="fisher_teff", rule="significance", q=Q),
}


def e3b_grid(profile: str) -> list[dict]:
    return [{"strength": s, "method": m} for s in [0.0, 0.5, 1.0, 1.5] for m in E3B_METHODS]


def e3b_trial(p: dict, seed: int) -> dict:
    ds = generate(Scenario(topology=Topology("lattice", 36), n_steps=E3_T, seed=seed,
                           spatial=SpatialSpec(c=0.4, length=1.0), common=CommonModeSpec(strength=p["strength"])))
    res = analyse(ds.latent, E3B_METHODS[p["method"]])
    # Truth: the spatial structure alone (pairs with planted spatial correlation > 0.1),
    # which here is exactly the set of physical lattice neighbours.
    spatial_corr = 0.4 * np.exp(-ds.layout.distances() / 1.0)
    truth = recovery.true_edges(spatial_corr, 0.1)
    es = recovery.edge_scores(res.mask, truth)
    return {"edge_precision": es["precision"], "edge_recall": es["recall"], "edge_f1": es["f1"],
            "edge_auc": recovery.edge_auc(res.corr, truth), "edges": int(res.mask.sum() // 2)}


def e3b_criteria(s: pd.DataFrame) -> list[Criterion]:
    out = []
    for st in [0.5, 1.0, 1.5]:
        best = s[(s.strength == st) & (s.method != "pearson")]["edge_f1_mean"].max()
        out.append(Criterion("E3", f"best edge F1 after common-mode correction, strength={st:g}", float(best),
                             ">= 0.8", best >= 0.8))
        raw = float(_row(s, strength=st, method="pearson")["edge_f1_mean"])
        out.append(Criterion("E3", f"edge F1 with no correction (Pearson), strength={st:g}", raw, "reported", None))
    return out


# ------------------------------------------------------------------ E4: localised disturbance

def e4_grid(profile: str) -> list[dict]:
    return [{"amplitude": a} for a in [1.0, 2.0, 4.0, 8.0]]


def e4_trial(p: dict, seed: int) -> dict:
    ds = generate(Scenario(topology=Topology("lattice", 36), n_steps=3000, seed=seed,
                           local=LocalSpec(amplitude=p["amplitude"], center=14, footprint=1.2, tau=30.0,
                                           burst_rate=0.002, region_cut=0.3)))
    res = analyse(ds.latent, DEFAULT_CFG)
    import networkx as nx

    comps = [c for c in nx.connected_components(res.graph) if len(c) >= 2]
    found = np.zeros(ds.n, bool)
    if comps:
        found[list(max(comps, key=len))] = True
    region = ds.truth.region
    ss = recovery.set_scores(found, region)
    strength = metrics.strength(res.graph)
    from sklearn.metrics import roc_auc_score

    return {
        "region_precision": ss["precision"],
        "region_recall": ss["recall"],
        "region_found": float(found.any()),
        "ari": recovery.cluster_scores(region.astype(int), found.astype(int))["ari"],
        "strength_auc": float(roc_auc_score(region, strength)) if strength.any() else 0.5,
        "n_bursts": len(ds.truth.burst_times),
    }


def e4_criteria(s: pd.DataFrame) -> list[Criterion]:
    out = []
    for a in [2.0, 4.0, 8.0]:
        row = _row(s, amplitude=a)
        p, r = row["region_precision_mean"], row["region_recall_mean"]
        out.append(Criterion("E4", f"region precision, amplitude={a:g}", p, ">= 0.8", bool(p >= 0.8)))
        out.append(Criterion("E4", f"region recall, amplitude={a:g}", r, ">= 0.8", bool(r >= 0.8)))
    return out


# ------------------------------------------------------------------ E5: regime change

E5_T, E5_CHANGE = 6000, 3000
E5_ALARM = 1.5  # alarm when max window-to-window change exceeds 1.5 x null level


def e5_grid(profile: str) -> list[dict]:
    return [{"window": w} for w in [200, 500, 1000]]


def _e5_scenario(seed: int, change: bool) -> Scenario:
    anomalies = (AnomalySpec("regime_change", change_time=E5_CHANGE, after=SpatialSpec(c=0.6, length=3.0)),) if change else ()
    return Scenario(topology=Topology("lattice", 25), n_steps=E5_T, seed=seed,
                    spatial=SpatialSpec(c=0.6, length=0.5), anomalies=anomalies)


def e5_trial(p: dict, seed: int) -> dict:
    w = p["window"]
    out = {}
    for label, change in [("change", True), ("null", False)]:
        ds = generate(_e5_scenario(seed, change))
        rr = rolling.rolling(ds.latent, window=w, step=w // 2)
        k = int(np.nanargmax(rr.frobenius))
        out[f"{label}_max_over_null"] = float(rr.frobenius[k] / rr.null_frobenius)
        out[f"{label}_alarm"] = float(rr.frobenius[k] > E5_ALARM * rr.null_frobenius)
        if change:
            err = abs(rr.centres[k] - E5_CHANGE)
            out["change_time_error"] = float(err)
            out["located_within_window"] = float(err <= w)
    return out


def e5_criteria(s: pd.DataFrame) -> list[Criterion]:
    out = []
    for _, row in s.iterrows():
        out.append(Criterion("E5", f"change located within one window, w={int(row.window)}",
                             row["located_within_window_mean"], ">= 0.9", row["located_within_window_mean"] >= 0.9))
        out.append(Criterion("E5", f"false-alarm rate on unchanged data, w={int(row.window)}",
                             row["null_alarm_mean"], "<= 0.05", row["null_alarm_mean"] <= 0.05))
    return out


# ------------------------------------------------------------------ E6: temporal laws, spurious edges

E6_LAWS = {
    "white": TemporalSpec("white"),
    "ou_0.9": TemporalSpec("ou", phi=0.9),
    "ou_0.98": TemporalSpec("ou", phi=0.98),
    "power_law_1": TemporalSpec("power_law", alpha=1.0),
    "random_walk": TemporalSpec("random_walk"),
    "periodic": TemporalSpec("periodic", frequency=0.05),
}
E6_TESTS = {
    "fisher_naive": NetworkConfig(significance="fisher", rule="significance", q=Q),
    "fisher_teff": NetworkConfig(significance="fisher_teff", rule="significance", q=Q),
    "surrogate": NetworkConfig(significance="surrogate", n_surrogates=99, rule="significance", q=Q),
    "differenced_teff": NetworkConfig(diff_order=1, significance="fisher_teff", rule="significance", q=Q),
}


def e6_grid(profile: str) -> list[dict]:
    return [{"law": l, "test": t} for l in E6_LAWS for t in E6_TESTS]


def e6_trial(p: dict, seed: int) -> dict:
    ds = generate(Scenario(topology=Topology("chain", 16), n_steps=1000, seed=seed,
                           spatial=SpatialSpec(c=0.0, temporal=E6_LAWS[p["law"]])))
    cfg = E6_TESTS[p["test"]]
    from dataclasses import replace

    res = analyse(ds.latent, replace(cfg, seed=seed))
    pv = _offdiag(res.pvalues)
    return {"pairwise_fpr": float((pv < 0.05).mean()),
            "any_false_edge": float(res.graph.number_of_edges() > 0),
            "false_edges": int(res.graph.number_of_edges())}


def e6_criteria(s: pd.DataFrame) -> list[Criterion]:
    out = []
    for _, row in s.iterrows():
        corrected = row["test"] in ("fisher_teff", "surrogate")
        v = row["pairwise_fpr_mean"]
        if corrected and row["law"] != "random_walk":
            out.append(Criterion("E6", f"pairwise false-positive rate, {row.law}, {row.test}", v, "<= 0.075", v <= 0.075))
        else:
            out.append(Criterion("E6", f"pairwise false-positive rate, {row.law}, {row.test}", v, "reported (nominal 0.05)", None))
    return out


# ------------------------------------------------------------------ E7: observation layer

E7_CUT = 0.1


def e7_grid(profile: str) -> list[dict]:
    ts = [3000, 10000]
    obs = [("identity", 0.0)] + [("additive", s) for s in [0.5, 1.0, 2.0]] + [("binary", k) for k in [0.02, 0.1, 0.5]]
    return [{"obs": o, "level": lv, "t": t} for o, lv in obs for t in ts]


def e7_trial(p: dict, seed: int) -> dict:
    if p["obs"] == "identity":
        ob = ObservationSpec("identity")
    elif p["obs"] == "additive":
        ob = ObservationSpec("additive", sigma_m=p["level"])
    else:
        ob = ObservationSpec("binary", p0=0.02, kappa=p["level"])
    ds = generate(Scenario(topology=Topology("lattice", 36), n_steps=p["t"], seed=seed,
                           spatial=SpatialSpec(c=0.5, length=1.5), observation=ob))
    res = analyse(ds.observed, DEFAULT_CFG)
    truth = recovery.true_edges(ds.truth.correlation, E7_CUT)
    es = recovery.edge_scores(res.mask, truth)
    return {"edge_precision": es["precision"], "edge_recall": es["recall"], "edge_f1": es["f1"],
            "edge_auc": recovery.edge_auc(res.corr, truth),
            "event_rate": float(ds.observed.mean()) if p["obs"] == "binary" else float("nan")}


def e7_criteria(s: pd.DataFrame) -> list[Criterion]:
    return [Criterion("E7", f"edge F1, {row.obs} {row.level:g}, T={int(row.t)}", row["edge_f1_mean"], "reported", None)
            for _, row in s.iterrows()]


# ------------------------------------------------------------------ E8: anomalies

def e8_grid(profile: str) -> list[dict]:
    return [{"case": "mixed"}]


def e8_trial(p: dict, seed: int) -> dict:
    anomalies = (
        AnomalySpec("heavy_tail", qubits=(14,), amplitude=1.0, df=3.0),
        AnomalySpec("telegraph", qubits=(5, 30), amplitude=0.7, shared=True, switch_prob=0.01),
        AnomalySpec("hidden_coupling", qubits=(0, 35), amplitude=0.5),
    )
    ds = generate(Scenario(topology=Topology("lattice", 36), n_steps=3000, seed=seed,
                           spatial=SpatialSpec(c=0.5, length=1.0), anomalies=anomalies))
    res = analyse(ds.latent, DEFAULT_CFG)
    kurt = res.node_stats.kurtosis
    d = ds.layout.distances()
    a, l = metrics.fit_correlation_length(res.corr, d)
    resid = res.corr - a * np.exp(-d / l)
    iu = np.triu_indices(ds.n, 1)
    scores = resid[iu]
    pairs = list(zip(iu[0].tolist(), iu[1].tolist()))
    order = np.argsort(-scores)
    top2 = {pairs[i] for i in order[:2]}
    return {
        "heavy_tail_rank": recovery.rank_of(kurt, 14),
        "heavy_tail_top": float(recovery.rank_of(kurt, 14) == 1),
        "telegraph_pair_top2": float((5, 30) in top2),
        "coupled_pair_top2": float((0, 35) in top2),
        "telegraph_pair_is_edge": float(res.mask[5, 30]),
        "coupled_pair_is_edge": float(res.mask[0, 35]),
    }


def e8_criteria(s: pd.DataFrame) -> list[Criterion]:
    row = s.iloc[0]
    return [
        Criterion("E8", "heavy-tailed qubit ranked first by kurtosis", row["heavy_tail_top_mean"], ">= 0.9", row["heavy_tail_top_mean"] >= 0.9),
        Criterion("E8", "shared-fluctuator pair among the top 2 distance-adjusted residuals", row["telegraph_pair_top2_mean"], ">= 0.9", row["telegraph_pair_top2_mean"] >= 0.9),
        Criterion("E8", "hidden-coupling pair among the top 2 distance-adjusted residuals", row["coupled_pair_top2_mean"], ">= 0.9", row["coupled_pair_top2_mean"] >= 0.9),
    ]


EXPERIMENTS: dict[str, Experiment] = {
    "E1": Experiment("E1", "Independent noise: correlations shrink as 1/sqrt(T), no false edges", e1_grid, e1_trial, e1_criteria),
    "E2": Experiment("E2", "Spatial noise: recover the correlation length and edges", e2_grid, e2_trial, e2_criteria),
    "E3a": Experiment("E3a", "Common mode: spike detection against the BBP threshold", e3a_grid, e3a_trial, e3a_criteria),
    "E3b": Experiment("E3b", "Common mode: recover hidden spatial edges after correction", e3b_grid, e3b_trial, e3b_criteria),
    "E4": Experiment("E4", "Localised disturbance: find the affected region", e4_grid, e4_trial, e4_criteria),
    "E5": Experiment("E5", "Regime change: locate it with rolling networks", e5_grid, e5_trial, e5_criteria),
    "E6": Experiment("E6", "Temporal laws: spurious edges and their corrections", e6_grid, e6_trial, e6_criteria),
    "E7": Experiment("E7", "Observation layer: recovery from noisy or binary data", e7_grid, e7_trial, e7_criteria),
    "E8": Experiment("E8", "Anomalies: heavy tails, shared fluctuator, hidden coupling", e8_grid, e8_trial, e8_criteria),
}
