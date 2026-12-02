"""Quantum Noise Graph Explorer: interactive dashboard.

Run from the project folder with:

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

try:
    import qnge  # noqa: F401
except ModuleNotFoundError:  # not installed (for example on Streamlit Community Cloud)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from qnge import explore as ex_mod
from qnge.plots import heatmap, network, stats, timeseries

st.set_page_config(page_title="Quantum Noise Graph Explorer", layout="wide",
                   initial_sidebar_state="expanded")

LAWS = ["white", "ou", "power_law", "random_walk", "periodic", "telegraph"]
LAW_LABELS = {"white": "white", "ou": "slow drift (AR(1))", "power_law": "1/f power law",
              "random_walk": "random walk", "periodic": "periodic", "telegraph": "telegraph (two-level)"}
ESTIMATORS = {"pearson": "Pearson correlation", "spearman": "Spearman (rank) correlation",
              "ledoit_wolf": "Ledoit-Wolf shrinkage", "partial": "Partial correlation",
              "remove_modes": "Correlation after removing top modes"}
SIGNIFICANCE = {"fisher_teff": "Fisher test, effective sample size", "fisher": "Fisher test, naive",
                "surrogate": "Phase-randomised surrogates", "none": "No test"}
RULES = {"significance": "Significant at false-discovery rate q", "threshold": "|r| above a threshold",
         "density": "Strongest fraction of pairs", "mst": "Minimum spanning tree"}
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


@st.cache_data(show_spinner="Simulating and building the network...", max_entries=32)
def run(scenario_json: str, config_json: str):
    return ex_mod.explore(json.loads(scenario_json), json.loads(config_json))


@st.cache_data(show_spinner="Computing rolling windows...", max_entries=32)
def run_rolling(scenario_json: str, config_json: str, window: int):
    ex = run(scenario_json, config_json)
    return ex_mod.explore_rolling(ex.dataset.observed, window, json.loads(config_json)["diff_order"])


# ------------------------------------------------------------------ sidebar

def scenario_controls(key: str, default_preset: str) -> dict:
    names = ex_mod.presets()
    preset = st.selectbox("Scenario", names, index=names.index(default_preset), key=f"{key}-preset",
                          format_func=lambda s: s.split("-", 1)[1].replace("-", " "))
    st.caption(ex_mod.PRESET_NOTES.get(preset, ""))
    base = ex_mod.preset_dict(preset)
    k = f"{key}-{preset}"  # per-preset widget keys: switching preset restores its own values
    with st.expander("Adjust the noise", expanded=False):
        sp = base["spatial"]
        seed = st.number_input("Random seed", 0, 10_000, int(base["seed"]), key=f"{k}-seed")
        lengths = sorted({500, 1000, 2000, 3000, 4000, 6000, 10000, int(base["n_steps"])})
        n_steps = st.select_slider("Record length (time steps)", lengths, value=int(base["n_steps"]),
                                   key=f"{k}-T")
        c = st.slider("Shared spatial fraction c", 0.0, 1.0, float(sp["c"]), 0.05, key=f"{k}-c",
                      help="Fraction of each qubit's noise variance shared with its neighbours.")
        length = st.slider("Correlation length (spacings)", 0.1, 5.0, float(sp["length"]), 0.1, key=f"{k}-l")
        law = st.selectbox("Time law", LAWS, index=LAWS.index(sp["temporal"]["law"]), key=f"{k}-law",
                           format_func=LAW_LABELS.get)
        phi = alpha = None
        if law == "ou":
            phi = st.slider("Memory phi", 0.0, 0.995, float(sp["temporal"]["phi"]), 0.005, key=f"{k}-phi")
        if law == "power_law":
            alpha = st.slider("Spectral exponent alpha", 0.0, 2.0, float(sp["temporal"]["alpha"]), 0.1,
                              key=f"{k}-alpha")
        common = st.slider("Common-mode strength", 0.0, 1.5, float(base["common"]["strength"]), 0.05,
                           key=f"{k}-common", help="One source felt by every qubit.")
        obs = st.selectbox("Observation", ["identity", "additive", "binary"],
                           index=["identity", "additive", "binary"].index(base["observation"]["kind"]),
                           key=f"{k}-obs",
                           format_func={"identity": "noise signal itself", "additive": "with measurement noise",
                                        "binary": "binary error events"}.get)
        sigma_m = kappa = None
        if obs == "additive":
            sigma_m = st.slider("Measurement noise sigma", 0.0, 3.0, max(float(base["observation"]["sigma_m"]), 1.0),
                                0.1, key=f"{k}-sm")
        if obs == "binary":
            kappa = st.slider("Error sensitivity kappa", 0.0, 1.0, float(base["observation"]["kappa"]), 0.01,
                              key=f"{k}-kappa")
    return ex_mod.apply_overrides(base, seed=seed, n_steps=n_steps, c=c, length=length, law=law, phi=phi,
                                  alpha=alpha, common_strength=common, observation=obs, sigma_m=sigma_m,
                                  kappa=kappa)


def analysis_controls() -> dict:
    cfg = ex_mod.default_config()
    cfg["diff_order"] = st.radio("Preprocess", [0, 1], horizontal=True,
                                 format_func=lambda d: "raw values" if d == 0 else "differences", key="diff")
    cfg["estimator"] = st.selectbox("Estimator", list(ESTIMATORS), format_func=ESTIMATORS.get, key="est")
    if cfg["estimator"] == "partial":
        cfg["partial_method"] = st.selectbox("Precision matrix", ["ledoit_wolf", "sample", "glasso"], key="pm",
                                             format_func={"ledoit_wolf": "Ledoit-Wolf", "sample": "sample",
                                                          "glasso": "graphical lasso"}.get)
    if cfg["estimator"] == "remove_modes":
        cfg["modes_removed"] = st.slider("Modes removed", 1, 5, 1, key="modes")
    cfg["significance"] = st.selectbox("Significance test", list(SIGNIFICANCE), format_func=SIGNIFICANCE.get,
                                       key="sig")
    if cfg["significance"] == "surrogate":
        cfg["n_surrogates"] = st.select_slider("Surrogates", [50, 100, 200, 500], value=100, key="nsur")
    rules = list(RULES) if cfg["significance"] != "none" else [r for r in RULES if r != "significance"]
    cfg["rule"] = st.selectbox("Keep edges", rules, format_func=RULES.get, key="rule")
    if cfg["rule"] == "significance":
        cfg["q"] = st.select_slider("False-discovery rate q", [0.001, 0.01, 0.05, 0.1, 0.2], value=0.05, key="q")
    elif cfg["rule"] == "threshold":
        cfg["tau"] = st.slider("Threshold on |r|", 0.0, 0.9, 0.2, 0.01, key="tau")
    elif cfg["rule"] == "density":
        cfg["fraction"] = st.slider("Fraction of pairs kept", 0.01, 0.5, 0.1, 0.01, key="frac")
    return cfg


with st.sidebar:
    st.markdown("### Quantum Noise Graph Explorer")
    st.caption("Synthetic correlated qubit noise, read as a network. Nodes are qubits; "
               "edges are statistical correlations between their noise signals.")
    st.markdown("#### Noise")
    scenario = scenario_controls("a", "b-spatial")
    st.markdown("#### Network")
    config = analysis_controls()

s_json, c_json = json.dumps(scenario, sort_keys=True), json.dumps(config, sort_keys=True)
ex = run(s_json, c_json)
ds, res = ex.dataset, ex.result

# ------------------------------------------------------------------ header

st.markdown("## Quantum Noise Graph Explorer")
st.caption("An independent computational research project by Ajmal. All data on this page is simulated; "
           "nothing here is measured on a real device.")

cols = st.columns(7)
tiles = [("Qubits", f"{ex.n}"), ("Time steps", f"{res.n_steps_used or ds.observed.shape[1]:,}"),
         ("Mean variance", f"{np.mean(res.node_stats.variance):.2f}"),
         ("Mean |r|", f"{np.mean(np.abs(res.corr[np.triu_indices(ex.n, 1)])):.3f}"),
         ("Edges", f"{int(ex.summary['edges'])}"), ("Components", f"{int(ex.summary['components'])}"),
         ("Modes above noise edge", f"{ex.spectrum.n_signal}")]
for col, (label, value) in zip(cols, tiles):
    col.metric(label, value)

tab_net, tab_heat, tab_time, tab_stats, tab_cmp, tab_about = st.tabs(
    ["Network", "Correlation matrix", "Over time", "Statistics", "Compare", "Method"])

# ------------------------------------------------------------------ network

with tab_net:
    left, right = st.columns([3, 1])
    with right:
        colour_by = st.selectbox("Colour qubits by", ["variance", "autocorrelation time", "kurtosis",
                                                      "degree", "community"], key="colour")
        auto = ex_mod.drawing_threshold(res.graph, ex.n)
        min_r = st.slider("Hide drawn edges with |r| below", 0.0, 0.9, auto, 0.01,
                          key=f"minr-{hash((s_json, c_json))}",
                          help="Only changes the drawing. Statistics use every kept edge.")
        show_phys = st.toggle("Show physical links", value=True, key="phys")
        st.markdown("**Correlation graph against physical links**")
        p = ex.physical
        st.markdown(f"- shared edges: **{p['shared']}**\n- correlation only: **{len(p['corr_only'])}**\n"
                    f"- physical only: **{len(p['phys_only'])}**\n- Jaccard overlap: **{p['jaccard']:.2f}**")
        st.caption("The physical graph is the chip's wiring or nearest neighbours. The correlation graph is "
                   "estimated from noise. They are different objects and need not agree.")
    with left:
        colour = {"variance": res.node_stats.variance, "autocorrelation time": res.node_stats.autocorr_time,
                  "kurtosis": res.node_stats.kurtosis, "degree": ex.degree(),
                  "community": ex.communities.labels.astype(float)}[colour_by]
        hl = np.zeros(ex.n, bool)
        hl[list(ds.truth.anomaly_qubits)] = True
        if ds.truth.region is not None:
            hl |= np.asarray(ds.truth.region, bool)
        g_draw = ex_mod.graph_without_weak(res.graph, min_r)
        fig = network.network_figure(ds.layout.positions, g_draw, g_phys=ds.layout.graph if show_phys else None,
                                     node_color=colour, color_label=colour_by, highlight=hl if hl.any() else None,
                                     node_text=network.node_hover(res.node_stats, ex.degree(), ex.strength()),
                                     height=560)
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        drawn = g_draw.number_of_edges()
        if drawn < res.graph.number_of_edges():
            st.caption(f"Drawing the {drawn} strongest of {res.graph.number_of_edges()} kept edges "
                       f"(|r| at least {min_r:.2f}). Move the slider to show more.")
        if hl.any():
            st.caption("Qubits with a dark outline are where an anomaly or a local disturbance was planted.")
    with st.expander(f"Edge table ({int(ex.summary['edges'])} edges)"):
        table = pd.DataFrame(ex.edge_table())
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button("Download edges as CSV", table.to_csv(index=False).encode(), "edges.csv", "text/csv")

# ------------------------------------------------------------------ heatmap

with tab_heat:
    order_by = st.radio("Order qubits by", ["index", "community"], horizontal=True, key="order")
    order = np.argsort(ex.communities.labels, kind="stable") if order_by == "community" else None
    iu = np.triu_indices(ex.n, 1)
    top = max(np.abs(res.corr[iu]).max(), np.abs(ex.truth_corr[iu]).max())
    stretch = st.toggle("Stretch the colour scale to the data", value=True, key="stretch",
                        help=f"Off: the full range -1 to 1. On: -{np.ceil(top * 10) / 10:g} to "
                             f"{np.ceil(top * 10) / 10:g}, the same for both matrices.")
    zmax = float(max(0.1, np.ceil(top * 10) / 10)) if stretch else 1.0
    a, b = st.columns(2)
    with a:
        st.plotly_chart(heatmap.correlation_heatmap(res.corr, "Estimated from the simulated record", order,
                                                    zmax=zmax), width="stretch", config=PLOT_CFG)
    with b:
        st.plotly_chart(heatmap.correlation_heatmap(ex.truth_corr, "Planted (ground truth)", order, zmax=zmax),
                        width="stretch", config=PLOT_CFG)
    msg = ("The planted matrix is the correlation of the stationary noise model. Local bursts are transient and "
           "are not part of it.")
    if ex.edge_auc is not None:
        msg += (f" Ranking pairs by |r| separates planted pairs (|r| > 0.1) from the rest with ROC AUC "
                f"**{ex.edge_auc:.3f}** (0.5 is chance, 1 is perfect).")
    if res.config.estimator == "partial":
        msg += " Partial correlation measures direct association, so it is not expected to match the planted correlation."
    st.markdown(msg)
    buf = io.StringIO()
    np.savetxt(buf, res.corr, delimiter=",", fmt="%.5f")
    st.download_button("Download estimated matrix as CSV", buf.getvalue().encode(), "correlation.csv", "text/csv")

# ------------------------------------------------------------------ time

with tab_time:
    change = next((a["change_time"] for a in scenario["anomalies"] if a["kind"] == "regime_change"), None)
    pick = st.multiselect("Qubits to plot", list(range(ex.n)), default=[0, 1], max_selections=6,
                          key="pick")
    if pick:
        st.plotly_chart(timeseries.series_figure(ds.observed, pick, "Noise signal", change_time=change),
                        width="stretch", config=PLOT_CFG)
    T = ds.observed.shape[1]
    opts = [w for w in (100, 200, 250, 500, 1000, 2000) if w <= T // 3] or [T // 3]
    window = st.select_slider("Window length", opts, value=opts[min(len(opts) - 1, 2)], key="win")
    roll = run_rolling(s_json, c_json, window)
    st.plotly_chart(timeseries.rolling_figure(roll, change_time=change), width="stretch", config=PLOT_CFG)
    st.caption("Each window gives its own correlation matrix (half-overlapping windows). The top panel is the "
               "Frobenius distance between consecutive windows divided by N. The dotted line is the level "
               "expected from sampling noise alone for independent white noise."
               + (" The dashed line marks the planted change." if change is not None else ""))

# ------------------------------------------------------------------ statistics

with tab_stats:
    a, b = st.columns(2)
    with a:
        st.plotly_chart(stats.correlation_distribution(res.corr, ex.t_eff_scalar()), width="stretch",
                        config=PLOT_CFG)
        st.plotly_chart(stats.histogram(res.node_stats.variance, "Noise variance per qubit", "variance", bins=20),
                        width="stretch", config=PLOT_CFG)
    with b:
        t_used = res.n_steps_used or T
        st.plotly_chart(stats.spectrum_figure(ex.spectrum.eigenvalues, ex.n, t_used), width="stretch",
                        config=PLOT_CFG)
        st.plotly_chart(stats.distance_decay_figure(res.corr, ex.distances, ex.fit), width="stretch",
                        config=PLOT_CFG)
    comm = ex.communities
    k = len(np.unique(comm.labels))
    st.markdown(
        f"**Communities** (correlation-matrix method): {k} group{'s' if k != 1 else ''}, modularity "
        f"{comm.modularity:.3f}, from {comm.n_structured_modes} structured mode(s)"
        f"{', after setting aside a market mode that moves every qubit together' if comm.has_market_mode else ''}. "
        "Colour the network by community to see them. The optimiser is a heuristic, so the grouping is a good "
        "partition rather than a guaranteed best one.")
    st.markdown("**What to keep in mind**")
    for line in ex_mod.cautions(scenario, ex):
        st.markdown(f"- {line}")

# ------------------------------------------------------------------ compare

with tab_cmp:
    st.markdown("Compare the current scenario with a second one, analysed with the same network settings.")
    names = ex_mod.presets()
    other = st.selectbox("Second scenario", names, index=names.index("c-common-mode"), key="b-preset",
                         format_func=lambda s: s.split("-", 1)[1].replace("-", " "))
    st.caption(ex_mod.PRESET_NOTES.get(other, ""))
    sb = ex_mod.preset_dict(other)
    sb_json = json.dumps(sb, sort_keys=True)
    ex_b = run(sb_json, c_json)
    rows = []
    for name, e in (("current", ex), (other.split("-", 1)[1].replace("-", " "), ex_b)):
        rows.append({"scenario": name, "qubits": e.n, "edges": int(e.summary["edges"]),
                     "density": round(e.summary["density"], 3),
                     "mean clustering": round(e.summary["mean_clustering"], 3),
                     "modes above noise edge": e.spectrum.n_signal,
                     "physical recall": round(float(e.physical["phys_recall"]), 3),
                     "edge AUC": "n/a" if e.edge_auc is None else f"{e.edge_auc:.3f}"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    a, b = st.columns(2)
    for col, e, label in ((a, ex, "Current"), (b, ex_b, "Second: " + rows[1]["scenario"])):
        with col:
            thr = ex_mod.drawing_threshold(e.result.graph, e.n)
            g_e = ex_mod.graph_without_weak(e.result.graph, thr)
            st.plotly_chart(network.network_figure(e.dataset.layout.positions, g_e,
                                                   g_phys=e.dataset.layout.graph, node_color=e.result.node_stats.variance,
                                                   title=label, height=420),
                            width="stretch", config=PLOT_CFG, key=f"cmp-net-{label}")
            if thr > 0:
                st.caption(f"Drawing the {g_e.number_of_edges()} strongest of {e.result.graph.number_of_edges()} edges.")
            st.plotly_chart(heatmap.correlation_heatmap(e.result.corr, None, height=360),
                            width="stretch", config=PLOT_CFG, key=f"cmp-heat-{label}")

# ------------------------------------------------------------------ method

with tab_about:
    st.markdown(Path(__file__).with_name("method.md").read_text(encoding="utf-8"))
    with st.expander("This scenario as TOML-ready settings"):
        st.json(scenario)
    with st.expander("Network settings"):
        st.json(config)
