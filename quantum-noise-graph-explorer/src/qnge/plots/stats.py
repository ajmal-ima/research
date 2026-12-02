"""Distributions, spectra and distance decay."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qnge.analysis.spectral import mp_density
from qnge.plots.theme import MUTED, SERIES, TEXT, base_layout


def histogram(values: np.ndarray, title: str, xlabel: str, bins: int = 30, height: int = 320,
              overlay: tuple[np.ndarray, np.ndarray, str] | None = None) -> go.Figure:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    fig = go.Figure(go.Histogram(x=v, nbinsx=bins, histnorm="probability density",
                                 marker=dict(color=SERIES[0], line=dict(color="white", width=1)),
                                 name="observed", hovertemplate="%{x}<br>density %{y:.3f}<extra></extra>"))
    if overlay is not None:
        x, y, label = overlay
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=TEXT, width=2, dash="dash"), name=label))
    base_layout(fig, title, height)
    fig.update_xaxes(title=xlabel)
    fig.update_yaxes(title="density")
    fig.update_layout(bargap=0.04)
    return fig


def correlation_distribution(r: np.ndarray, t_eff: float, title: str = "Off-diagonal correlations") -> go.Figure:
    iu = np.triu_indices(r.shape[0], 1)
    x = np.linspace(-0.995, 0.995, 400)
    sd = 1.0 / np.sqrt(max(t_eff - 3.0, 1.0))
    null = np.exp(-0.5 * (np.arctanh(x) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)) / (1 - x**2)
    lo, hi = float(r[iu].min()), float(r[iu].max())
    pad = max(0.05, 0.1 * (hi - lo))
    sel = (x > lo - pad) & (x < hi + pad)
    fig = histogram(r[iu], title, "correlation r", overlay=(x[sel], null[sel], "independent-noise expectation"))
    return fig


def spectrum_figure(eigenvalues: np.ndarray, n: int, t: int, title: str = "Eigenvalue spectrum") -> go.Figure:
    q = n / t
    hi = (1 + np.sqrt(q)) ** 2
    x = np.linspace(max((1 - np.sqrt(q)) ** 2, 1e-6), hi, 300)
    fig = histogram(eigenvalues, title, "eigenvalue", bins=max(20, n),
                    overlay=(x, mp_density(x, q), "Marchenko-Pastur (independent noise)"))
    fig.add_vline(x=hi, line=dict(color=MUTED, dash="dot", width=1),
                  annotation_text="noise edge", annotation_position="top right",
                  annotation_font=dict(size=11, color=MUTED))
    return fig


def distance_decay_figure(r: np.ndarray, distances: np.ndarray, fit: tuple[float, float] | None,
                          title: str = "Correlation against physical distance") -> go.Figure:
    iu = np.triu_indices(r.shape[0], 1)
    d, c = distances[iu], r[iu]
    fig = go.Figure(go.Scattergl(x=d, y=c, mode="markers", name="qubit pairs",
                                 marker=dict(color=SERIES[0], size=6, opacity=0.45),
                                 hovertemplate="distance %{x:.2f}<br>r = %{y:+.3f}<extra></extra>"))
    if fit is not None:
        a, length = fit
        xs = np.linspace(0, d.max(), 200)
        fig.add_trace(go.Scatter(x=xs, y=a * np.exp(-xs / length), mode="lines",
                                 line=dict(color=TEXT, width=2), name=f"fit: {a:.2f} exp(-d / {length:.2f})"))
    base_layout(fig, title, 340)
    fig.update_xaxes(title="physical distance (lattice spacings)")
    fig.update_yaxes(title="correlation r")
    return fig
