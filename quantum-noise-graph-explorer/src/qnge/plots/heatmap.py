"""Correlation matrix heatmaps on a fixed -1 .. 1 diverging scale."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qnge.plots.theme import DIVERGING, base_layout


def correlation_heatmap(r: np.ndarray, title: str | None = None, order: np.ndarray | None = None,
                        height: int = 440, show_scale: bool = True, zmax: float = 1.0) -> go.Figure:
    n = r.shape[0]
    idx = np.arange(n) if order is None else np.asarray(order)
    m = r[np.ix_(idx, idx)].copy()
    np.fill_diagonal(m, np.nan)  # the unit diagonal would dominate the scale
    labels = [str(i) for i in idx]
    fig = go.Figure(go.Heatmap(
        z=m, x=labels, y=labels, zmin=-zmax, zmax=zmax, zmid=0, colorscale=DIVERGING,
        showscale=show_scale, colorbar=dict(title="r", thickness=12),
        hovertemplate="qubits %{y} - %{x}<br>r = %{z:+.3f}<extra></extra>", hoverongaps=False))
    base_layout(fig, title, height)
    fig.update_xaxes(showgrid=False, type="category", tickfont=dict(size=9), title="qubit")
    fig.update_yaxes(showgrid=False, type="category", tickfont=dict(size=9), autorange="reversed", title="qubit")
    fig.update_layout(margin=dict(l=48, r=16, t=56 if title else 16, b=48))
    return fig
