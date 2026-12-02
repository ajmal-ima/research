"""Time series and rolling-window figures."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from qnge.plots.theme import GRID, MUTED, SERIES, TEXT, base_layout


def series_figure(x: np.ndarray, qubits: list[int], title: str | None = None, height: int = 360,
                  change_time: int | None = None, max_points: int = 4000) -> go.Figure:
    t = np.arange(x.shape[1])
    stride = max(1, x.shape[1] // max_points)
    fig = go.Figure()
    for k, q in enumerate(qubits[:len(SERIES)]):
        fig.add_trace(go.Scattergl(x=t[::stride], y=x[q, ::stride], mode="lines", name=f"qubit {q}",
                                   line=dict(color=SERIES[k], width=1.2),
                                   hovertemplate=f"qubit {q}<br>t = %{{x}}<br>value %{{y:.3f}}<extra></extra>"))
    if change_time is not None:
        fig.add_vline(x=change_time, line=dict(color=TEXT, dash="dash", width=1),
                      annotation_text="planted change", annotation_position="top left")
    base_layout(fig, title, height)
    fig.update_xaxes(title="time step")
    fig.update_yaxes(title="noise signal")
    return fig


def rolling_figure(res, change_time: int | None = None, height: int = 520) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Change between consecutive windows", "Largest eigenvalue",
                                        "Edge overlap between windows (Jaccard)"))
    c = res.centres
    fig.add_trace(go.Scatter(x=c, y=res.frobenius, mode="lines+markers", line=dict(color=SERIES[0], width=2),
                             marker=dict(size=6), name="change",
                             hovertemplate="window centre %{x:.0f}<br>change %{y:.3f}<extra></extra>"), 1, 1)
    fig.add_hline(y=res.null_frobenius, line=dict(color=MUTED, dash="dot", width=1), row=1, col=1,
                  annotation_text="sampling-noise level", annotation_position="top left",
                  annotation_font=dict(size=11, color=MUTED))
    fig.add_trace(go.Scatter(x=c, y=res.top_eig, mode="lines+markers", line=dict(color=SERIES[1], width=2),
                             marker=dict(size=6), name="top eigenvalue",
                             hovertemplate="window centre %{x:.0f}<br>top eigenvalue %{y:.2f}<extra></extra>"), 2, 1)
    fig.add_trace(go.Scatter(x=c, y=res.jaccard, mode="lines+markers", line=dict(color=SERIES[2], width=2),
                             marker=dict(size=6), name="Jaccard",
                             hovertemplate="window centre %{x:.0f}<br>overlap %{y:.2f}<extra></extra>"), 3, 1)
    if change_time is not None:
        for row in (1, 2, 3):
            fig.add_vline(x=change_time, line=dict(color=TEXT, dash="dash", width=1), row=row, col=1)
    base_layout(fig, None, height)
    fig.update_layout(showlegend=False, margin=dict(t=32))
    fig.update_annotations(font=dict(size=12))
    fig.update_xaxes(title="window centre (time step)", row=3, col=1)
    fig.update_yaxes(range=[0, 1.05], row=3, col=1)
    return fig
