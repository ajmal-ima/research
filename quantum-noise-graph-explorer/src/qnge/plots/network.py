"""Network figures: qubits at their physical positions, correlation edges
drawn with width proportional to |r| and colour by sign."""

from __future__ import annotations

import networkx as nx
import numpy as np
import plotly.graph_objects as go

from qnge.plots.theme import FAINT, MUTED, NEGATIVE, POSITIVE, SEQUENTIAL, base_layout

_WIDTH_BINS = 5  # edges are grouped into width classes (one trace per class)


def network_figure(positions: np.ndarray, g_corr: nx.Graph, *, g_phys: nx.Graph | None = None,
                   node_color: np.ndarray | None = None, color_label: str = "noise variance",
                   node_text: list[str] | None = None, title: str | None = None,
                   height: int = 520, max_width: float = 7.0, highlight: np.ndarray | None = None) -> go.Figure:
    pos = np.asarray(positions, dtype=float)
    arcs = _collinear(pos)  # on a chain every edge would lie on one line, so bend them
    fig = go.Figure()

    if g_phys is not None and g_phys.number_of_edges():
        xs, ys = _segments(pos, g_phys.edges())
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=FAINT, width=1, dash="dot"),
                                 hoverinfo="skip", name="physical link"))

    edges = list(g_corr.edges(data=True))
    if edges:
        w = np.array([d["weight"] for *_, d in edges])
        top = max(w.max(), 1e-9)
        bins = np.minimum((w / top * _WIDTH_BINS).astype(int), _WIDTH_BINS - 1)
        for sign, colour, label in [(1, POSITIVE, "positive correlation"), (-1, NEGATIVE, "negative correlation")]:
            shown = False
            for b in range(_WIDTH_BINS):
                sel = [e for e, k in zip(edges, bins) if k == b and np.sign(e[2]["corr"]) == sign]
                if not sel:
                    continue
                xs, ys = _segments(pos, [(u, v) for u, v, _ in sel], arcs=arcs)
                fig.add_trace(go.Scatter(
                    x=xs, y=ys, mode="lines", hoverinfo="skip", legendgroup=label, name=label,
                    showlegend=not shown, opacity=0.35 + 0.6 * (b + 1) / _WIDTH_BINS,
                    line=dict(color=colour, width=0.8 + max_width * (b + 1) / _WIDTH_BINS)))
                shown = True
        # invisible midpoints carry the edge hover text
        mid = np.array([_midpoint(pos, u, v, arcs) for u, v, _ in edges])
        fig.add_trace(go.Scatter(
            x=mid[:, 0], y=mid[:, 1], mode="markers", marker=dict(size=10, opacity=0),
            hovertemplate="%{text}<extra></extra>", showlegend=False,
            text=[_edge_text(u, v, d) for u, v, d in edges]))

    n = pos.shape[0]
    colour = np.zeros(n) if node_color is None else np.asarray(node_color, dtype=float)
    text = node_text or [f"qubit {i}" for i in range(n)]
    line_col = [("#191919" if (highlight is not None and highlight[i]) else "white") for i in range(n)]
    line_w = [(3 if (highlight is not None and highlight[i]) else 1.5) for i in range(n)]
    fig.add_trace(go.Scatter(
        x=pos[:, 0], y=pos[:, 1], mode="markers+text", text=[str(i) for i in range(n)],
        textposition="middle center", textfont=dict(size=9, color=_label_colours(colour)),
        hovertext=text, hovertemplate="%{hovertext}<extra></extra>", showlegend=False,
        marker=dict(size=22, color=colour, colorscale=SEQUENTIAL, line=dict(color=line_col, width=line_w),
                    colorbar=dict(title=dict(text=color_label, side="right"), thickness=12, len=0.7))))

    base_layout(fig, title, height)
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    fig.update_layout(legend=dict(font=dict(color=MUTED)))
    return fig


def _label_colours(values: np.ndarray) -> list[str]:
    """Dark text on light nodes, white text on dark nodes."""
    span = np.ptp(values)
    t = (values - values.min()) / span if span > 0 else np.zeros_like(values)
    return ["white" if v > 0.6 else "#191919" for v in t]


def _collinear(pos: np.ndarray) -> bool:
    if len(pos) < 3:
        return False
    c = pos - pos.mean(axis=0)
    sv = np.linalg.svd(c, compute_uv=False)
    return bool(sv[1] <= 1e-9 * max(sv[0], 1e-12))


_ARC = np.linspace(0.0, 1.0, 17)


def _arc_points(pos: np.ndarray, u: int, v: int) -> np.ndarray:
    """Quadratic curve from u to v bowing sideways by a third of their distance."""
    a, b = pos[u], pos[v]
    d = b - a
    normal = np.array([-d[1], d[0]])
    ctrl = (a + b) / 2 + normal / 3
    t = _ARC[:, None]
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * ctrl + t**2 * b


def _midpoint(pos: np.ndarray, u: int, v: int, arcs: bool) -> np.ndarray:
    return _arc_points(pos, u, v)[len(_ARC) // 2] if arcs else (pos[u] + pos[v]) / 2


def _segments(pos: np.ndarray, edges, arcs: bool = False) -> tuple[list, list]:
    xs, ys = [], []
    for u, v in edges:
        if arcs:
            pts = _arc_points(pos, min(u, v), max(u, v))
            xs += list(pts[:, 0]) + [None]
            ys += list(pts[:, 1]) + [None]
        else:
            xs += [pos[u, 0], pos[v, 0], None]
            ys += [pos[u, 1], pos[v, 1], None]
    return xs, ys


def _edge_text(u: int, v: int, d: dict) -> str:
    s = f"qubits {u} - {v}<br>r = {d['corr']:+.3f}"
    if "ci_low" in d:
        s += f"  (95% CI {d['ci_low']:+.3f} to {d['ci_high']:+.3f})"
    if "pvalue" in d:
        s += f"<br>p = {d['pvalue']:.2g}"
    return s


def node_hover(stats, degree: np.ndarray, strength: np.ndarray) -> list[str]:
    return [
        f"qubit {i}<br>variance {stats.variance[i]:.3f}<br>autocorrelation time {stats.autocorr_time[i]:.1f}"
        f"<br>kurtosis {stats.kurtosis[i]:.2f}<br>spectral slope {stats.spectral_slope[i]:+.2f}"
        f"<br>degree {int(degree[i])}, strength {strength[i]:.2f}"
        for i in range(len(degree))
    ]
