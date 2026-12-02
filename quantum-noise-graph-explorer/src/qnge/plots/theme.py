"""Colours and layout defaults (light theme).

Categorical slots follow a fixed order and are never cycled. Magnitude
uses one hue from light to dark; signed correlation uses two hues around a
neutral grey midpoint.
"""

from __future__ import annotations

import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e8e8e8", "#ffffff"
FAINT = "#c8c8c8"

# One hue, light to dark (magnitude: noise variance, |r|)
SEQUENTIAL = [[0.0, "#e3eefb"], [0.5, "#7fb0ec"], [1.0, "#0b4a96"]]
# Two hues and a neutral midpoint (signed correlation, -1 .. 1)
DIVERGING = [[0.0, "#b3261e"], [0.25, "#ec8a7f"], [0.5, "#f2f2f2"], [0.75, "#7fb0ec"], [1.0, "#0b4a96"]]
POSITIVE, NEGATIVE = "#1f63b8", "#c8372d"

FONT = "Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"


def base_layout(fig: go.Figure, title: str | None = None, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=48, r=16, t=84 if title else 40, b=40),
        font=dict(family=FONT, size=13, color=TEXT),
        title=dict(text=title, x=0, xanchor="left", y=1, yref="container", yanchor="top",
                   pad=dict(t=12, l=4), font=dict(size=15)) if title else None,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        hoverlabel=dict(bgcolor="white", font_size=12, font_family=FONT),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=MUTED, ticks="outside", tickcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=MUTED, ticks="outside", tickcolor=GRID)
    return fig
