import networkx as nx
import numpy as np
import plotly.graph_objects as go

from qnge import explore as ex_mod
from qnge.plots import heatmap, network, stats, timeseries


def _ex():
    return ex_mod.explore(ex_mod.preset_dict("b-spatial"), ex_mod.default_config())


def test_network_figure_draws_every_edge_once_and_signs_apart():
    pos = np.array([[0, 0], [1, 0], [2, 0]], float)
    g = nx.Graph()
    g.add_nodes_from(range(3))
    g.add_edge(0, 1, weight=0.5, corr=0.5)
    g.add_edge(1, 2, weight=0.3, corr=-0.3)
    fig = network.network_figure(pos, g, g_phys=nx.path_graph(3))
    names = [t.name for t in fig.data]
    assert "positive correlation" in names and "negative correlation" in names and "physical link" in names
    segs = sum(len([x for x in t.x if x is None]) for t in fig.data if t.name and "correlation" in t.name)
    assert segs == 2
    hover = [t for t in fig.data if t.hovertemplate == "%{text}<extra></extra>"][0]
    assert "r = +0.500" in hover.text[0] and "r = -0.300" in hover.text[1]


def test_network_figure_with_no_edges():
    g = nx.empty_graph(4)
    fig = network.network_figure(np.random.default_rng(0).random((4, 2)), g)
    assert len(fig.data) == 1


def test_heatmap_uses_symmetric_scale_and_hides_diagonal():
    r = np.array([[1, 0.4], [0.4, 1]])
    fig = heatmap.correlation_heatmap(r, zmax=0.5)
    h = fig.data[0]
    assert h.zmin == -0.5 and h.zmax == 0.5 and h.zmid == 0
    assert np.isnan(h.z[0][0]) and h.z[0][1] == 0.4


def test_heatmap_ordering_permutes_rows_and_columns():
    r = np.array([[1, 0.1, 0.2], [0.1, 1, 0.3], [0.2, 0.3, 1]])
    fig = heatmap.correlation_heatmap(r, order=np.array([2, 0, 1]))
    assert list(fig.data[0].x) == ["2", "0", "1"] and fig.data[0].z[0][1] == 0.2


def test_statistics_and_time_figures_build():
    ex = _ex()
    figs = [
        stats.correlation_distribution(ex.result.corr, ex.t_eff_scalar()),
        stats.spectrum_figure(ex.spectrum.eigenvalues, ex.n, ex.dataset.observed.shape[1]),
        stats.distance_decay_figure(ex.result.corr, ex.distances, ex.fit),
        stats.histogram(ex.result.node_stats.variance, "v", "variance"),
        timeseries.series_figure(ex.dataset.observed, [0, 1], change_time=100),
        timeseries.rolling_figure(ex_mod.explore_rolling(ex.dataset.observed, 500)),
    ]
    assert all(isinstance(f, go.Figure) and f.data for f in figs)
    null = figs[0].data[1]
    assert np.all(np.isfinite(null.y))


def test_independent_noise_null_density_integrates_to_one():
    r = np.eye(3)
    fig = stats.correlation_distribution(np.array([[1, -0.9, 0.9], [-0.9, 1, 0], [0.9, 0, 1]]), 50.0)
    x, y = np.asarray(fig.data[1].x), np.asarray(fig.data[1].y)
    assert abs(np.trapezoid(y, x) - 1) < 0.01


def test_chain_edges_are_drawn_as_arcs_off_the_line():
    pos = np.array([[i, 0.0] for i in range(4)])
    g = nx.Graph()
    g.add_nodes_from(range(4))
    g.add_edge(0, 3, weight=0.5, corr=0.5)
    fig = network.network_figure(pos, g)
    edge = [t for t in fig.data if t.name == "positive correlation"][0]
    assert max(abs(y) for y in edge.y if y is not None) > 0.4
