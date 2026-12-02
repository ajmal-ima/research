import numpy as np
from sklearn.metrics import adjusted_rand_score

from qnge import generate
from qnge.analysis import communities, metrics, spectral
from qnge.config import CommonModeSpec, Scenario, SpatialSpec, Topology
from qnge.network import build
from qnge.network.estimators import pearson


def test_metrics_on_small_graph():
    r = np.array([[1, .5, .4, 0], [.5, 1, .3, 0], [.4, .3, 1, 0], [0, 0, 0, 1.0]])
    g = build.to_graph(r, build.threshold_mask(r, 0.1))
    assert metrics.degree(g).tolist() == [2, 2, 2, 0]
    assert np.allclose(metrics.strength(g), [0.9, 0.8, 0.7, 0])
    c = metrics.clustering(g)
    # Onnela: (w_ab w_bc w_ca)^(1/3) / max_w, one triangle, k(k-1) = 2
    expect = (0.5 * 0.4 * 0.3) ** (1 / 3) / 0.5
    assert np.allclose(c[:3], expect)
    s = metrics.summary(g)
    assert s["components"] == 2 and s["edges"] == 3


def test_independent_eigenvalues_inside_marchenko_pastur(rng):
    n, t = 50, 500
    r = pearson(rng.standard_normal((n, t)))
    sp = spectral.spectrum(r, t)
    assert sp.n_signal <= 1  # finite-size edge fluctuations allow at most one
    assert sp.eigenvalues.min() > 0.8 * sp.mp_low


def test_common_mode_gives_one_spike():
    ds = generate(Scenario(topology=Topology("lattice", 36), n_steps=3000, seed=1, common=CommonModeSpec(strength=1.0)))
    sp = spectral.spectrum(pearson(ds.latent), 3000)
    assert sp.n_signal == 1
    assert sp.participation[0] < 2.0 / 36  # spread over all qubits


def test_filtered_parts_sum_to_matrix(rng):
    r = pearson(rng.standard_normal((10, 200)) + rng.standard_normal((1, 200)))
    a, b, c = spectral.filtered_correlation(r, 200)
    assert np.allclose(a + b + c, r)


def test_correlation_communities_recover_blocks_under_common_mode(rng):
    # Two blocks of 10 qubits, each with its own shared source, plus a
    # global common mode. The MG null should find exactly the two blocks.
    n, t = 20, 4000
    truth = np.repeat([0, 1], 10)
    blocks = rng.standard_normal((2, t))
    x = 0.8 * blocks[truth] + 1.0 * rng.standard_normal((1, t)) + rng.standard_normal((n, t))
    res = communities.correlation_communities(pearson(x), t, seed=0)
    assert res.has_market_mode
    assert adjusted_rand_score(truth, res.labels) == 1.0


def test_no_structure_means_one_community(rng):
    res = communities.correlation_communities(pearson(rng.standard_normal((12, 2000))), 2000)
    assert res.n_structured_modes == 0
    assert set(res.labels) == {0}


def test_louvain_graph_runs():
    r = np.kron(np.eye(2), np.full((4, 4), 0.6)) + 0.4 * np.eye(8)
    g = build.to_graph(r, build.threshold_mask(r, 0.1))
    labels = communities.louvain_graph(g, seed=0)
    assert adjusted_rand_score(np.repeat([0, 1], 4), labels) == 1.0


def test_fit_correlation_length():
    ds = generate(Scenario(topology=Topology("lattice", 36), n_steps=20_000, seed=5, spatial=SpatialSpec(c=0.5, length=1.5)))
    a, length = metrics.fit_correlation_length(pearson(ds.latent), ds.layout.distances())
    assert abs(length / 1.5 - 1) < 0.15
    assert abs(a - 0.5) < 0.1
    dd = metrics.distance_decay(pearson(ds.latent), ds.layout.distances(), 8)
    assert np.all(np.diff(dd.mean_corr) < 0.02)  # decays with distance


def test_compare_with_physical():
    ds = generate(Scenario(topology=Topology("chain", 6), n_steps=100, seed=0))
    import networkx as nx

    g = nx.Graph([(0, 1), (1, 2), (0, 5)])
    g.add_nodes_from(range(6))
    out = metrics.compare_with_physical(g, ds.layout.graph)
    assert out["shared"] == 2 and out["corr_only"] == [(0, 5)]
    assert out["phys_recall"] == 2 / 5
