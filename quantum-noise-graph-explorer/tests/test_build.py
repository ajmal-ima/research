import networkx as nx
import numpy as np
import pytest

from qnge import generate
from qnge.config import AnomalySpec, Scenario, SpatialSpec, TemporalSpec, Topology
from qnge.network import build, rolling
from qnge.network.pipeline import NetworkConfig, analyse


@pytest.fixture
def r(rng):
    a = rng.standard_normal((10, 10))
    c = a @ a.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def test_density_mask_keeps_exact_fraction(r):
    m = build.density_mask(r, 0.2)
    assert m.sum() // 2 == round(0.2 * 45)
    kept = np.abs(r[np.triu(m, 1)])
    dropped = np.abs(r[np.triu(~m, 1) & np.triu(np.ones_like(m), 1).astype(bool)])
    assert kept.min() >= dropped.max()


def test_threshold_mask(r):
    m = build.threshold_mask(r, 0.3)
    assert not m.diagonal().any()
    assert np.array_equal(m, (np.abs(r) > 0.3) & ~np.eye(10, dtype=bool))


def test_mst_is_spanning_tree(r):
    g = build.to_graph(r, build.mst_mask(r))
    assert nx.is_tree(g) and g.number_of_nodes() == 10


def test_graph_edges_carry_attributes(r):
    m = build.threshold_mask(r, 0.2)
    g = build.to_graph(r, m, pvalues=np.full_like(r, 0.01), t_eff=100.0, node_attrs={"variance": np.arange(10.0)})
    u, v, e = next(iter(g.edges(data=True)))
    assert e["weight"] == pytest.approx(abs(r[u, v])) and e["sign"] == np.sign(r[u, v])
    assert e["ci_low"] < e["corr"] < e["ci_high"]
    assert g.nodes[3]["variance"] == 3.0


def test_node_statistics():
    ds = generate(Scenario(topology=Topology("chain", 4), n_steps=8192, seed=1,
                           spatial=SpatialSpec(c=0.0, temporal=TemporalSpec("ou", phi=0.9))))
    st = build.node_statistics(ds.latent)
    # integrated autocorrelation time of AR(1): (1 + phi) / (1 - phi) = 19
    assert np.all(np.abs(st.autocorr_time / 19.0 - 1) < 0.35)
    assert np.all(np.abs(st.kurtosis - 3.0) < 0.3)


def test_pipeline_independent_vs_spatial():
    ind = generate(Scenario(topology=Topology("lattice", 16), n_steps=3000, seed=0))
    sp = generate(Scenario(topology=Topology("lattice", 16), n_steps=3000, seed=0, spatial=SpatialSpec(c=0.6, length=1.0)))
    cfg = NetworkConfig(significance="fisher_teff", rule="significance", q=0.05)
    assert analyse(ind.latent, cfg).graph.number_of_edges() <= 2
    g = analyse(sp.latent, cfg).graph
    phys = sp.layout.graph
    assert all(g.has_edge(u, v) for u, v in phys.edges())  # every physical neighbour found


def test_pipeline_surrogate_and_partial_run():
    ds = generate(Scenario(topology=Topology("chain", 6), n_steps=600, seed=2, spatial=SpatialSpec(c=0.5)))
    res = analyse(ds.latent, NetworkConfig(estimator="partial", significance="surrogate", n_surrogates=19))
    assert res.pvalues.shape == (6, 6)


def test_rolling_detects_regime_change():
    after = SpatialSpec(c=0.8, length=3.0)
    ds = generate(Scenario(topology=Topology("lattice", 16), n_steps=8000, seed=4,
                           spatial=SpatialSpec(c=0.0),
                           anomalies=(AnomalySpec("regime_change", change_time=4000, after=after),)))
    res = rolling.rolling(ds.latent, window=500, step=250)
    k = int(np.nanargmax(res.frobenius))
    assert abs(res.centres[k] - 4000) <= 500
    # elsewhere the change stays near the sampling-noise level
    others = np.delete(res.frobenius[1:], k - 1)
    assert np.nanmedian(others) < 1.5 * res.null_frobenius
    assert res.top_eig[-1] > res.top_eig[0] + 3
