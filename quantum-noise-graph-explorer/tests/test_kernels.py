import numpy as np
import pytest

from qnge.simulation import kernels


@pytest.mark.parametrize("length", [0.3, 1.0, 5.0])
def test_exponential_kernel_is_valid_correlation(layout, length):
    k = kernels.exponential_kernel(layout.distances(), length)
    assert np.allclose(np.diag(k), 1.0)
    assert kernels.check_psd(k) >= -1e-10


def test_exponential_kernel_decays_with_distance(layout):
    d = layout.distances()
    k = kernels.exponential_kernel(d, 1.0)
    iu = np.triu_indices_from(d, 1)
    order = np.argsort(d[iu])
    assert np.all(np.diff(k[iu][order]) <= 1e-12)


@pytest.mark.parametrize("beta", [0.1, 1.0, 3.0])
def test_diffusion_kernel_is_valid_correlation(layout, beta):
    k = kernels.diffusion_kernel(layout.graph, beta)
    assert np.allclose(np.diag(k), 1.0)
    assert np.allclose(k, k.T)
    assert kernels.check_psd(k) >= -1e-10


def test_mix_stays_psd_for_all_c(layout):
    k = kernels.exponential_kernel(layout.distances(), 2.0)
    for c in np.linspace(0, 1, 6):
        kernels.check_psd(kernels.mix_with_identity(k, c))
    with pytest.raises(ValueError):
        kernels.mix_with_identity(k, 1.5)


def test_check_psd_refuses_invalid_matrix():
    bad = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        kernels.check_psd(bad)
    with pytest.raises(ValueError, match="symmetric"):
        kernels.check_psd(np.array([[1.0, 0.2], [0.1, 1.0]]))


def test_graph_distance_exponential_can_fail_psd():
    # Documents why the random topology uses the diffusion kernel:
    # exp(-d_graph / l) on the complete bipartite graph K_{4,4} is not PSD.
    import networkx as nx

    g = nx.complete_bipartite_graph(4, 4)
    d = np.array(nx.floyd_warshall_numpy(g))
    assert np.linalg.eigvalsh(np.exp(-d / 3.0)).min() < -0.1
    with pytest.raises(ValueError):
        kernels.check_psd(np.exp(-d / 3.0))
    # The diffusion kernel on the same graph is fine.
    kernels.check_psd(kernels.diffusion_kernel(g, 1.0))


def test_covariance_factor_reproduces_singular_matrix(layout):
    k = kernels.exponential_kernel(layout.distances(), 50.0)  # near rank one
    s = kernels.covariance_factor(k)
    assert np.allclose(s @ s.T, k, atol=1e-8)
