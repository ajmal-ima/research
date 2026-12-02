import numpy as np
import pytest

from qnge.config import AnomalySpec, CommonModeSpec, LocalSpec, SpatialSpec, TemporalSpec, Topology
from qnge.simulation import sources
from qnge.topology import build_layout


def lattice(n=16):
    return build_layout(Topology("lattice", n))


def test_spatial_covariance_formula():
    lay = lattice()
    spec = SpatialSpec(sigma=2.0, c=0.5, length=1.5)
    cov = sources.spatial_covariance(spec, lay)
    k = np.exp(-lay.distances() / 1.5)
    assert np.allclose(cov, 4.0 * (0.5 * np.eye(16) + 0.5 * k))


def test_spatial_field_sample_covariance_converges():
    lay = lattice()
    spec = SpatialSpec(c=0.7, length=1.0)
    eta, cov = sources.spatial_field(spec, lay, 200_000, np.random.default_rng(0))
    emp = np.cov(eta)
    assert np.abs(emp - cov).max() < 0.02


def test_spatial_field_keeps_ar1_law():
    lay = lattice()
    spec = SpatialSpec(c=0.5, temporal=TemporalSpec("ou", phi=0.9))
    eta, _ = sources.spatial_field(spec, lay, 20_000, np.random.default_rng(1))
    x = eta - eta.mean(axis=1, keepdims=True)
    r1 = (x[:, 1:] * x[:, :-1]).sum() / (x**2).sum()
    assert abs(r1 - 0.9) < 0.01


def test_common_mode_rank_one_covariance():
    lay = lattice()
    spec = CommonModeSpec(strength=0.8, loading="radial", decay=1.5)
    contrib, a = sources.common_mode(spec, lay, 100_000, np.random.default_rng(2))
    emp = np.cov(contrib)
    assert np.allclose(emp, np.outer(a, a), atol=0.01)
    assert a.max() <= 0.8 + 1e-12
    assert np.linalg.matrix_rank(np.outer(a, a)) == 1


def test_burst_profile_matches_closed_form():
    times = np.array([10, 40])
    h = sources.burst_profile(times, tau=5.0, n_steps=100)
    t = np.arange(100)
    expect = sum(np.where(t >= tk, np.exp(-(t - tk) / 5.0), 0.0) for tk in times)
    assert np.allclose(h, expect)


def test_local_region_and_loadings():
    lay = lattice(25)  # 5 x 5, centre qubit 12
    spec = LocalSpec(amplitude=2.0, center=12, footprint=1.0, burst_times=(5,), region_cut=0.3)
    contrib, truth = sources.local_disturbance(spec, lay, 50, np.random.default_rng(3))
    # centre + 4 neighbours have exp(-1) = 0.37 >= 0.3; diagonals exp(-1.41) = 0.24 do not
    assert truth.region.sum() == 5
    assert truth.region[12] and truth.region[7] and not truth.region[6]
    assert np.allclose(contrib[:, 5], truth.loadings)
    assert np.allclose(contrib[:, :5], 0.0)


def test_local_burst_times_validated():
    with pytest.raises(ValueError):
        sources.local_disturbance(LocalSpec(amplitude=1.0, burst_times=(100,)), lattice(), 50, np.random.default_rng(0))


def test_heavy_tail_unit_variance_and_kurtosis():
    u, cov = sources.anomaly(AnomalySpec("heavy_tail", qubits=(1,), amplitude=1.0, df=5.0), 4, 400_000, np.random.default_rng(4))
    x = u[1]
    assert abs(x.var() - 1.0) < 0.03
    kurt = ((x - x.mean()) ** 4).mean() / x.var() ** 2
    assert kurt > 5.0  # Student-t(5) has kurtosis 9; Gaussian has 3
    assert cov[1, 1] == 1.0 and np.count_nonzero(cov) == 1


def test_shared_telegraph_and_hidden_coupling_covariance():
    for spec in [
        AnomalySpec("telegraph", qubits=(0, 2), amplitude=0.5, shared=True),
        AnomalySpec("hidden_coupling", qubits=(0, 2), amplitude=0.5),
    ]:
        u, cov = sources.anomaly(spec, 3, 50_000, np.random.default_rng(5))
        assert np.allclose(u[0], u[2])
        assert np.allclose(cov[np.ix_([0, 2], [0, 2])], 0.25)
        assert np.allclose(u[1], 0.0)


def test_anomaly_index_checked():
    with pytest.raises(ValueError):
        sources.anomaly(AnomalySpec("heavy_tail", qubits=(9,)), 4, 10, np.random.default_rng(0))
