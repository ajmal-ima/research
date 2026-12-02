from pathlib import Path

import numpy as np
import pytest

from qnge.config import (
    AnomalySpec,
    CommonModeSpec,
    ObservationSpec,
    Scenario,
    SpatialSpec,
    TemporalSpec,
    Topology,
    load_scenario,
)
from qnge.simulation.generate import Dataset, generate

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs" / "scenarios").glob("*.toml"))


def offdiag(m):
    return m[~np.eye(m.shape[0], dtype=bool)]


def test_reproducible_and_seed_sensitive():
    sc = Scenario(spatial=SpatialSpec(c=0.5), n_steps=500, seed=3)
    a, b = generate(sc), generate(sc)
    assert np.array_equal(a.latent, b.latent) and np.array_equal(a.observed, b.observed)
    c = generate(sc.with_seed(4))
    assert not np.array_equal(a.latent, c.latent)


def test_adding_a_component_leaves_others_unchanged():
    base = Scenario(spatial=SpatialSpec(c=0.5), n_steps=500, seed=3)
    more = Scenario(spatial=SpatialSpec(c=0.5), common=CommonModeSpec(strength=0.5), n_steps=500, seed=3)
    assert np.array_equal(generate(base).components["spatial"], generate(more).components["spatial"])


@pytest.mark.slow
def test_independent_noise_correlations_shrink_as_one_over_root_T():
    # E1 in miniature: std of off-diagonal sample correlations ~ 1/sqrt(T).
    for T in (200, 2000):
        rs = []
        for seed in range(20):
            ds = generate(Scenario(topology=Topology("lattice", 16), n_steps=T, seed=seed))
            rs.append(offdiag(np.corrcoef(ds.latent)))
        sd = np.concatenate(rs).std()
        assert abs(sd * np.sqrt(T) - 1.0) < 0.1, (T, sd)


def test_truth_covariance_matches_sample_for_combined_scenario():
    sc = Scenario(
        topology=Topology("ring", 12),
        n_steps=200_000,
        spatial=SpatialSpec(c=0.4, length=2.0),
        common=CommonModeSpec(strength=0.6),
        anomalies=(AnomalySpec("hidden_coupling", qubits=(0, 6), amplitude=0.7),),
        seed=11,
    )
    ds = generate(sc)
    assert np.abs(np.cov(ds.latent) - ds.truth.covariance).max() < 0.02
    assert ds.truth.anomaly_qubits == (0, 6)


def test_regime_change_switches_covariance():
    after = SpatialSpec(c=0.9, length=3.0)
    sc = Scenario(
        topology=Topology("lattice", 16),
        n_steps=100_000,
        spatial=SpatialSpec(c=0.0),
        anomalies=(AnomalySpec("regime_change", change_time=50_000, after=after),),
        seed=2,
    )
    ds = generate(sc)
    first, second = ds.latent[:, :50_000], ds.latent[:, 50_000:]
    assert np.abs(np.corrcoef(first) - ds.truth.correlation).max() < 0.03
    assert np.abs(np.corrcoef(second) - ds.truth.correlation_after).max() < 0.03
    assert ds.truth.change_time == 50_000


def test_regime_change_validation():
    bad = Scenario(anomalies=(AnomalySpec("regime_change", change_time=0, after=SpatialSpec()),), n_steps=100)
    with pytest.raises(ValueError):
        generate(bad)


def test_slow_drift_inflates_spurious_correlation():
    # The cautionary case (E6): independent but slowly drifting qubits show
    # much larger sample correlations than white noise at the same T.
    def spread(law):
        ds = generate(Scenario(topology=Topology("chain", 16), n_steps=1000, spatial=SpatialSpec(c=0.0, temporal=law), seed=1))
        return offdiag(np.corrcoef(ds.latent)).std()

    assert spread(TemporalSpec("ou", phi=0.98)) > 3 * spread(TemporalSpec("white"))


def test_observation_layers():
    base = dict(topology=Topology("chain", 8), n_steps=100_000, spatial=SpatialSpec(c=0.3), seed=5)
    xi = generate(Scenario(**base)).latent
    add = generate(Scenario(**base, observation=ObservationSpec("additive", sigma_m=0.5)))
    assert np.array_equal(add.latent, xi)
    assert abs((add.observed - xi).var() - 0.25) < 0.01
    binary = generate(Scenario(**base, observation=ObservationSpec("binary", p0=0.02, kappa=0.05)))
    assert set(np.unique(binary.observed)) <= {0, 1}
    # E[p] = p0 + kappa E[xi^2] = 0.02 + 0.05 * 1 (no clipping at these values)
    assert abs(binary.observed.mean() - 0.07) < 0.003


def test_save_load_roundtrip(tmp_path):
    sc = load_scenario(CONFIGS[0])
    ds = generate(sc)
    back = Dataset.load(ds.save(tmp_path / "x.npz"))
    assert back.scenario == sc
    assert np.array_equal(back.latent, ds.latent)
    assert np.array_equal(back.truth.covariance, ds.truth.covariance)
    assert sorted(back.layout.graph.edges()) == sorted(ds.layout.graph.edges())


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_preset_generates(path):
    sc = load_scenario(path)
    ds = generate(sc)
    assert ds.latent.shape == (sc.topology.n, sc.n_steps)
    assert np.isfinite(ds.latent).all()
