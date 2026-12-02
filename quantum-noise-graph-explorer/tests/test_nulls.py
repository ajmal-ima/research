import numpy as np
import pytest

from qnge import generate
from qnge.config import Scenario, SpatialSpec, TemporalSpec, Topology
from qnge.network import nulls
from qnge.network.estimators import pearson


def test_benjamini_hochberg_known_case():
    # p-values for 6 pairs of a 4 x 4 matrix (upper triangle order)
    pv = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06]
    p = np.zeros((4, 4))
    p[np.triu_indices(4, 1)] = pv
    p = p + p.T
    m = nulls.benjamini_hochberg(p, 0.05)
    # thresholds q k / m = .0083, .0167, .025, .0333, .0417, .05:
    # largest k with p_(k) <= q k / m is k = 2
    kept = m[np.triu_indices(4, 1)]
    assert kept.tolist() == [True, True, False, False, False, False]
    assert np.array_equal(m, m.T)


def test_fisher_pvalues_uniform_under_independence(rng):
    ps = []
    for _ in range(200):
        r = pearson(rng.standard_normal((5, 300)))
        ps.append(nulls.fisher_pvalues(r, 300.0)[np.triu_indices(5, 1)])
    ps = np.concatenate(ps)
    assert abs((ps < 0.05).mean() - 0.05) < 0.015
    assert abs(ps.mean() - 0.5) < 0.03


@pytest.mark.parametrize("phis", [(0.0, 0.0), (0.8, 0.8), (0.9, 0.5)])
def test_effective_samples_matches_ar1_formula(phis, rng):
    from qnge.config import TemporalSpec
    from qnge.simulation import temporal

    T = 20_000
    x = np.vstack([temporal.sample(TemporalSpec("ou", phi=p), 1, T, rng) for p in phis])
    t_eff = nulls.effective_samples(x)[0, 1]
    a, b = phis
    expect = T * (1 - a * b) / (1 + a * b)
    assert abs(t_eff / expect - 1) < 0.1


def _false_positive_rate(significance, n_rep=20):
    from qnge.network.pipeline import NetworkConfig, analyse

    hits = total = 0
    for seed in range(n_rep):
        ds = generate(Scenario(topology=Topology("chain", 8), n_steps=1000, seed=seed,
                               spatial=SpatialSpec(c=0.0, temporal=TemporalSpec("ou", phi=0.95))))
        res = analyse(ds.latent, NetworkConfig(significance=significance, rule="threshold", tau=2.0))
        p = res.pvalues[np.triu_indices(8, 1)]
        hits += (p < 0.05).sum()
        total += p.size
    return hits / total


def test_naive_fisher_is_badly_anticonservative_for_drift():
    # Independent but slowly drifting qubits: the naive test rejects far
    # more often than 5%; the T_eff correction brings it close to nominal.
    naive = _false_positive_rate("fisher")
    corrected = _false_positive_rate("fisher_teff")
    assert naive > 0.4
    assert corrected < 0.1


def test_surrogate_pvalues_nominal_under_drift():
    rng = np.random.default_rng(1)
    from qnge.simulation import temporal
    from qnge.config import TemporalSpec

    ps = []
    for _ in range(10):
        x = temporal.sample(TemporalSpec("ou", phi=0.95), 6, 1000, rng)
        ps.append(nulls.surrogate_pvalues(x, 99, rng)[np.triu_indices(6, 1)])
    ps = np.concatenate(ps)
    assert (ps < 0.05).mean() < 0.12


def test_surrogates_keep_spectrum(rng):
    x = rng.standard_normal((3, 256)).cumsum(axis=1)
    s = nulls.phase_randomise(x, rng)
    assert np.allclose(np.abs(np.fft.rfft(s, axis=1)), np.abs(np.fft.rfft(x, axis=1)))


def test_fisher_interval_contains_estimate():
    lo, hi = nulls.fisher_interval(np.array([0.3]), 100.0)
    assert lo[0] < 0.3 < hi[0]
