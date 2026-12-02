import numpy as np
import pytest
from scipy.stats import spearmanr

from qnge import generate
from qnge.config import CommonModeSpec, Scenario, SpatialSpec, TemporalSpec, Topology
from qnge.network import estimators, preprocess


@pytest.fixture
def x(rng):
    return rng.standard_normal((6, 500)) @ np.eye(500) + 0.5 * rng.standard_normal((1, 500))


def test_pearson_and_spearman_match_reference(x):
    assert np.allclose(estimators.pearson(x), np.corrcoef(x))
    assert np.allclose(estimators.spearman(x), spearmanr(x, axis=1).statistic)


def test_estimators_return_valid_matrices(x):
    for name in ["pearson", "spearman", "ledoit_wolf", "partial"]:
        r = estimators.estimate(x, name)
        assert r.shape == (6, 6)
        assert np.allclose(np.diag(r), 1.0) and np.allclose(r, r.T)
        assert np.abs(r).max() <= 1.0


def test_preprocess_differencing_and_detrend(rng):
    t = np.arange(1000)
    x = np.vstack([3.0 + 0.01 * t + rng.standard_normal(1000), rng.standard_normal(1000).cumsum()])
    d = preprocess.detrend(x[:1], 1)
    assert abs(np.polyfit(t, d[0], 1)[0]) < 1e-12
    z = preprocess.prepare(x, diff_order=1)
    assert z.shape == (2, 999)
    assert np.allclose(z.mean(axis=1), 0) and np.allclose(z.std(axis=1), 1)
    with pytest.raises(ValueError, match="constant"):
        preprocess.standardise(np.ones((2, 10)))


def test_partial_correlation_recovers_chain_structure(rng):
    # Gaussian Markov chain: tridiagonal precision, so partial correlations
    # vanish beyond nearest neighbours while plain correlations do not.
    n = 8
    theta = np.eye(n) * 2.0
    for i in range(n - 1):
        theta[i, i + 1] = theta[i + 1, i] = -0.8
    cov = np.linalg.inv(theta)
    x = np.linalg.cholesky(cov) @ rng.standard_normal((n, 100_000))
    p = estimators.partial(x, method="sample")
    d = np.sqrt(np.diag(theta))
    truth = -theta / np.outer(d, d)
    np.fill_diagonal(truth, 1.0)
    assert np.abs(p - truth).max() < 0.02
    assert abs(estimators.pearson(x)[0, 2]) > 0.1  # plain correlation is not zero


def test_glasso_partial_is_sparse_on_chain(rng):
    n = 8
    theta = np.eye(n) * 2.0
    for i in range(n - 1):
        theta[i, i + 1] = theta[i + 1, i] = -0.8
    x = np.linalg.cholesky(np.linalg.inv(theta)) @ rng.standard_normal((n, 5000))
    p = estimators.partial(x, method="glasso", alpha=0.05)
    far = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) > 1
    assert np.abs(p[far]).max() < 0.05
    assert np.abs(np.diag(p, 1)).min() > 0.2


def test_mode_removal_uncovers_spatial_structure_under_common_mode():
    sc = Scenario(topology=Topology("chain", 16), n_steps=20_000, seed=3,
                  spatial=SpatialSpec(c=0.6, length=1.0), common=CommonModeSpec(strength=1.5))
    ds = generate(sc)
    raw = estimators.pearson(ds.latent)
    resid, _ = estimators.remove_modes(ds.latent, 1)
    iu = np.triu_indices(16, 1)
    spatial_truth = 0.6 * np.exp(-ds.layout.distances() / 1.0)
    # Raw correlations are dominated by the common mode (all large).
    assert raw[iu].min() > 0.5
    # After removing the top mode, near pairs stay correlated and far pairs
    # drop to about zero. The top principal component also absorbs part of
    # the smooth spatial field, so near-neighbour values come out lower than
    # the planted 0.6 * exp(-1) = 0.22: mode removal is a blunt correction.
    near = np.diag(resid, 1).mean()
    far = resid[0, 8:].mean()
    assert near > 0.1 and abs(far) < 0.1
    # Raw correlations carry the pattern shifted up by the common mode; the
    # residual values are far closer to the planted spatial correlations.
    err = lambda m: np.abs(m[iu] - spatial_truth[iu]).mean()
    assert err(resid) < 0.25 * err(raw)
