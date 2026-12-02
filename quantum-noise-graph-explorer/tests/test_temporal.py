import numpy as np
import pytest

from qnge.config import TemporalSpec
from qnge.simulation import temporal

STATIONARY = [
    TemporalSpec("white"),
    TemporalSpec("ou", phi=0.8),
    TemporalSpec("power_law", alpha=1.0),
    TemporalSpec("power_law", alpha=0.5),
    TemporalSpec("periodic", frequency=0.07),
    TemporalSpec("telegraph", switch_prob=0.05),
]


@pytest.mark.parametrize("spec", STATIONARY, ids=lambda s: f"{s.law}")
@pytest.mark.parametrize("n_steps", [512, 513])
def test_unit_ensemble_variance(spec, n_steps):
    x = temporal.sample(spec, 4000, n_steps, np.random.default_rng(0))
    # Ensemble variance at each time, averaged over time.
    v = x.var(axis=0).mean()
    assert abs(v - 1.0) < 0.05, v


def test_random_walk_has_unit_increments():
    x = temporal.sample(TemporalSpec("random_walk"), 200, 2000, np.random.default_rng(1))
    assert abs(np.diff(x, axis=1).var() - 1.0) < 0.02


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.95])
def test_ar1_lag_one_autocorrelation(phi):
    x = temporal.sample(TemporalSpec("ou", phi=phi), 200, 5000, np.random.default_rng(2))
    x = x - x.mean(axis=1, keepdims=True)
    r1 = (x[:, 1:] * x[:, :-1]).sum() / (x**2).sum()
    assert abs(r1 - phi) < 0.01


@pytest.mark.parametrize("alpha", [0.0, 1.0, 2.0])
def test_power_law_spectral_slope(alpha):
    n = 4096
    x = temporal.sample(TemporalSpec("power_law", alpha=alpha), 300, n, np.random.default_rng(3))
    psd = (np.abs(np.fft.rfft(x, axis=1)) ** 2).mean(axis=0)
    f = np.arange(psd.size) / n
    sel = (f > 2 / n) & (f < 0.4)
    slope = np.polyfit(np.log(f[sel]), np.log(psd[sel]), 1)[0]
    assert abs(slope + alpha) < 0.05, slope


def test_periodic_channels_are_coherent_within_a_realisation():
    # Same frequency, random phases: sample correlation = cos(phase difference),
    # even though the ensemble covariance is zero.
    x = temporal.sample(TemporalSpec("periodic", frequency=0.05), 2, 2000, np.random.default_rng(4))
    r = np.corrcoef(x)[0, 1]
    # Recover phases from the signals and compare.
    t = np.arange(2000)
    ph = [np.angle((xi * np.exp(-2j * np.pi * 0.05 * t)).sum()) for xi in x]
    assert abs(r - np.cos(ph[0] - ph[1])) < 0.01


def test_telegraph_values_and_switch_rate():
    p = 0.03
    x = temporal.sample(TemporalSpec("telegraph", switch_prob=p), 100, 5000, np.random.default_rng(5))
    assert set(np.unique(x)) == {-1.0, 1.0}
    rate = (np.diff(x, axis=1) != 0).mean()
    assert abs(rate - p) < 0.003


@pytest.mark.parametrize(
    "spec",
    [
        TemporalSpec("ou", phi=1.0),
        TemporalSpec("periodic", frequency=0.6),
        TemporalSpec("telegraph", switch_prob=0.0),
        TemporalSpec("power_law", alpha=-1.0),
    ],
)
def test_invalid_parameters_refused(spec):
    with pytest.raises(ValueError):
        temporal.sample(spec, 2, 100, np.random.default_rng(0))
