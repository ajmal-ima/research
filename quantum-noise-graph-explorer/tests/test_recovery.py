import numpy as np
import pytest

from qnge.analysis import recovery
from qnge.experiments import registry, runner


def test_edge_scores_counts():
    truth = np.zeros((4, 4), bool)
    truth[0, 1] = truth[1, 0] = truth[2, 3] = truth[3, 2] = True
    found = np.zeros((4, 4), bool)
    found[0, 1] = found[1, 0] = found[0, 2] = found[2, 0] = True
    s = recovery.edge_scores(found, truth)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 1, 3)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["f1"] == 0.5
    assert s["fpr"] == 0.25


def test_empty_truth_and_empty_found_scores_perfect():
    z = np.zeros((3, 3), bool)
    assert recovery.edge_scores(z, z)["f1"] == 1.0


def test_edge_auc_perfect_ranking():
    truth = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], bool)
    scores = np.array([[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1]])
    assert recovery.edge_auc(scores, truth) == 1.0


def test_rank_and_set_scores():
    assert recovery.rank_of(np.array([0.1, 0.5, 0.3]), 2) == 2
    s = recovery.set_scores(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool))
    assert s == {"precision": 0.5, "recall": 0.5}


def test_bbp_threshold_consistent_with_prediction():
    s_star = registry.bbp_threshold_strength(36, 3000)
    ell, _ = registry.bbp_prediction(s_star, 36, 3000)
    assert ell == pytest.approx(1 + np.sqrt(36 / 3000), rel=1e-6)


def test_trial_seeds_unique_and_stable():
    seeds = {runner.trial_seed(k, p, r) for k in registry.EXPERIMENTS for p in range(30) for r in range(200)}
    assert len(seeds) == len(registry.EXPERIMENTS) * 30 * 200
    assert runner.trial_seed("E1", 3, 7) == runner.trial_seed("E1", 3, 7)


@pytest.mark.parametrize("key", list(registry.EXPERIMENTS))
def test_every_experiment_runs_and_summarises(key):
    raw = runner.run([key], "quick", repeats=2, workers=1)[key]
    summ = runner.summarise(raw, key)
    assert summ["repeats"].eq(2).all()
    crits = registry.EXPERIMENTS[key].criteria(summ)
    assert crits and all(c.passed in (True, False, None) for c in crits)
