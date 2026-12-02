"""Scores that compare what the pipeline recovers with the planted truth.

All edge scores use the upper triangle only (each pair once).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score


def true_edges(corr_true: np.ndarray, cut: float) -> np.ndarray:
    """Pairs whose planted |correlation| exceeds `cut` (boolean, symmetric)."""
    m = np.abs(corr_true) > cut
    np.fill_diagonal(m, False)
    return m


def edge_scores(found: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    iu = np.triu_indices(found.shape[0], 1)
    f, t = found[iu].astype(bool), truth[iu].astype(bool)
    tp = int((f & t).sum())
    fp = int((f & ~t).sum())
    fn = int((~f & t).sum())
    tn = int((~f & ~t).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    if tp + fp + fn == 0:
        f1 = 1.0  # nothing to find and nothing found
    else:
        f1 = 2 * tp / (2 * tp + fp + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
    }


def edge_auc(scores: np.ndarray, truth: np.ndarray) -> float:
    """Area under the ROC curve of |score| for separating true from absent
    edges, over all thresholds (avoids choosing one threshold)."""
    iu = np.triu_indices(scores.shape[0], 1)
    t = truth[iu].astype(bool)
    if t.all() or not t.any():
        return float("nan")
    return float(roc_auc_score(t, np.abs(scores[iu])))


def estimation_error(corr_hat: np.ndarray, corr_true: np.ndarray) -> dict[str, float]:
    """Errors on the off-diagonal entries."""
    off = ~np.eye(corr_hat.shape[0], dtype=bool)
    d = corr_hat[off] - corr_true[off]
    denom = np.linalg.norm(corr_true[off])
    return {
        "rel_frobenius": float(np.linalg.norm(d) / denom) if denom > 0 else float("nan"),
        "abs_frobenius": float(np.linalg.norm(d) / 2 ** 0.5),
        "mean_abs": float(np.abs(d).mean()),
        "max_abs": float(np.abs(d).max()),
    }


def cluster_scores(labels_true: np.ndarray, labels_found: np.ndarray) -> dict[str, float]:
    return {
        "ari": float(adjusted_rand_score(labels_true, labels_found)),
        "nmi": float(normalized_mutual_info_score(labels_true, labels_found)),
    }


def set_scores(found: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Precision and recall of a set of nodes (boolean masks)."""
    f, t = found.astype(bool), truth.astype(bool)
    tp = int((f & t).sum())
    return {
        "precision": tp / f.sum() if f.sum() else float("nan"),
        "recall": tp / t.sum() if t.sum() else float("nan"),
    }


def rank_of(score: np.ndarray, index: int) -> int:
    """1-based rank of entry `index` when sorted by descending score."""
    return int((score > score[index]).sum() + 1)
