"""Metrics for the LOGO evaluation. Fake is the positive class."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auc(fake_scores, real_scores):
    labels = np.r_[np.ones(len(fake_scores)), np.zeros(len(real_scores))]
    return float(roc_auc_score(labels, np.r_[fake_scores, real_scores]))


def threshold_at_fpr(real_scores, fpr=0.05):
    """Lowest threshold that flags at most `fpr` of these real images.

    An image is called fake when its score is at or above the threshold.
    """
    ordered = np.sort(np.asarray(real_scores, dtype=np.float64))[::-1]
    allowed = int(np.floor(fpr * len(ordered) + 1e-9))
    return float(np.nextafter(ordered[allowed], np.inf))


def sigmoid(margin):
    return 1.0 / (1.0 + np.exp(-np.clip(margin, -60, 60)))


def calibration_error(labels, probabilities, bins=10):
    index = np.minimum((probabilities * bins).astype(int), bins - 1)
    return float(sum(
        np.mean(index == b)
        * abs(labels[index == b].mean() - probabilities[index == b].mean())
        for b in range(bins) if np.any(index == b)
    ))


def full_metrics(fake_scores, real_scores, threshold):
    fake_scores, real_scores = np.asarray(fake_scores), np.asarray(real_scores)
    scores = np.r_[fake_scores, real_scores]
    labels = np.r_[np.ones(len(fake_scores)), np.zeros(len(real_scores))]
    probabilities = sigmoid(scores)
    tp = int((fake_scores >= threshold).sum())
    fp = int((real_scores >= threshold).sum())
    fn, tn = len(fake_scores) - tp, len(real_scores) - fp
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {
        "n_fake": len(fake_scores), "n_real": len(real_scores),
        "roc_auc": auc(fake_scores, real_scores),
        "pr_auc": float(average_precision_score(labels, scores)),
        "accuracy": (tp + tn) / len(scores),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision, "recall": recall, "specificity": specificity,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "calibration_error": calibration_error(labels, probabilities),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "confusion_true_fake_real_by_pred_fake_real": [[tp, fn], [fp, tn]],
    }


def weighted_auc(scores, is_fake, weights):
    """ROC-AUC for many weightings at once. `weights` is replicates x images."""
    order = np.argsort(scores, kind="stable")
    ordered, fake, w = scores[order], is_fake[order], weights[:, order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    real_mass = np.add.reduceat(w * ~fake, starts, axis=1)
    fake_mass = np.add.reduceat(w * fake, starts, axis=1)
    below = np.cumsum(real_mass, axis=1) - real_mass
    wins = (fake_mass * (below + 0.5 * real_mass)).sum(axis=1)
    return wins / (fake_mass.sum(axis=1) * real_mass.sum(axis=1))
