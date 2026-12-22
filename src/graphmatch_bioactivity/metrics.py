"""Classification, ranking and early-enrichment metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
    brier_score_loss, f1_score, matthews_corrcoef, precision_score, recall_score,
    roc_auc_score)


def choose_mcc_threshold(labels, scores):
    labels, scores = np.asarray(labels, int), np.asarray(scores, float)
    if len(np.unique(labels)) < 2:
        return 0.5, float("nan")
    candidates = np.unique(np.r_[np.linspace(0, 1, 401), np.quantile(scores, np.linspace(0, 1, 101))])
    ranked = [(matthews_corrcoef(labels, scores >= threshold), -abs(threshold - .5), threshold)
              for threshold in candidates]
    mcc, _, threshold = max(ranked)
    return float(threshold), float(mcc)


def enrichment_factor(labels, scores, fraction):
    labels, scores = np.asarray(labels, int), np.asarray(scores, float)
    if not len(labels) or labels.mean() == 0:
        return float("nan")
    count = max(1, int(np.ceil(len(labels) * fraction)))
    return float(labels[np.argsort(-scores)[:count]].mean() / labels.mean())


def binary_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels, int), np.asarray(scores, float)
    predicted = (scores >= threshold).astype(int)
    tp = int(((labels == 1) & (predicted == 1)).sum())
    tn = int(((labels == 0) & (predicted == 0)).sum())
    fp = int(((labels == 0) & (predicted == 1)).sum())
    fn = int(((labels == 1) & (predicted == 0)).sum())
    two_classes = len(np.unique(labels)) == 2
    return {
        "n": int(len(labels)), "positive_prevalence": float(labels.mean()),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(labels, scores)) if two_classes else float("nan"),
        "pr_auc": float(average_precision_score(labels, scores)) if two_classes else float("nan"),
        "mcc": float(matthews_corrcoef(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "brier": float(brier_score_loss(labels, scores)),
        "predicted_positive_rate": float(predicted.mean()),
        "ef_1pct": enrichment_factor(labels, scores, .01),
        "ef_2pct": enrichment_factor(labels, scores, .02),
        "ef_5pct": enrichment_factor(labels, scores, .05),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def raw_score_frame(frame):
    """Ensure Brier scores and thresholds use sigmoid scores even after percentile export."""
    if "reference_percentile" not in frame:
        return frame
    if "raw_score" not in frame:
        raise ValueError("Percentile predictions must include raw_score for evaluation")
    return frame.assign(score=frame.raw_score)


def evaluate_frame(frame, threshold):
    frame = raw_score_frame(frame)
    overall = binary_metrics(frame.label, frame.score, threshold)
    rows = []
    if "protein_id" in frame:
        for protein, group in frame.groupby("protein_id", sort=True):
            rows.append({"protein_id": protein, **binary_metrics(group.label, group.score, threshold)})
    proteins = pd.DataFrame(rows)
    macro = {}
    if not proteins.empty:
        for column in ("roc_auc", "pr_auc", "mcc", "balanced_accuracy", "ef_1pct", "ef_2pct", "ef_5pct"):
            macro[f"macro_{column}"] = float(proteins[column].mean())
    return {**overall, **macro}, proteins

