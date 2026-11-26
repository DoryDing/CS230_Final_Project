"""Validation threshold selection and held-out metrics."""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

def choose_threshold(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    candidates = np.unique(np.r_[0.0, scores, np.nextafter(scores.max(), np.inf)])
    # Ties favor fewer alerts; selection is performed only on validation data.
    return float(max(candidates, key=lambda t: (f1_score(labels, scores >= t, zero_division=0), t)))

def classification_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    pred = scores >= threshold
    return {'F1': float(f1_score(labels, pred, zero_division=0)),
            'precision': float(precision_score(labels, pred, zero_division=0)),
            'recall': float(recall_score(labels, pred, zero_division=0)),
            'AUROC': float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
            'threshold': float(threshold), 'examples': len(labels)}
