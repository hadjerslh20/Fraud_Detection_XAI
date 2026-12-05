"""Metrics, curves and threshold selection."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve)


def choose_threshold(y, proba, beta=2.0):
    """Maximise F-beta on VALIDATION data (beta>1 favours recall). Never on test."""
    p, r, t = precision_recall_curve(y, proba)
    p, r = p[:-1], r[:-1]
    f = (1 + beta**2) * p * r / np.clip(beta**2 * p + r, 1e-12, None)
    return float(t[int(np.nanargmax(f))])


def evaluate(y, proba, thr=0.5, curves=False):
    y = np.asarray(y)
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"threshold": float(thr), "accuracy": accuracy_score(y, pred),
           "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0),
           "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba)}
    out = {k: float(v) for k, v in out.items()}
    out["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    if curves:
        fpr, tpr, _ = roc_curve(y, proba)
        p, r, _ = precision_recall_curve(y, proba)
        idx = lambda a: np.linspace(0, len(a) - 1, min(len(a), 300)).astype(int)
        out["roc"] = {"fpr": fpr[idx(fpr)].tolist(), "tpr": tpr[idx(tpr)].tolist()}
        out["pr"] = {"precision": p[idx(p)].tolist(), "recall": r[idx(r)].tolist()}
    return out
