from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    labels = cfg["evaluation"]["labels"]
    avg = cfg["evaluation"]["average"]
    names = cfg["evaluation"].get("label_names", {})

    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average=avg, labels=labels, zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average=avg, labels=labels, zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average=avg, labels=labels, zero_division=0)
        ),
        "per_class": {},
    }
    for lab in labels:
        mask_t = y_true == lab
        mask_p = y_pred == lab
        tp = int(np.sum((y_true == lab) & (y_pred == lab)))
        support = int(np.sum(mask_t))
        pred_pos = int(np.sum(mask_p))
        prec = tp / pred_pos if pred_pos else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        key = names.get(lab, str(lab))
        out["per_class"][key] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
        }

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=[names.get(i, str(i)) for i in labels],
        output_dict=True,
        zero_division=0,
    )
    out["classification_report"] = report
    return out
