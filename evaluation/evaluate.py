from __future__ import annotations

from pathlib import Path
from pipeline.artifacts import text_output
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from evaluation.metrics import compute_metrics


def evaluate_model(
    model: Pipeline,
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    X = df[text_col].astype(str)
    y = df[label_col].astype(int).to_numpy()
    y_pred = model.predict(X)
    metrics = compute_metrics(y, y_pred, cfg)
    metrics["n_samples"] = int(len(df))
    return metrics


def evaluate_and_write(
    model: Pipeline,
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    cfg: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    result = evaluate_model(model, df, text_col, label_col, cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # classification_report contains numpy floats in nested dict — json-safe dump
    import json

    def _sanitize(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: _sanitize(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_sanitize(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        return o

    with text_output(out_path) as f:
        json.dump(_sanitize(result), f, indent=2)
    return result
