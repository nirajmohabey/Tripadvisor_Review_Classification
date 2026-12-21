from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from pipeline.artifacts import binary_output, text_output
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _make_vectorizer(spec: dict[str, Any]) -> CountVectorizer | TfidfVectorizer:
    t = spec["type"]
    ng = tuple(spec["ngram_range"])
    common = dict(
        max_features=spec.get("max_features"),
        ngram_range=ng,
        min_df=spec.get("min_df", 1),
        max_df=spec.get("max_df", 1.0),
    )
    if t == "count":
        return CountVectorizer(**common)
    if t == "tfidf":
        return TfidfVectorizer(
            **common,
            sublinear_tf=bool(spec.get("sublinear_tf", False)),
        )
    raise ValueError(f"Unknown vectorizer type: {t}")


def _make_classifier(spec: dict[str, Any]) -> LogisticRegression:
    if spec["type"] != "logistic_regression":
        raise ValueError(f"Unsupported classifier: {spec['type']}")
    return LogisticRegression(
        C=float(spec.get("C", 1.0)),
        max_iter=int(spec.get("max_iter", 1000)),
        class_weight=spec.get("class_weight"),
        solver="lbfgs",
        random_state=42,
    )


def build_model_pipeline(model_cfg: dict[str, Any]) -> Pipeline:
    vec = _make_vectorizer(model_cfg["vectorizer"])
    clf = _make_classifier(model_cfg["classifier"])
    return Pipeline(
        [
            ("vectorizer", vec),
            ("classifier", clf),
        ]
    )


def train_and_save(
    train_df: pd.DataFrame,
    text_col: str,
    label_col: str,
    model_cfg: dict[str, Any],
    models_dir: Path,
) -> Path:
    """Fit pipeline on training data and persist with sidecar metadata."""
    pipe = build_model_pipeline(model_cfg)
    X = train_df[text_col].astype(str)
    y = train_df[label_col].astype(int)
    pipe.fit(X, y)

    models_dir.mkdir(parents=True, exist_ok=True)
    key = model_cfg["name"]
    model_path = models_dir / f"{key}.joblib"
    with binary_output(model_path) as stream:
        joblib.dump(pipe, stream)

    meta = {
        "name": key,
        "vectorizer": model_cfg["vectorizer"]["type"],
        "classifier": model_cfg["classifier"]["type"],
        "n_train": int(len(train_df)),
    }
    with text_output(models_dir / f"{key}.meta.json") as f:
        json.dump(meta, f, indent=2)
    return model_path


def load_model(models_dir: Path, name: str) -> Pipeline:
    path = models_dir / f"{name}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact missing: {path}")
    return joblib.load(path)
