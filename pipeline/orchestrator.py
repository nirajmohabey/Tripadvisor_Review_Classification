from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from decision_engine.recommendations import derive_recommendations
from evaluation.compare import build_comparison_table, pick_best_model
from evaluation.evaluate import evaluate_and_write, evaluate_model
from insights.aggregation import aggregate_by_dimensions
from insights.engine import generate_insights
from pipeline.config_loader import load_config, repo_root, resolve_path
from pipeline.ingest import load_reviews_csv
from pipeline.preprocess import preprocess_frame
from pipeline.splits import make_splits
from pipeline.train import load_model, train_and_save


def _json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _sanitize(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: _sanitize(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_sanitize(v) for v in o]
        if isinstance(o, (float, int, str)) or o is None:
            return o
        return str(o)

    with path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize(obj), f, indent=2)


def run_training_pipeline(
    config_path: str | Path,
    *,
    dataset_path: str | Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """
    Full reproducible job: ingest → preprocess → split → train → evaluate → insights → aggregation.
    """
    root = repo_root()
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])

    data_path = Path(dataset_path) if dataset_path else resolve_path(cfg, "sample_dataset", base=root)
    models_dir = resolve_path(cfg, "models_dir", base=root)
    outputs_base = resolve_path(cfg, "outputs_dir", base=root)

    rid = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = outputs_base / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    df = load_reviews_csv(data_path, cfg)
    text_col = cfg["ingestion"]["text_column"]
    label_col = cfg["ingestion"]["label_column"]

    df = preprocess_frame(df, text_col, cfg)
    model_text_col = "_text_clean"

    train_df, val_df, test_df = make_splits(df, model_text_col, label_col, cfg)

    model_specs = [
        cfg["models"]["baseline"],
        cfg["models"]["improved"],
    ]
    trained = {}
    for spec in model_specs:
        path = train_and_save(train_df, model_text_col, label_col, spec, models_dir)
        trained[spec["name"]] = str(path)

    comparison_val: dict[str, dict[str, Any]] = {}
    comparison_test: dict[str, dict[str, Any]] = {}

    for spec in model_specs:
        name = spec["name"]
        model = load_model(models_dir, name)
        comparison_val[name] = evaluate_model(model, val_df, model_text_col, label_col, cfg)
        comparison_test[name] = evaluate_model(model, test_df, model_text_col, label_col, cfg)
        evaluate_and_write(
            model,
            val_df,
            model_text_col,
            label_col,
            cfg,
            run_dir / f"metrics_val_{name}.json",
        )
        evaluate_and_write(
            model,
            test_df,
            model_text_col,
            label_col,
            cfg,
            run_dir / f"metrics_test_{name}.json",
        )

    best = pick_best_model(comparison_val, "f1_weighted")
    best_model = load_model(models_dir, best)

    full_X = df[model_text_col].astype(str)
    predictions = best_model.predict(full_X)

    insights = generate_insights(df, model_text_col, predictions, best_model, cfg)
    aggregation = aggregate_by_dimensions(df, predictions, cfg)
    decisions = derive_recommendations(
        aggregation,
        insights["sentiment_distribution"],
        cfg,
    )

    comparison_payload = {
        "validation": build_comparison_table(comparison_val),
        "test": build_comparison_table(comparison_test),
        "selected_model": best,
        "selection_metric": "f1_weighted",
        "selection_split": "validation",
    }

    _json_dump(run_dir / "comparison.json", comparison_payload)
    _json_dump(run_dir / "insights.json", insights)
    _json_dump(run_dir / "aggregation.json", aggregation)
    _json_dump(run_dir / "decisions.json", decisions)

    # Predictions for downstream UI / API
    pred_df = df[[c for c in df.columns if c != "_text_clean"]].copy()
    pred_df["predicted_label"] = predictions
    pred_df["predicted_sentiment"] = pred_df["predicted_label"].map(
        lambda x: cfg["evaluation"]["label_names"].get(int(x), str(x))
    )
    pred_path = run_dir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    manifest = {
        "run_id": rid,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "dataset": str(data_path.resolve()),
        "n_rows_after_preprocess": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "models_trained": trained,
        "best_model": best,
        "outputs": {
            "comparison": str((run_dir / "comparison.json").resolve()),
            "insights": str((run_dir / "insights.json").resolve()),
            "aggregation": str((run_dir / "aggregation.json").resolve()),
            "decisions": str((run_dir / "decisions.json").resolve()),
            "predictions": str(pred_path.resolve()),
        },
    }
    _json_dump(run_dir / "manifest.json", manifest)
    _json_dump(outputs_base / "latest_run.json", {"run_id": rid, "run_dir": str(run_dir.resolve())})

    return manifest
