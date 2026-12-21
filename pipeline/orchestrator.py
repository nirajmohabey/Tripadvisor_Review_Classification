from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from filelock import FileLock

from decision_engine.recommendations import derive_recommendations
from evaluation.compare import build_comparison_table, pick_best_model
from evaluation.evaluate import evaluate_and_write, evaluate_model
from insights.aggregation import aggregate_by_dimensions
from insights.engine import generate_insights
from pipeline.artifacts import MAX_RUN_BYTES, text_output, write_predictions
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

    with text_output(path) as f:
        json.dump(_sanitize(obj), f, indent=2)


MAX_RUNS = 20
MAX_STORED_BYTES = 512 * 1024 * 1024


class RunCapacity(Exception):
    pass


def _size(path: Path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_training_pipeline(
    config_path: str | Path,
    *,
    dataset_path: str | Path | None = None,
    run_id: str | None = None,
    publish: bool = False,
    isolated: bool = False,
) -> dict[str, Any]:
    """Complete a private run before an explicit atomic publication decision."""
    config = Path(config_path).resolve()
    cfg = load_config(config)
    data = Path(dataset_path).resolve() if dataset_path else resolve_path(cfg, "sample_dataset")
    base = resolve_path(cfg, "outputs_dir")
    runs = base / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    rid = run_id or uuid.uuid4().hex
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", rid):
        raise ValueError("Invalid run ID")

    final = runs / rid
    with FileLock(str(base / ".training.lock"), timeout=0):
        if final.exists():
            raise FileExistsError("A completed run cannot be replaced")
        if (sum(p.is_dir() for p in runs.iterdir()) >= MAX_RUNS
                or _size(base) + MAX_RUN_BYTES > MAX_STORED_BYTES
                or shutil.disk_usage(base).free < 2 * MAX_RUN_BYTES):
            raise RunCapacity("Archive old runs before training")
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=base) as scratch:
            stage = Path(scratch) / "run"
            stage.mkdir()
            if isolated:
                env = {k: v for k, v in os.environ.items() if k != "REVIEW_OPERATOR_TOKEN"}
                for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env[variable] = "1"
                result = subprocess.run(
                    [sys.executable, "-m", "pipeline.worker", str(config), str(data), str(stage), str(final)],
                    cwd=repo_root(), env=env, timeout=90, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if result.returncode == 2:
                    raise ValueError("Invalid input dataset")
                if result.returncode:
                    raise RuntimeError("Training worker could not complete")
            else:
                _train(config, data, stage, final)
            manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
            if _size(stage) > MAX_RUN_BYTES:
                raise RunCapacity("Training output exceeds 64 MiB")
            stage.rename(final)
            if publish:
                marker = Path(scratch) / "latest_run.json"
                _json_dump(marker, {"run_id": rid, "run_dir": str(final)})
                os.replace(marker, base / "latest_run.json")
            return manifest


def _train(config_path: Path, data_path: Path, run_dir: Path, final: Path) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])
    rid = final.name
    models_dir = run_dir / "models"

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
        trained[spec["name"]] = str(final / "models" / path.name)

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
    write_predictions(pred_df, pred_path)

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
            "comparison": str((final / "comparison.json").resolve()),
            "insights": str((final / "insights.json").resolve()),
            "aggregation": str((final / "aggregation.json").resolve()),
            "decisions": str((final / "decisions.json").resolve()),
            "predictions": str(final / pred_path.name),
        },
    }
    _json_dump(run_dir / "manifest.json", manifest)
