from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.config_loader import load_config, repo_root
from pipeline.orchestrator import run_training_pipeline


def test_full_pipeline_sample_dataset():
    root = repo_root()
    cfg = root / "configs" / "default.yaml"
    data = root / "data" / "sample_reviews.csv"
    assert cfg.is_file()
    assert data.is_file()

    manifest = run_training_pipeline(cfg, dataset_path=data, run_id="test_run_e2e")

    assert manifest["best_model"] in ("count_lr", "tfidf_lr")
    run_dir = Path(manifest["outputs"]["comparison"]).parent
    assert (run_dir / "insights.json").is_file()
    assert (run_dir / "aggregation.json").is_file()
    assert (run_dir / "decisions.json").is_file()
    assert (run_dir / "predictions.csv").is_file()

    import json

    with (run_dir / "comparison.json").open(encoding="utf-8") as f:
        comp = json.load(f)
    assert "validation" in comp and "test" in comp
    assert comp["selected_model"] == manifest["best_model"]


def test_config_loads():
    cfg = load_config(repo_root() / "configs" / "default.yaml")
    assert cfg["project"]["random_seed"] == 42
    assert "baseline" in cfg["models"] and "improved" in cfg["models"]
