from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def load_reviews_csv(path: str | Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """Load a review dataset from CSV with required columns."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset not found: {p}")

    df = pd.read_csv(p, encoding="utf-8")
    ing = cfg["ingestion"]
    text_col = ing["text_column"]
    label_col = ing["label_column"]

    missing = [c for c in (text_col, label_col) if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}. Found: {list(df.columns)}")

    df = df.copy()
    df[text_col] = df[text_col].astype(str)
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce")
    if df[label_col].isna().any():
        raise ValueError("label column contains non-numeric or empty values")

    df[label_col] = df[label_col].astype(int)

    date_col = ing.get("date_column")
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    return df
