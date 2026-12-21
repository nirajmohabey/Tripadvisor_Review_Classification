from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd


def load_reviews_csv(path: str | Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """Load a review dataset from CSV with required columns."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset not found: {p}")

    if p.suffix.lower() != ".csv" or p.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Expected a plain CSV file up to 2 MiB")
    # Explicit text decoding avoids extension-based decompression. Check the
    # complete record shape before constructing a DataFrame.
    rows = []
    with p.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not 1 <= len(header) <= 32 or len(set(header)) != len(header):
            raise ValueError("Expected 1 to 32 unique column names")
        if any(not name or len(name) > 128 or "\x00" in name for name in header):
            raise ValueError("Invalid CSV header")
        for row in reader:
            if not row:
                continue
            if len(rows) >= 10000 or len(row) != len(header):
                raise ValueError("Too many rows or inconsistent columns")
            if any(len(value) > 8192 or "\x00" in value for value in row):
                raise ValueError("Invalid CSV field")
            rows.append(row)
    df = pd.DataFrame(rows, columns=header)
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

    if not df[label_col].isin(cfg["evaluation"]["labels"]).all():
        raise ValueError("Unknown sentiment label")
    df[label_col] = df[label_col].astype(int)
    category = ing.get("category_column")
    if category in df and (df[category].nunique() > 256 or df[category].str.len().max() > 128):
        raise ValueError("Too many categories or category name too long")

    date_col = ing.get("date_column")
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    return df
