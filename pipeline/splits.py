from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def make_splits(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / validation / test split."""
    sp = cfg["split"]
    seed = int(cfg["project"]["random_seed"])
    test_size = float(sp["test_size"])
    val_size = float(sp["val_size"])

    strat = df[label_column] if sp.get("stratify", True) else None

    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=strat,
    )
    strat_tv = train_val[label_column] if sp.get("stratify", True) else None
    val_fraction = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_fraction,
        random_state=seed,
        stratify=strat_tv,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
