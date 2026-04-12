from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def aggregate_by_dimensions(
    df: pd.DataFrame,
    predictions: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Group summaries by predicted sentiment, time period, and category when columns exist.
    """
    names = cfg["evaluation"]["label_names"]
    sentiment_cols = [names.get(i, str(i)) for i in cfg["evaluation"]["labels"]]
    out: dict[str, Any] = {}

    work = df.copy()
    work["_pred"] = predictions
    work["_pred_name"] = work["_pred"].map(lambda x: names.get(int(x), str(x)))

    # By sentiment (predicted)
    g_sent = work.groupby("_pred_name", observed=True)
    out["by_predicted_sentiment"] = {
        str(name): {
            "count": int(len(sub)),
            "share_of_dataset": round(len(sub) / len(work), 4) if len(work) else 0.0,
        }
        for name, sub in g_sent
    }

    date_col = cfg["ingestion"].get("date_column")
    if date_col and date_col in work.columns and work[date_col].notna().any():
        w = work.dropna(subset=[date_col])
        w["_month"] = pd.to_datetime(w[date_col]).dt.to_period("M").astype(str)
        by_time = (
            w.groupby(["_month", "_pred_name"], observed=True)
            .size()
            .unstack(fill_value=0)
            .reindex(columns=sentiment_cols, fill_value=0)
        )
        out["by_month_and_sentiment"] = {
            str(month): {str(col): int(by_time.loc[month, col]) for col in by_time.columns}
            for month in by_time.index
        }
        # Net sentiment score: positive rate minus negative rate per month
        month_stats = []
        for month in sorted(w["_month"].unique()):
            sub = w[w["_month"] == month]
            n = len(sub)
            pos = int((sub["_pred"] == 2).sum())
            neg = int((sub["_pred"] == 0).sum())
            neu = int((sub["_pred"] == 1).sum())
            month_stats.append(
                {
                    "month": str(month),
                    "n_reviews": n,
                    "positive_rate": round(pos / n, 4) if n else 0.0,
                    "negative_rate": round(neg / n, 4) if n else 0.0,
                    "neutral_rate": round(neu / n, 4) if n else 0.0,
                }
            )
        out["monthly_sentiment_rates"] = month_stats

    cat_col = cfg["ingestion"].get("category_column")
    if cat_col and cat_col in work.columns:
        g_cat = work.groupby([cat_col, "_pred_name"], observed=True).size().unstack(fill_value=0)
        g_cat = g_cat.reindex(columns=sentiment_cols, fill_value=0)
        out["by_category_and_sentiment"] = {
            str(cat): {str(c): int(g_cat.loc[cat, c]) for c in g_cat.columns}
            for cat in g_cat.index
        }
        cat_summary = []
        for cat in sorted(work[cat_col].astype(str).unique()):
            sub = work[work[cat_col].astype(str) == cat]
            n = len(sub)
            if n == 0:
                continue
            cat_summary.append(
                {
                    "category": str(cat),
                    "n_reviews": n,
                    "positive_rate": round(float((sub["_pred"] == 2).mean()), 4),
                    "negative_rate": round(float((sub["_pred"] == 0).mean()), 4),
                }
            )
        out["category_summary"] = sorted(
            cat_summary, key=lambda x: x["negative_rate"], reverse=True
        )

    return out
