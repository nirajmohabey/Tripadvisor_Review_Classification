from __future__ import annotations

from typing import Any


def derive_recommendations(
    aggregation: dict[str, Any],
    distribution: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Convert aggregated metrics into short decision-support bullets (no ML — transparent rules).
    """
    _ = cfg
    recs: list[dict[str, str]] = []
    props = distribution.get("proportions", {})
    neg_p = props.get("negative", 0.0)
    pos_p = props.get("positive", 0.0)

    if neg_p >= 0.35:
        recs.append(
            {
                "severity": "high",
                "area": "operations",
                "signal": "elevated_negative_share",
                "message": f"Negative predicted share is {neg_p:.1%}; prioritize service recovery and root-cause review.",
            }
        )
    elif neg_p >= 0.2:
        recs.append(
            {
                "severity": "medium",
                "area": "operations",
                "signal": "moderate_negative_share",
                "message": f"Negative predicted share is {neg_p:.1%}; monitor categories with highest negative rates.",
            }
        )

    if pos_p >= 0.45:
        recs.append(
            {
                "severity": "info",
                "area": "marketing",
                "signal": "strong_positive_signal",
                "message": f"Positive predicted share is {pos_p:.1%}; candidate themes for testimonials and campaigns.",
            }
        )

    cat_summary = aggregation.get("category_summary") or []
    for row in cat_summary[:3]:
        if row.get("negative_rate", 0) >= 0.4:
            recs.append(
                {
                    "severity": "high",
                    "area": "category_focus",
                    "signal": "category_negative_cluster",
                    "message": (
                        f"Category '{row['category']}' shows negative rate "
                        f"{row['negative_rate']:.1%} over {row['n_reviews']} reviews."
                    ),
                }
            )

    monthly = aggregation.get("monthly_sentiment_rates") or []
    if len(monthly) >= 2:
        last = monthly[-1]
        prev = monthly[-2]
        delta = last["negative_rate"] - prev["negative_rate"]
        if delta >= 0.12:
            recs.append(
                {
                    "severity": "medium",
                    "area": "trend",
                    "signal": "negative_rate_increase",
                    "message": (
                        f"Negative rate rose from {prev['negative_rate']:.1%} to "
                        f"{last['negative_rate']:.1%} ({last['month']} vs {prev['month']})."
                    ),
                }
            )

    return {"recommendations": recs, "n_signals": len(recs)}
