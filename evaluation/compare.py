from __future__ import annotations

from typing import Any


def pick_best_model(comparison: dict[str, dict[str, Any]], metric: str = "f1_weighted") -> str:
    """Return model name with highest metric on the chosen split (e.g. validation)."""
    candidates: list[tuple[float, str]] = []
    for name, payload in comparison.items():
        v = payload.get(metric)
        if v is None:
            continue
        candidates.append((float(v), name))
    if not candidates:
        raise ValueError("No models to compare")
    candidates.sort(key=lambda x: (-x[0], x[1]))
    return candidates[0][1]


def build_comparison_table(comparison: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for name, m in comparison.items():
        rows.append(
            {
                "model": name,
                "accuracy": m.get("accuracy"),
                "precision_weighted": m.get("precision_weighted"),
                "recall_weighted": m.get("recall_weighted"),
                "f1_weighted": m.get("f1_weighted"),
                "n_samples": m.get("n_samples"),
            }
        )
    return sorted(rows, key=lambda r: r["f1_weighted"] or 0.0, reverse=True)
