from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(cfg: dict[str, Any], key: str, *, base: Path | None = None) -> Path:
    root = base or repo_root()
    rel = cfg["paths"][key]
    return (root / rel).resolve()
