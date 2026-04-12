from __future__ import annotations

import re
from typing import Any

import pandas as pd


_HTML_RE = re.compile(r"<[^>]+>")


def clean_text(text: str, cfg: dict[str, Any]) -> str:
    opts = cfg["preprocess"]
    s = text
    if opts.get("strip_html", True):
        s = _HTML_RE.sub(" ", s)
    if opts.get("collapse_whitespace", True):
        s = re.sub(r"\s+", " ", s).strip()
    if opts.get("lowercase", True):
        s = s.lower()
    return s


def preprocess_frame(df: pd.DataFrame, text_column: str, cfg: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    out["_text_clean"] = out[text_column].map(lambda t: clean_text(str(t), cfg))
    min_len = int(cfg["preprocess"].get("min_token_length", 1))
    mask = out["_text_clean"].str.split().map(lambda xs: sum(len(w) >= min_len for w in xs) > 0)
    out = out.loc[mask].reset_index(drop=True)
    return out
