from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _distribution(predictions: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    names = cfg["evaluation"]["label_names"]
    labels = cfg["evaluation"]["labels"]
    s = pd.Series(predictions)
    counts = s.value_counts().reindex(labels, fill_value=0)
    total = int(counts.sum())
    out = {"counts": {}, "proportions": {}, "total": total}
    for lab in labels:
        key = names.get(lab, str(lab))
        c = int(counts[lab])
        out["counts"][key] = c
        out["proportions"][key] = round(c / total, 4) if total else 0.0
    return out


def _keyword_weights_from_model(
    model: Pipeline,
    cfg: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    vec = model.named_steps["vectorizer"]
    clf: LogisticRegression = model.named_steps["classifier"]
    features = vec.get_feature_names_out()
    coef = clf.coef_
    names = cfg["evaluation"]["label_names"]
    top_k = int(cfg["insights"]["top_k_terms"])

    result: dict[str, list[dict[str, Any]]] = {}
    for row_idx, lab in enumerate(clf.classes_):
        lab_i = int(lab)
        key = names.get(lab_i, str(lab_i))
        w = coef[row_idx]
        order = np.argsort(w)[::-1][:top_k]
        result[key] = [
            {"term": str(features[j]), "coefficient": round(float(w[j]), 6)} for j in order
        ]
    return result


def _ngram_top_terms(
    texts: pd.Series,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    if texts.empty:
        return []
    ng = cfg["insights"]["ngram_range_insight"]
    top_k = int(cfg["insights"]["top_k_ngrams"])
    cv = CountVectorizer(
        ngram_range=tuple(ng),
        max_features=400,
        min_df=1,
        stop_words="english",
    )
    X = cv.fit_transform(texts.astype(str))
    sums = np.asarray(X.sum(axis=0)).ravel()
    feats = cv.get_feature_names_out()
    order = np.argsort(sums)[::-1][:top_k]
    return [
        {"ngram": str(feats[i]), "count": int(sums[i])}
        for i in order
        if sums[i] > 0
    ]


def generate_insights(
    df: pd.DataFrame,
    text_col: str,
    predictions: np.ndarray,
    model: Pipeline,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Structured insights: distribution, coefficient-based keywords,
    and frequency n-grams for predicted positive vs negative reviews.
    """
    dist = _distribution(predictions, cfg)
    keywords = _keyword_weights_from_model(model, cfg)

    neg_mask = predictions == 0
    pos_mask = predictions == 2

    neg_texts = df.loc[neg_mask, text_col]
    pos_texts = df.loc[pos_mask, text_col]

    ngrams_negative = _ngram_top_terms(neg_texts, cfg)
    ngrams_positive = _ngram_top_terms(pos_texts, cfg)

    # Simple frequency of unigrams in negative vs positive (interpretability)
    def _word_freq(series: pd.Series, k: int = 15) -> list[dict[str, Any]]:
        if series.empty:
            return []
        cv1 = CountVectorizer(
            max_features=500,
            ngram_range=(1, 1),
            min_df=1,
            stop_words="english",
        )
        X = cv1.fit_transform(series.astype(str))
        sums = np.asarray(X.sum(axis=0)).ravel()
        feats = cv1.get_feature_names_out()
        order = np.argsort(sums)[::-1][:k]
        return [{"term": str(feats[i]), "count": int(sums[i])} for i in order if sums[i] > 0]

    frequency = {
        "top_terms_in_predicted_negative": _word_freq(neg_texts),
        "top_terms_in_predicted_positive": _word_freq(pos_texts),
    }

    # Co-occurring bigrams overall (dataset-level language)
    all_cv = CountVectorizer(
        ngram_range=(2, 2),
        max_features=200,
        min_df=2,
        stop_words="english",
    )
    X_all = all_cv.fit_transform(df[text_col].astype(str))
    sums_all = np.asarray(X_all.sum(axis=0)).ravel()
    feats_all = all_cv.get_feature_names_out()
    order_all = np.argsort(sums_all)[::-1][: int(cfg["insights"]["top_k_ngrams"])]
    overall_bigrams = [
        {"ngram": str(feats_all[i]), "count": int(sums_all[i])}
        for i in order_all
        if sums_all[i] > 0
    ]

    return {
        "sentiment_distribution": dist,
        "keyword_explanations_logistic": keywords,
        "ngrams_predicted_negative": ngrams_negative,
        "ngrams_predicted_positive": ngrams_positive,
        "unigram_frequency_by_prediction": frequency,
        "overall_top_bigrams": overall_bigrams,
    }
