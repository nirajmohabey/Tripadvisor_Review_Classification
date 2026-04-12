# Review Intelligence System

**End-to-end NLP pipeline** that turns **review datasets** into **sentiment signals**, **model benchmarks**, and **aggregated, decision-ready insights**—not a single-text toy demo.

| In 10 seconds | |
|---------------|---|
| **Problem** | Operations and product teams need **structured insight** from large volumes of review text, not one-off classifications. |
| **What this does** | Ingests CSV → cleans text → trains **two** models → evaluates on held-out data → scores the full corpus → extracts keywords & n-grams → aggregates by **time** and **category** → surfaces **rule-based recommendations**. |
| **How to run** | `pip install -r requirements.txt` → `python cli.py train` → `python cli.py serve` → open `http://127.0.0.1:8000` |

---

## Architecture

```text
data/           Curated + user CSVs (schema below)
configs/        YAML — splits, model hyperparameters, paths, seeds
pipeline/       Ingest → preprocess → stratified splits → train (joblib artifacts)
evaluation/     Accuracy, precision, recall, F1 (weighted + per-class), comparison tables
insights/       Distribution, coefficient-based keywords, n-gram frequencies
decision_engine/ Transparent rules over aggregates (e.g. negative share, category hotspots)
outputs/runs/   Per-run manifest, metrics, insights, aggregation, predictions.csv
api/            FastAPI — health, latest artifacts, train job (+ optional CSV upload)
dashboard/      Product UI — model table, charts, insights, decisions
cli.py          `train` / `serve` entry points
```

**Reproducibility:** `project.random_seed` in `configs/default.yaml` fixes split and model fitting behavior (where supported).

---

## Dataset schema

CSV columns (configurable names in YAML):

| Column | Required | Example |
|--------|----------|---------|
| `review_id` | recommended | `r001` |
| `text` | **yes** | Review body |
| `label` | **yes** (train/eval) | `0` negative, `1` neutral, `2` positive |
| `review_date` | optional (time aggregation) | `2024-01-08` |
| `category` | optional (e.g. Room, Food) | `Room` |

**CSV caveat:** If review text contains commas, **quote the text field** in standard CSV.

---

## Models

1. **Baseline — `count_lr`**  
   `CountVectorizer` (word + char-ngram settings in config) + **multinomial logistic regression** (via `LogisticRegression` + balanced class weights).

2. **Improved — `tfidf_lr`**  
   `TfidfVectorizer` (sublinear TF, n-grams) + same classifier family.

**Selection:** The orchestrator compares **validation F1 (weighted)** and uses the winning model to score the **entire** preprocessed dataset for insights.

---

## Example: model comparison (sample run)

With the bundled `data/sample_reviews.csv` (50 rows), **validation and test sets are small**—metrics are **honest but high-variance**. One illustrative `comparison.json` fragment:

```json
{
  "validation": [
    { "model": "tfidf_lr", "f1_weighted": 0.188, "n_samples": 8 },
    { "model": "count_lr", "f1_weighted": 0.167, "n_samples": 8 }
  ],
  "selected_model": "tfidf_lr",
  "selection_metric": "f1_weighted",
  "selection_split": "validation"
}
```

---

## Example: insight outputs

**Sentiment distribution** (predicted labels on full dataset):

```json
{
  "counts": { "negative": 20, "neutral": 8, "positive": 22 },
  "proportions": { "negative": 0.4, "neutral": 0.16, "positive": 0.44 },
  "total": 50
}
```

**Keyword explanations:** top weighted features per class from the **linear** model (interpretable, not SHAP).

**N-grams:** frequency-based phrases in predicted-positive vs predicted-negative subsets, plus corpus-level bigrams.

**Decision engine** (rules, not ML): e.g. elevated negative share, category-level negative rates, month-over-month negative-rate jumps when dates exist.

---

## Commands

```bash
pip install -r requirements.txt

# Full pipeline: ingest → train both models → evaluate → insights → write outputs/
python cli.py train

# Custom dataset
python cli.py train --dataset path/to/reviews.csv

# API + dashboard (after at least one train)
python cli.py serve
# → http://127.0.0.1:8000
```

**API (selected):**

- `GET /api/health`
- `GET /api/latest/run` — manifest
- `GET /api/latest/insights` | `comparison` | `aggregation` | `decisions`
- `POST /api/jobs/train` — multipart file field `file` optional; default uses config sample path

**Tests:**

```bash
python -m pytest tests/ -v
```

---

## Artifacts

After `train`, see `outputs/runs/<run_id>/`:

- `manifest.json` — dataset path, row counts, best model, paths to all outputs  
- `metrics_val_*.json`, `metrics_test_*.json` — full metric payloads  
- `comparison.json` — side-by-side validation/test tables  
- `insights.json` — distribution, keywords, n-grams  
- `aggregation.json` — by sentiment, month, category  
- `decisions.json` — recommendation objects  
- `predictions.csv` — per-row labels + predicted sentiment  

`models/*.joblib` + `*.meta.json` are written on each train (gitignored by default).

---

## Limitations (explicit)

- **Linear bag-of-words models** — strong baselines and interpretable, but not SOTA on nuanced sentiment; no transformer in the default stack (keeps CPU-only installs fast and reproducible).
- **Small data → noisy metrics** — the sample CSV is for **demonstration**; real benchmarks need thousands+ of labeled rows.
- **Pickle/joblib** — artifacts are tied to **compatible** scikit-learn versions; pin versions in production.
- **English stopwords** in some insight paths; multilingual reviews need different tokenization.
- **No auth / rate limits** on the API — add before any public deployment.

---

## Migration note

The previous single-file Flask demo and ad-hoc pickles (`NLP_model.pkl`, `Cv.pkl`) are **removed**. This repository is now a **structured system**; train produces fresh artifacts under `models/` and `outputs/`.
