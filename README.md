# Tripadvisor review analysis

Train and compare sentiment classifiers on review text. The reports show changes by time and category, with keywords that help explain the results.

To run the local API, install `requirements.txt`, run `python cli.py train --publish`, then `python cli.py serve`. Open `http://127.0.0.1:8000`.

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
python cli.py train --publish

# Custom dataset, separate from the published dashboard
python cli.py train --dataset path/to/reviews.csv

# API + dashboard (after at least one train)
python cli.py serve
# → http://127.0.0.1:8000
```

### Operator access and limits

The local dashboard permits read-only access from loopback. To enable API training, provision one random `REVIEW_OPERATOR_TOKEN` of at least 32 characters in the server environment. Keep it out of the dashboard and send it in the `Authorization: Bearer <token>` header from a trusted operator client. For network serving, set `REVIEW_PUBLIC_ORIGIN` to the exact HTTPS origin, including any nonstandard port. Use a TLS proxy that preserves the Host header. All network requests require the bearer token. Browser requests must match the configured origin.

A single API worker accepts one training request at a time and six per hour for the operator. A filesystem lock serializes training across processes. The worker accepts UTF-8 CSV only, with at most 2 MiB of data, 10,000 rows, 32 columns, 8,192 characters per field and 256 categories. Compressed inputs are unsupported. Uploads use temporary files. The subprocess has 60 CPU seconds, 90 elapsed seconds, 2 GiB of memory and a 16 MiB file limit. Runs are limited to 64 MiB each. Archive old runs before reaching 20 runs or 512 MiB under `outputs/`. Keep the currently published run in place.

### API

- `GET /api/health`
- `GET /api/latest/run` — manifest
- `GET /api/latest/insights` | `comparison` | `aggregation` | `decisions`
- `POST /api/jobs/train` accepts a multipart CSV in the `file` field. An empty body uses the configured sample. Pass `?publish=true` only when a successful run should replace the dashboard selection.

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

Model files and their metadata live under `outputs/runs/<run_id>/models/`. Each run gets a unique directory. Reusing a completed ID fails. A successful run only changes `outputs/latest_run.json` when the operator explicitly requests publication. The marker is replaced atomically.

For spreadsheet safety, the export copy prefixes a single quote to cells and headings that start with a formula character, including after whitespace or control characters. Training uses the original strings. Keep the original dataset when exact text is needed.

---

## Limitations (explicit)

- **Linear bag-of-words models** — strong baselines and interpretable, but not SOTA on nuanced sentiment; no transformer in the default stack (keeps CPU-only installs fast and reproducible).
- **Small data → noisy metrics** — the sample CSV is for **demonstration**; real benchmarks need thousands+ of labeled rows.
- **Pickle/joblib** — artifacts are tied to **compatible** scikit-learn versions; pin versions in production.
- **English stopwords** in some insight paths; multilingual reviews need different tokenization.
- This setup supports a single operator and per-worker rate limits. Use shared authentication and quotas if deploying several workers.

---

## Migration note

The current training pipeline loads only the models it generated in the same staging directory. Legacy model files remain separate.
