# Mini Production ML System: Real-Time E-Commerce Fraud Scoring

ML Model Engineering, Graded Assignment 1 (BITS Pilani WILP)
Preethi S Nair, 2025em1200132

The service scores each e-commerce transaction for fraud risk at checkout. It takes the final
model from my Apex Project-2 work (P3, retail transaction fraud), a tuned HistGradientBoosting
model on 4 features, and wraps it in a leak-free training pipeline, saved model files, a
validated REST API with a fallback rule, a batch scoring CLI, latency benchmarks and drift
checks.

| | |
|---|---|
| Data | Kaggle "Fraudulent E-Commerce Transactions", 1,472,952 rows, 5.01% fraud |
| Split | 60 / 20 / 20, stratified, fitted on train only; chronological check as well |
| Final model | HistGradientBoostingClassifier on `log_amount`, `log_unit_price`, `account_age_days`, `is_new_account` |
| Test result | PR-AUC (average precision) 0.336 [95% CI 0.327 to 0.344], ROC-AUC 0.769; baseline 0.284 / 0.738 |
| Serving | Flask + Pydantic: `GET /health`, `GET /metrics`, `POST /predict` (single or up to 1000) |

## Repository layout

```
README.md            this file
requirements.txt     pinned dependencies (Python 3.13)
data/                Kaggle CSV goes here (not committed; scripts/fetch_data.py)
artifacts/           model.joblib, baseline.joblib, metadata.json, reference_profile.json
src/
  config.py          paths, column names, tuned settings, cost assumptions
  data_pipeline.py   load, rename, stratified split, leakage audit
  features.py        cleaning rules + FeatureBuilder (learns only in fit)
  train.py           dummy, baseline, final model, thresholds, artifact export
  evaluate.py        test-set metrics, cost model, bootstrap CI, chronological check
serving/
  schemas.py         Pydantic request / response contracts
  predictor.py       artifact loading, vectorised scoring, warnings, fallback rule
  app.py             Flask service
  predict_batch.py   batch scoring CLI
  benchmark.py       latency / throughput profiling
monitoring/
  drift.py           PSI + KS drift checks against the training reference profile
scripts/
  robustness_check.py  edge-case and malformed-payload table, fallback check
  fetch_data.py        downloads the Kaggle CSV into data/
  make_fake_data.py    small fake CSV with the same columns (used by the tests)
tests/               25 pytest tests (schemas, leakage, inference integrity, fallback, drift)
reports/             JSON outputs of every step + figures used in the PDF report
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # runs on fake data, no download needed
```

## Reproduce everything

The trained artifacts are committed, so the API, the tests and the robustness check run without
the dataset. To retrain and reproduce every number:

```bash
pip install kagglehub
python scripts/fetch_data.py         # downloads the Kaggle CSV into data/
python -m src.data_pipeline          # splits + reports/leakage_audit.json         (~20 s)
python -m src.train                  # artifacts/ + validation metrics, thresholds  (~25 s)
python -m src.evaluate               # reports/test_metrics.json, figures            (~30 s)
python scripts/robustness_check.py   # reports/robustness.json
python -m monitoring.drift --simulate  # reports/drift_demo.json
```

## Run the API

```bash
python -m serving.app --port 8000            # default rule: cost_optimal
python -m serving.app --rule top_5_percent   # alternative operating rules: best_f1, top_5_percent
```

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"transaction_id\": \"t-1\", \"amount\": 1500.0, \"quantity\": 1, \"account_age_days\": 10, \"payment_method\": \"credit card\", \"product_category\": \"electronics\", \"device\": \"mobile\"}"
```

PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" `
  -Body '{"transaction_id":"t-1","amount":1500.0,"quantity":1,"account_age_days":10}'
```

Response:

```json
{"model_version": "1.0.0", "decision_rule": "cost_optimal",
 "predictions": [{"transaction_id": "t-1", "fraud_probability": 0.89, "flag_for_review": true,
                  "threshold": 0.024988, "source": "model", "warnings": []}]}
```

Error codes: `422` failed validation (with the field and reason), `400` invalid JSON, `415` wrong
content type, `413` body too large, `404`/`405` wrong endpoint or method. If the model file
cannot be loaded or scoring fails, `/predict` still answers using the fallback rule
(`"source": "fallback"`) and `/health` reports `"status": "degraded"`. Every `/predict` call is
logged to `logs/requests.jsonl` (status, latency, rows, source).

## Batch scoring

```bash
python -m serving.predict_batch --input data/processed/test.csv --output reports/test_scored.csv
```

It also accepts a CSV with the original Kaggle headers. The output has `transaction_id`,
`fraud_probability`, `flag_for_review` and `source`.

## Benchmark

With the API running in another terminal:

```bash
python -m serving.benchmark --n 1000                    # one transaction per request
python -m serving.benchmark --n 1000 --concurrency 4    # 4 parallel clients
python -m serving.benchmark --n 200 --batch-size 100    # 100 transactions per request
python -m serving.benchmark --offline                   # in-process batch throughput
```

The results go to `reports/benchmark.json`. The payloads are real rows from the held-out test split.

## Drift check on new data

```bash
python -m monitoring.drift --input new_transactions.csv   # exits with code 2 if any ALERT
```

Thresholds: PSI 0.10 or more is WARN, PSI 0.25 or more (or a KS statistic of 0.10 or more) is
ALERT, and an unseen category is also an ALERT. See Section 5 of the report for the full
monitoring plan.

## Notes

- `transaction_hour` is left out of every model on purpose. In this data, the hour column
  disagrees with the hour in the date only for fraud rows (a generation artefact).
  `reports/leakage_audit.json` records the check.
- The cost model assumes $5 per manual review and that a missed fraud loses the full order
  value. Change `REVIEW_COST` in `src/config.py` and retrain to move the threshold.
- The Flask built-in server is fine for this benchmark. For a real deployment I would put the
  same app behind a WSGI server such as gunicorn (Linux) or waitress (Windows).
