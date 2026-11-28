"""Fit the baseline and the final model, choose the operating threshold on the validation
split, and export every artifact the serving and monitoring code needs.

Run:  python -m src.train
"""
import hashlib
import json
import logging
import platform
import time
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.data_pipeline import load_split
from src.evaluate import cost_optimal_threshold, best_f1_threshold, ranking_metrics
from src.features import FeatureBuilder, clean
from monitoring.drift import build_reference_profile

log = logging.getLogger("train")


def make_baseline():
    """Interpretable baseline: class-weighted logistic regression on the cleaned raw columns."""
    return Pipeline([("features", FeatureBuilder(("raw",))), ("scale", StandardScaler()),
                     ("model", LogisticRegression(class_weight="balanced", max_iter=300))])


def make_final():
    """Tuned HistGradientBoosting on the 4 selected features. No class weights: the model
    ranks well without them and its scores stay calibrated, so the imbalance is handled
    through the threshold chosen from the cost model instead of resampling."""
    return Pipeline([("features", FeatureBuilder(("sel",))),
                     ("model", HistGradientBoostingClassifier(early_stopping=True,
                                                              random_state=C.RANDOM_STATE,
                                                              **C.HGB_PARAMS))])


def fallback_table(train: pd.DataFrame) -> dict:
    """Fraud rate in a 2 x 2 grid (amount > 1000, account < 30 days), learned on training rows.
    Used by the API if the model cannot score a request."""
    t = clean(train)
    big = t["amount"] > 1000
    new = t["account_age_days"] < C.NEW_ACCOUNT_DAYS
    table = {}
    for b in (0, 1):
        for n in (0, 1):
            cell = t.loc[(big == bool(b)) & (new == bool(n)), C.TARGET]
            table[f"big={b},new={n}"] = round(float(cell.mean()), 4) if len(cell) else float(t[C.TARGET].mean())
    table["prior"] = round(float(t[C.TARGET].mean()), 4)
    return table


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def run():
    start = time.time()
    train, val = load_split("train"), load_split("val")
    y_train, y_val = train[C.TARGET].to_numpy(), val[C.TARGET].to_numpy()
    log.info("train %s rows, validation %s rows", len(train), len(val))

    models = {"dummy_prior": DummyClassifier(strategy="prior"),
              "baseline_logreg_raw": make_baseline(),
              "final_hgb_selected": make_final()}
    val_scores, fit_seconds, val_metrics = {}, {}, {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(train, y_train)
        fit_seconds[name] = round(time.time() - t0, 1)
        score = model.predict_proba(val)[:, 1]
        if name == "dummy_prior":   # tiny noise so the ranking metrics are defined
            score = score + np.random.RandomState(C.RANDOM_STATE).uniform(0, 1e-9, len(score))
        val_scores[name] = score
        val_metrics[name] = ranking_metrics(y_val, score)
        log.info("%-22s fit %5.1fs  validation %s", name, fit_seconds[name], val_metrics[name])

    # operating thresholds, chosen on validation only
    final_val = val_scores["final_hgb_selected"]
    amount_val = clean(val)["amount"].to_numpy()
    thr_cost, cost_info = cost_optimal_threshold(y_val, final_val, amount_val, C.REVIEW_COST)
    thr_f1 = best_f1_threshold(y_val, final_val)
    thr_budget = float(np.quantile(final_val, 1 - C.REVIEW_BUDGET))

    C.ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(models["final_hgb_selected"], C.ARTIFACT_DIR / "model.joblib")
    joblib.dump(models["baseline_logreg_raw"], C.ARTIFACT_DIR / "baseline.joblib")

    builder = models["final_hgb_selected"].named_steps["features"]
    metadata = {
        "model_version": C.MODEL_VERSION,
        "model": "HistGradientBoostingClassifier on " + ", ".join(C.SELECTED_FEATURES),
        "hyperparameters": C.HGB_PARAMS,
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_rows": int(len(train)),
        "training_fraud_rate": round(float(y_train.mean()), 5),
        "data_file_sha256_16": file_hash(C.RAW_CSV) if C.RAW_CSV.exists() else None,
        "input_columns": C.INPUT_COLUMNS,
        "features": C.SELECTED_FEATURES,
        "category_levels": builder.levels_,
        "training_ranges": builder.ranges_,
        "thresholds": {
            "cost_optimal": round(float(thr_cost), 6),
            "best_f1": round(float(thr_f1), 6),
            "top_5_percent": round(thr_budget, 6),
            "default_rule": "cost_optimal",
            "review_cost_assumed": C.REVIEW_COST,
        },
        "cost_model_validation": cost_info,
        "validation_metrics": val_metrics,
        "fit_seconds": fit_seconds,
        "fallback_rates": fallback_table(train),
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ["scikit-learn", "pandas", "numpy", "joblib"]}},
    }
    with open(C.ARTIFACT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    profile = build_reference_profile(train, models["final_hgb_selected"].predict_proba(train)[:, 1])
    with open(C.ARTIFACT_DIR / "reference_profile.json", "w") as f:
        json.dump(profile, f, indent=2)

    np.save(C.ARTIFACT_DIR / "val_scores_final.npy", final_val)
    log.info("thresholds: cost-optimal %.4f, best-F1 %.4f, top-5%% %.4f", thr_cost, thr_f1, thr_budget)
    log.info("artifacts written to %s in %.1f s", C.ARTIFACT_DIR, time.time() - start)
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
