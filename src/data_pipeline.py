"""Ingestion, cleaning, leak-free split and leakage audit.

Run:  python -m src.data_pipeline            (uses data/Fraudulent_E-Commerce_Transaction_Data.csv)
      python -m src.data_pipeline --nrows 200000
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (EXCLUDED_COLUMNS, PROCESSED_DIR, RANDOM_STATE, RAW_COLUMNS, RAW_CSV,
                        REPORT_DIR, TARGET)

log = logging.getLogger("data_pipeline")


def load_raw(path=RAW_CSV, nrows=None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the CSV from "
            "https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions "
            "and put it in the data/ folder.")
    df = pd.read_csv(path, nrows=nrows)
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing expected columns: {sorted(missing)}")
    df = df.rename(columns=RAW_COLUMNS)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    # kept only for the audit: the hour inside the date vs the separate hour column
    df["hour_mismatch"] = (df["transaction_date"].dt.hour != df["transaction_hour"]).astype(int)
    log.info("loaded %s rows x %s columns from %s", len(df), df.shape[1], path.name)
    return df


def split(df: pd.DataFrame):
    """60/20/20 split, stratified on the target. A random split is fine here because every
    customer appears once and the weekly fraud rate is flat (checked in the Apex-2 notebook);
    a chronological check is reported separately in evaluate.py."""
    idx = np.arange(len(df))
    y = df[TARGET].to_numpy()
    trainval, test = train_test_split(idx, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    train, val = train_test_split(trainval, test_size=0.25, stratify=y[trainval],
                                  random_state=RANDOM_STATE)
    return (df.iloc[train].reset_index(drop=True), df.iloc[val].reset_index(drop=True),
            df.iloc[test].reset_index(drop=True))


def leakage_audit(df, train, val, test) -> dict:
    """Checks that can be run automatically before training."""
    ids = [set(part["transaction_id"]) for part in (train, val, test)]
    customers = [set(part["customer_id"]) for part in (train, val, test)]
    hm = train["hour_mismatch"] == 1
    audit = {
        "rows": {"all": len(df), "train": len(train), "validation": len(val), "test": len(test)},
        "fraud_rate_percent": {name: round(float(part[TARGET].mean() * 100), 3)
                               for name, part in [("train", train), ("validation", val), ("test", test)]},
        "duplicate_transaction_ids": int(df["transaction_id"].duplicated().sum()),
        "transaction_id_overlap_between_splits": len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2]),
        "customer_overlap_between_splits": len(customers[0] & customers[1]) + len(customers[0] & customers[2])
        + len(customers[1] & customers[2]),
        "hour_artefact": {
            "train_rows_with_mismatch": int(hm.sum()),
            "fraud_rate_when_mismatch_percent": round(float(train.loc[hm, TARGET].mean() * 100), 2) if hm.any() else None,
            "fraud_rate_otherwise_percent": round(float(train.loc[~hm, TARGET].mean() * 100), 2),
            "decision": "transaction_hour and hour_mismatch are excluded from every model input",
        },
        "excluded_columns": EXCLUDED_COLUMNS,
        "fit_scope": "imputation medians, category levels and value ranges are learned by "
                     "FeatureBuilder.fit() on the training split only",
        "date_range": [str(df["transaction_date"].min()), str(df["transaction_date"].max())],
    }
    return audit


def run(nrows=None, path=RAW_CSV):
    df = load_raw(path, nrows=nrows)
    train, val, test = split(df)
    audit = leakage_audit(df, train, val, test)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
    with open(REPORT_DIR / "leakage_audit.json", "w") as f:
        json.dump(audit, f, indent=2)
    log.info("split sizes: %s", audit["rows"])
    log.info("fraud rates (%%): %s", audit["fraud_rate_percent"])
    if audit["transaction_id_overlap_between_splits"] or audit["customer_overlap_between_splits"]:
        raise RuntimeError("leakage audit failed: rows or customers shared between splits")
    return train, val, test


def load_split(name):
    frame = pd.read_csv(PROCESSED_DIR / f"{name}.csv", parse_dates=["transaction_date"])
    return frame


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=None, help="read only the first N rows (quick test)")
    parser.add_argument("--csv", default=str(RAW_CSV), help="path to the raw Kaggle CSV")
    args = parser.parse_args()
    from pathlib import Path
    run(args.nrows, Path(args.csv))
