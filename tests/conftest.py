"""Test fixtures. The tests train a small model on fake data in a temporary folder, so they
run without the Kaggle file and without touching the real artifacts."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_fake_data import make  # noqa: E402
from src import config as C  # noqa: E402
from src.data_pipeline import split  # noqa: E402
from src.train import fallback_table, make_final  # noqa: E402
from monitoring.drift import build_reference_profile  # noqa: E402


@pytest.fixture(scope="session")
def fake_splits():
    df = make(6000, seed=1).rename(columns=C.RAW_COLUMNS)
    import pandas as pd
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df["hour_mismatch"] = (df["transaction_date"].dt.hour != df["transaction_hour"]).astype(int)
    return split(df)


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory, fake_splits):
    train, val, _ = fake_splits
    out = tmp_path_factory.mktemp("artifacts")
    model = make_final().fit(train, train[C.TARGET])
    joblib.dump(model, out / "model.joblib")
    builder = model.named_steps["features"]
    meta = {"model_version": "test", "category_levels": builder.levels_, "training_ranges": builder.ranges_,
            "thresholds": {"cost_optimal": 0.05, "best_f1": 0.2, "top_5_percent": 0.3,
                           "default_rule": "cost_optimal"},
            "fallback_rates": fallback_table(train)}
    (out / "metadata.json").write_text(json.dumps(meta))
    profile = build_reference_profile(train, model.predict_proba(train)[:, 1])
    (out / "reference_profile.json").write_text(json.dumps(profile))
    return out


@pytest.fixture()
def client(artifact_dir):
    from serving.app import create_app
    return create_app(artifact_dir=artifact_dir, request_log=False).test_client()


@pytest.fixture()
def tx():
    return {"transaction_id": "t-1", "amount": 120.0, "quantity": 1, "account_age_days": 300,
            "customer_age": 40, "payment_method": "credit card", "product_category": "electronics",
            "device": "mobile", "transaction_date": "2024-02-01T12:00:00",
            "shipping_address": "1 A St", "billing_address": "1 A St"}


@pytest.fixture()
def rng():
    return np.random.RandomState(0)
