"""Leakage and feature tests."""
import numpy as np
import pandas as pd

from src import config as C
from src.data_pipeline import leakage_audit
from src.features import FeatureBuilder, clean


def test_split_is_disjoint_and_stratified(fake_splits):
    train, val, test = fake_splits
    audit = leakage_audit(pd.concat([train, val, test]), train, val, test)
    assert audit["transaction_id_overlap_between_splits"] == 0
    assert audit["customer_overlap_between_splits"] == 0
    rates = audit["fraud_rate_percent"]
    assert max(rates.values()) - min(rates.values()) < 0.5


def test_builder_learns_only_from_fit_data(fake_splits):
    train, val, _ = fake_splits
    builder = FeatureBuilder(("raw",)).fit(train)
    median_before = builder.medians_["customer_age"]
    # changing validation rows must not change anything learned
    shifted = val.copy()
    shifted["customer_age"] = 99
    builder.transform(shifted)
    assert builder.medians_["customer_age"] == median_before
    assert builder.medians_["customer_age"] == clean(train)["customer_age"].median()


def test_excluded_columns_never_reach_the_model(fake_splits):
    train, _, _ = fake_splits
    for groups in [("raw",), ("sel",)]:
        cols = FeatureBuilder(groups).fit(train).transform(train.head(5)).columns
        for excluded in C.EXCLUDED_COLUMNS:
            assert not any(excluded in c for c in cols)
    assert list(FeatureBuilder(("sel",)).fit(train).transform(train.head(5)).columns) == C.SELECTED_FEATURES


def test_unseen_category_gives_all_zero_one_hot(fake_splits):
    train, _, _ = fake_splits
    builder = FeatureBuilder(("raw",)).fit(train)
    row = train.head(1).copy()
    row["payment_method"] = "crypto wallet"
    out = builder.transform(row)
    pm_cols = [c for c in out.columns if c.startswith("payment_method=")]
    assert out[pm_cols].to_numpy().sum() == 0


def test_cleaning_rules():
    frame = pd.DataFrame({"amount": [10.0], "quantity": [2], "customer_age": [-3], "account_age_days": [-1],
                          "payment_method": [" PayPal "], "product_category": ["x"], "device": ["y"],
                          "shipping_address": ["a"], "billing_address": ["b"]})
    out = clean(frame)
    assert np.isnan(out.loc[0, "customer_age"]) and np.isnan(out.loc[0, "account_age_days"])
    assert out.loc[0, "payment_method"] == "paypal"
    assert out.loc[0, "address_mismatch"] == 1
