"""Feature building. Everything learned from data is learned in fit(), so when the
builder sits inside a Pipeline it only ever sees training rows."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import CAT_COLS, NEW_ACCOUNT_DAYS

NUMERIC_INPUTS = ["amount", "quantity", "customer_age", "account_age_days"]


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Fixed rules that learn nothing from the data, so they are safe on any split."""
    frame = frame.copy()
    for col in NUMERIC_INPUTS:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "customer_age" in frame:
        bad_age = (frame["customer_age"] < 1) | (frame["customer_age"] > 100)
        frame.loc[bad_age, "customer_age"] = np.nan
    if "account_age_days" in frame:
        frame.loc[frame["account_age_days"] < 0, "account_age_days"] = np.nan
    for col in CAT_COLS:
        if col in frame:
            frame[col] = frame[col].astype("string").str.strip().str.lower()
    if {"shipping_address", "billing_address"} <= set(frame.columns):
        ship = frame["shipping_address"].astype("string").str.strip()
        bill = frame["billing_address"].astype("string").str.strip()
        mismatch = (ship != bill).astype("float")
        mismatch[ship.isna() | bill.isna()] = np.nan
        frame["address_mismatch"] = mismatch
    elif "address_mismatch" not in frame:
        frame["address_mismatch"] = np.nan
    return frame


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """groups:
      'raw' - cleaned original columns, median-imputed, one-hot categories (for the baseline)
      'sel' - the 4 selected features of the final model (missing values left as NaN,
              HistGradientBoosting handles them natively)
    """

    def __init__(self, groups=("sel",)):
        self.groups = groups

    def fit(self, X, y=None):
        X = clean(X)
        self.medians_ = {c: float(X[c].median()) for c in NUMERIC_INPUTS}
        self.medians_["address_mismatch"] = float(X["address_mismatch"].median())
        self.levels_ = {c: sorted(X[c].dropna().unique().tolist()) for c in CAT_COLS}
        # training ranges, used by the API to warn about out-of-range values
        self.ranges_ = {c: (float(X[c].min()), float(X[c].max())) for c in NUMERIC_INPUTS}
        return self

    def transform(self, X):
        X = clean(X)
        out = {}
        groups = set(self.groups)
        if "raw" in groups:
            for c in NUMERIC_INPUTS + ["address_mismatch"]:
                out[c] = X[c].fillna(self.medians_[c]).to_numpy(float)
            for c in CAT_COLS:
                values = X[c].to_numpy(dtype=object)
                for level in self.levels_[c]:
                    # an unseen category gets 0 in every column of its group
                    out[f"{c}={level}"] = (values == level).astype(float)
        if "sel" in groups:
            amount = X["amount"].to_numpy(float)
            quantity = X["quantity"].to_numpy(float)
            account = X["account_age_days"].to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                out["log_amount"] = np.log1p(np.clip(amount, 0, None))
                unit = np.where(quantity > 0, amount / quantity, np.nan)
                out["log_unit_price"] = np.log1p(np.clip(unit, 0, None))
            out["account_age_days"] = account
            out["is_new_account"] = np.where(np.isnan(account), np.nan,
                                             (account < NEW_ACCOUNT_DAYS).astype(float))
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        raise NotImplementedError
