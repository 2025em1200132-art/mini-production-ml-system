"""Data drift checks: PSI and the two-sample KS test against a reference profile built from
the training split at training time.

Run:  python -m monitoring.drift --input data/processed/test.csv
      python -m monitoring.drift --simulate          (demo: test split with injected drift)
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import ARTIFACT_DIR, CAT_COLS, RANDOM_STATE, REPORT_DIR
from src.features import clean

log = logging.getLogger("drift")

NUMERIC = ["amount", "quantity", "customer_age", "account_age_days"]
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_ALERT_STAT = 0.10          # with 100k+ rows every p-value is tiny, so the statistic is used too
SAMPLE_SIZE = 20000
EPS = 1e-4


def _psi(ref_props, new_props):
    ref = np.clip(np.asarray(ref_props, float), EPS, None)
    new = np.clip(np.asarray(new_props, float), EPS, None)
    return float(np.sum((new - ref) * np.log(new / ref)))


def _bin_props(values, edges):
    values = values[~np.isnan(values)]
    idx = np.digitize(values, edges[1:-1], right=True)       # values outside the range go to the end bins
    return np.bincount(idx, minlength=len(edges) - 1) / max(len(values), 1)


def build_reference_profile(train: pd.DataFrame, train_scores: np.ndarray) -> dict:
    t = clean(train)
    rng = np.random.RandomState(RANDOM_STATE)
    profile = {"rows": int(len(t)), "numeric": {}, "categorical": {}}
    columns = {c: t[c].to_numpy(float) for c in NUMERIC}
    columns["model_score"] = np.asarray(train_scores, float)
    for c, v in columns.items():
        clean_v = v[~np.isnan(v)]
        edges = np.unique(np.quantile(clean_v, np.linspace(0, 1, 11)))
        sample = rng.choice(clean_v, size=min(SAMPLE_SIZE, len(clean_v)), replace=False)
        profile["numeric"][c] = {"edges": edges.round(6).tolist(),
                                 "props": _bin_props(v, edges).round(6).tolist(),
                                 "missing_rate": round(float(np.isnan(v).mean()), 6),
                                 "mean": round(float(clean_v.mean()), 4),
                                 "sample": sample.tolist()}
    for c in CAT_COLS:
        props = t[c].value_counts(normalize=True, dropna=False)
        profile["categorical"][c] = {str(k): round(float(p), 6) for k, p in props.items()}
    return profile


def status(psi, ks_stat=None):
    if psi >= PSI_ALERT or (ks_stat is not None and ks_stat >= KS_ALERT_STAT):
        return "ALERT"
    if psi >= PSI_WARN:
        return "WARN"
    return "OK"


def compare(profile: dict, frame: pd.DataFrame, scores=None) -> pd.DataFrame:
    t = clean(frame)
    rows = []
    columns = {c: t[c].to_numpy(float) for c in NUMERIC}
    if scores is not None:
        columns["model_score"] = np.asarray(scores, float)
    for c, v in columns.items():
        ref = profile["numeric"][c]
        edges = np.asarray(ref["edges"])
        psi = _psi(ref["props"], _bin_props(v, edges))
        ks = ks_2samp(np.asarray(ref["sample"]), v[~np.isnan(v)])
        rows.append({"feature": c, "type": "numeric", "psi": round(psi, 4),
                     "ks_stat": round(float(ks.statistic), 4), "ks_pvalue": float(f"{ks.pvalue:.3g}"),
                     "ref_mean": ref["mean"], "new_mean": round(float(np.nanmean(v)), 4),
                     "missing_rate": round(float(np.isnan(v).mean()), 4),
                     "status": status(psi, ks.statistic)})
    for c in CAT_COLS:
        ref = profile["categorical"][c]
        new = t[c].astype(str).value_counts(normalize=True)
        levels = sorted(set(ref) | set(new.index))
        psi = _psi([ref.get(k, 0) for k in levels], [new.get(k, 0) for k in levels])
        unseen = sorted(set(new.index) - set(ref))
        rows.append({"feature": c, "type": "categorical", "psi": round(psi, 4), "ks_stat": None,
                     "ks_pvalue": None, "ref_mean": None, "new_mean": None,
                     "missing_rate": round(float(t[c].isna().mean()), 4),
                     "status": status(psi) if not unseen else "ALERT",
                     "unseen_levels": ",".join(unseen)})
    return pd.DataFrame(rows)


def inject_drift(frame: pd.DataFrame, seed=RANDOM_STATE) -> pd.DataFrame:
    """Demo scenario: prices rise 30%, a promotion brings in many new accounts, and a new
    payment method appears."""
    rng = np.random.RandomState(seed)
    out = frame.copy()
    out["amount"] = out["amount"] * 1.3
    new = rng.rand(len(out)) < 0.25
    out.loc[new, "account_age_days"] = rng.randint(1, 30, new.sum())
    wallet = rng.rand(len(out)) < 0.15
    out.loc[wallet, "payment_method"] = "crypto wallet"
    return out


def main():
    import joblib
    from src.data_pipeline import load_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="CSV with the same columns as data/processed/test.csv")
    ap.add_argument("--simulate", action="store_true", help="run the no-drift and injected-drift demo on the test split")
    args = ap.parse_args()
    profile = json.load(open(ARTIFACT_DIR / "reference_profile.json"))
    model = joblib.load(ARTIFACT_DIR / "model.joblib")
    REPORT_DIR.mkdir(exist_ok=True)

    if args.simulate:
        test = load_split("test")
        out = {}
        for name, frame in [("test_split_as_is", test), ("test_split_with_injected_drift", inject_drift(test))]:
            table = compare(profile, frame, model.predict_proba(frame)[:, 1])
            print(f"\n== {name} ==")
            print(table.drop(columns=["ks_pvalue"]).to_string(index=False))
            out[name] = table.to_dict(orient="records")
        with open(REPORT_DIR / "drift_demo.json", "w") as f:
            json.dump(out, f, indent=2, default=str)
    else:
        frame = pd.read_csv(args.input)
        table = compare(profile, frame, model.predict_proba(frame)[:, 1])
        print(table.to_string(index=False))
        with open(REPORT_DIR / "drift_report.json", "w") as f:
            json.dump(table.to_dict(orient="records"), f, indent=2, default=str)
        if (table["status"] == "ALERT").any():
            raise SystemExit(2)     # non-zero exit so a scheduler can raise an alert


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
