"""Loads the artifacts once and scores validated records. Kept separate from the web layer
so the API, the batch CLI and the tests all use the same scoring code."""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_DIR, CAT_COLS, NEW_ACCOUNT_DAYS

log = logging.getLogger("predictor")


class Predictor:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR, rule: str | None = None):
        self.artifact_dir = Path(artifact_dir)
        with open(self.artifact_dir / "metadata.json") as f:
            self.meta = json.load(f)
        self.version = self.meta["model_version"]
        self.rule = rule or self.meta["thresholds"]["default_rule"]
        self.threshold = float(self.meta["thresholds"][self.rule])
        self.fallback_rates = self.meta["fallback_rates"]
        self.levels = {c: set(v) for c, v in self.meta["category_levels"].items()}
        self.ranges = self.meta["training_ranges"]
        self.model = None
        self.load_error = None
        try:
            self.model = joblib.load(self.artifact_dir / "model.joblib")
        except Exception as exc:          # keep serving with the fallback rule
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.error("model could not be loaded, serving fallback only: %s", self.load_error)

    @property
    def model_loaded(self):
        return self.model is not None

    def _warnings(self, frame: pd.DataFrame):
        out = [[] for _ in range(len(frame))]
        for c in CAT_COLS:
            values = frame[c].astype("string").str.strip().str.lower()
            for i, v in enumerate(values):
                if pd.isna(v):
                    out[i].append(f"{c} missing")
                elif v not in self.levels[c]:
                    out[i].append(f"{c} '{v}' not seen in training")
        for c in ["amount", "account_age_days", "customer_age"]:
            lo, hi = self.ranges[c]
            v = pd.to_numeric(frame[c], errors="coerce").to_numpy(float)
            for i in np.where(np.isnan(v))[0]:
                out[i].append(f"{c} missing")
            for i in np.where(v > hi)[0]:
                out[i].append(f"{c} {v[i]:g} above training range (max {hi:g})")
            for i in np.where(v < lo)[0]:
                out[i].append(f"{c} {v[i]:g} below training range (min {lo:g})")
        return out

    def fallback_scores(self, frame: pd.DataFrame) -> np.ndarray:
        """Rule from the 2 x 2 training grid: amount above 1000 and account younger than 30 days."""
        amount = pd.to_numeric(frame["amount"], errors="coerce").to_numpy(float)
        account = pd.to_numeric(frame["account_age_days"], errors="coerce").to_numpy(float)
        scores = np.empty(len(frame))
        for i, (a, d) in enumerate(zip(amount, account)):
            if np.isnan(a) or np.isnan(d):
                scores[i] = self.fallback_rates["prior"]
            else:
                scores[i] = self.fallback_rates[f"big={int(a > 1000)},new={int(d < NEW_ACCOUNT_DAYS)}"]
        return scores

    def predict_frame(self, frame: pd.DataFrame, with_warnings: bool = True):
        """Vectorised scoring. Returns (scores, source, warnings)."""
        warnings = self._warnings(frame) if with_warnings else None
        if self.model is not None:
            try:
                scores = self.model.predict_proba(frame)[:, 1]
                if not np.all(np.isfinite(scores)):
                    raise ValueError("model returned non-finite scores")
                return scores, "model", warnings
            except Exception as exc:
                log.exception("model scoring failed, using fallback: %s", exc)
        return self.fallback_scores(frame), "fallback", warnings

    def predict_records(self, records: list[dict]):
        frame = pd.DataFrame.from_records(records)
        scores, source, warnings = self.predict_frame(frame)
        return [{"transaction_id": r["transaction_id"],
                 "fraud_probability": round(float(s), 6),
                 "flag_for_review": bool(s >= self.threshold),
                 "threshold": round(self.threshold, 6),
                 "source": source,
                 "warnings": w} for r, s, w in zip(records, scores, warnings)]
