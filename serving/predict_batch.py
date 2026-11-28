"""Batch scoring CLI: scores a CSV of unseen transactions in chunks and writes
transaction_id, fraud_probability, flag_for_review, source.

Run:  python -m serving.predict_batch --input data/processed/test.csv --output reports/test_scored.csv
"""
import argparse
import logging
import time

import pandas as pd

from src.config import RAW_COLUMNS
from serving.predictor import Predictor

log = logging.getLogger("predict_batch")


def run(input_path, output_path, chunksize=100_000, rule=None):
    predictor = Predictor(rule=rule)
    log.info("model %s loaded=%s, rule %s (threshold %.4f)", predictor.version,
             predictor.model_loaded, predictor.rule, predictor.threshold)
    total, t_score, first = 0, 0.0, True
    t_start = time.perf_counter()
    for chunk in pd.read_csv(input_path, chunksize=chunksize):
        chunk = chunk.rename(columns=RAW_COLUMNS)          # accepts raw Kaggle headers too
        if "transaction_id" not in chunk:
            raise ValueError("input needs a transaction_id (or 'Transaction ID') column")
        t0 = time.perf_counter()
        scores, source, _ = predictor.predict_frame(chunk, with_warnings=False)
        t_score += time.perf_counter() - t0
        out = pd.DataFrame({"transaction_id": chunk["transaction_id"],
                            "fraud_probability": scores.round(6),
                            "flag_for_review": scores >= predictor.threshold,
                            "source": source})
        out.to_csv(output_path, mode="w" if first else "a", header=first, index=False)
        first = False
        total += len(chunk)
        log.info("scored %s rows (source=%s)", f"{total:,}", source)
    wall = time.perf_counter() - t_start
    stats = {"rows": total, "wall_seconds": round(wall, 2), "scoring_seconds": round(t_score, 2),
             "records_per_second_end_to_end": round(total / wall), "records_per_second_scoring": round(total / t_score)}
    log.info("done: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunksize", type=int, default=100_000)
    ap.add_argument("--rule", default=None, choices=["cost_optimal", "best_f1", "top_5_percent"])
    a = ap.parse_args()
    run(a.input, a.output, a.chunksize, a.rule)
