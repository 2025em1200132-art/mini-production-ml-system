"""Splits the in-process time of one single-transaction prediction into its stages
(validation, DataFrame build, warning checks, model pipeline), to see where latency goes.

Run:  python scripts/latency_breakdown.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import REPORT_DIR  # noqa: E402
from serving.benchmark import payloads  # noqa: E402
from serving.predictor import Predictor  # noqa: E402
from serving.schemas import Transaction  # noqa: E402


def main(n=1000):
    p = Predictor()
    recs = payloads(n)
    stages = {"pydantic_validation": [], "dataframe_build": [], "warning_checks": [],
              "model_pipeline_predict_proba": [], "total_in_process": []}
    for r in recs[:20]:                                   # warm-up
        p.model.predict_proba(pd.DataFrame([Transaction.model_validate(r).model_dump()]))
    for r in recs:
        t0 = time.perf_counter(); rec = Transaction.model_validate(r).model_dump()
        t1 = time.perf_counter(); frame = pd.DataFrame.from_records([rec])
        t2 = time.perf_counter(); p._warnings(frame)
        t3 = time.perf_counter(); p.model.predict_proba(frame)
        t4 = time.perf_counter()
        for k, v in zip(stages, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]):
            stages[k].append(v * 1000)
    out = {k: {"p50_ms": round(float(np.percentile(v, 50)), 3), "p95_ms": round(float(np.percentile(v, 95)), 3)}
           for k, v in stages.items()}
    for k, v in out.items():
        print(f"{k:<30} p50 {v['p50_ms']:7.3f} ms   p95 {v['p95_ms']:7.3f} ms")
    with open(REPORT_DIR / "latency_breakdown.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
