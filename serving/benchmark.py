"""Latency and throughput profiling against the running API, using real rows from the
held-out test split as payloads.

Start the API first (python -m serving.app), then:
  python -m serving.benchmark --n 1000                       # single-record requests
  python -m serving.benchmark --n 1000 --concurrency 8       # parallel clients
  python -m serving.benchmark --n 200 --batch-size 100       # 100 transactions per request
  python -m serving.benchmark --offline                      # batch scoring throughput, no HTTP
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from src.config import INPUT_COLUMNS, PROCESSED_DIR, RANDOM_STATE, REPORT_DIR


def payloads(n_records, seed=RANDOM_STATE):
    test = pd.read_csv(PROCESSED_DIR / "test.csv", nrows=50_000)
    rows = test.sample(n=min(n_records, len(test)), replace=n_records > len(test), random_state=seed)
    rows = rows[INPUT_COLUMNS].copy()
    rows["transaction_date"] = pd.to_datetime(rows["transaction_date"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    rows = rows.astype(object).where(rows.notna(), None)
    return rows.to_dict(orient="records")


def summarise(lat_ms, wall, n_requests, n_records, errors, label):
    lat = np.asarray(lat_ms)
    return {"scenario": label, "requests": n_requests, "records": n_records, "errors": errors,
            "p50_ms": round(float(np.percentile(lat, 50)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "p99_ms": round(float(np.percentile(lat, 99)), 2), "mean_ms": round(float(lat.mean()), 2),
            "max_ms": round(float(lat.max()), 2), "requests_per_s": round(n_requests / wall, 1),
            "records_per_s": round(n_records / wall, 1)}


def run_http(url, n, concurrency, batch_size, warmup=20):
    records = payloads(n * batch_size)
    bodies = [records[0]] * warmup
    if batch_size == 1:
        bodies += records
    else:
        bodies += [{"transactions": records[i:i + batch_size]} for i in range(0, len(records), batch_size)]
    session = requests.Session()

    def one(body):
        t0 = time.perf_counter()
        r = session.post(f"{url}/predict", json=body, timeout=10)
        return (time.perf_counter() - t0) * 1000, r.status_code

    for body in bodies[:warmup]:          # warm-up requests are not counted
        one(body)
    timed = bodies[warmup:]
    t0 = time.perf_counter()
    if concurrency == 1:
        out = [one(b) for b in timed]
    else:
        with ThreadPoolExecutor(concurrency) as pool:
            out = list(pool.map(one, timed))
    wall = time.perf_counter() - t0
    lat = [o[0] for o in out]
    errors = sum(o[1] != 200 for o in out)
    label = f"HTTP, batch {batch_size}, concurrency {concurrency}"
    return summarise(lat, wall, len(timed), len(timed) * batch_size, errors, label), lat


def run_offline(sizes=(1, 100, 1000, 10_000, 100_000), repeats=20):
    from serving.predictor import Predictor
    predictor = Predictor()
    test = pd.read_csv(PROCESSED_DIR / "test.csv", nrows=max(sizes))
    rows = []
    for size in sizes:
        frame = test.iloc[:size]
        predictor.predict_frame(frame, with_warnings=False)       # warm-up
        reps = repeats if size <= 10_000 else 3
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            predictor.predict_frame(frame, with_warnings=False)
            times.append(time.perf_counter() - t0)
        med = float(np.median(times))
        rows.append({"batch_rows": size, "median_ms": round(med * 1000, 2),
                     "records_per_s": round(size / med)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=1000, help="number of timed requests")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=None, help="JSON file to append results to")
    a = ap.parse_args()
    REPORT_DIR.mkdir(exist_ok=True)
    out_path = a.out or REPORT_DIR / "benchmark.json"
    try:
        existing = json.load(open(out_path))
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {"http": [], "offline": []}
    if a.offline:
        rows = run_offline()
        for r in rows:
            print(r)
        existing["offline"] = rows
    else:
        requests.get(f"{a.url}/health", timeout=5).raise_for_status()
        result, lat = run_http(a.url, a.n, a.concurrency, a.batch_size)
        print(json.dumps(result, indent=2))
        existing["http"] = [r for r in existing["http"] if r["scenario"] != result["scenario"]] + [result]
        np.save(REPORT_DIR / f"latency_b{a.batch_size}_c{a.concurrency}.npy", np.asarray(lat))
    existing["machine_note"] = "fill in: CPU, RAM, OS, Python version of the machine that ran this"
    with open(out_path, "w") as f:
        json.dump(existing, f, indent=2)


if __name__ == "__main__":
    main()
