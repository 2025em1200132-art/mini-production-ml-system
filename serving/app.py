"""Online scoring service.

Run:  python -m serving.app                       (http://127.0.0.1:8000)
      python -m serving.app --port 8000 --rule best_f1

Endpoints
  GET  /health    liveness + whether the model artifact is loaded
  GET  /metrics   request counters and recent latency percentiles (for monitoring)
  POST /predict   one transaction object, or {"transactions": [...]} with up to 1000
"""
import argparse
import json
import logging
import time
from collections import deque

import numpy as np
from flask import Flask, g, jsonify, request
from pydantic import ValidationError

from src.config import ARTIFACT_DIR, LOG_DIR
from serving.predictor import Predictor
from serving.schemas import MAX_BATCH, BatchRequest, Transaction

MAX_BODY_BYTES = 1_000_000


def create_app(artifact_dir=ARTIFACT_DIR, rule=None, request_log=True):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    app.json.sort_keys = False
    predictor = Predictor(artifact_dir, rule)
    stats = {"started": time.time(), "requests": 0, "predictions": 0, "status": {},
             "fallback_predictions": 0, "latency_ms": deque(maxlen=5000)}

    log = logging.getLogger("api")
    req_log = None
    if request_log:
        LOG_DIR.mkdir(exist_ok=True)
        req_log = logging.getLogger("api.requests")
        req_log.propagate = False
        if not req_log.handlers:
            handler = logging.FileHandler(LOG_DIR / "requests.jsonl")
            handler.setFormatter(logging.Formatter("%(message)s"))
            req_log.addHandler(handler)
        req_log.setLevel(logging.INFO)

    def error(status, message, detail=None):
        return jsonify({"error": message, "detail": detail}), status

    @app.before_request
    def start_timer():
        g.t0 = time.perf_counter()
        g.n_pred = 0
        g.source = None

    @app.after_request
    def record(response):
        ms = (time.perf_counter() - g.t0) * 1000
        response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
        response.headers["X-Model-Version"] = predictor.version
        if request.path == "/predict":
            stats["requests"] += 1
            stats["status"][str(response.status_code)] = stats["status"].get(str(response.status_code), 0) + 1
            stats["latency_ms"].append(ms)
            if req_log:
                req_log.info(json.dumps({"ts": round(time.time(), 3), "path": request.path,
                                         "status": response.status_code, "latency_ms": round(ms, 2),
                                         "n": g.n_pred, "source": g.source}))
        return response

    @app.get("/health")
    def health():
        body = {"status": "ok" if predictor.model_loaded else "degraded",
                "model_loaded": predictor.model_loaded, "model_version": predictor.version,
                "decision_rule": predictor.rule, "threshold": predictor.threshold,
                "uptime_s": round(time.time() - stats["started"], 1)}
        if predictor.load_error:
            body["load_error"] = predictor.load_error
        return jsonify(body), 200

    @app.get("/metrics")
    def metrics():
        lat = np.array(stats["latency_ms"]) if stats["latency_ms"] else np.array([np.nan])
        return jsonify({"requests": stats["requests"], "predictions": stats["predictions"],
                        "fallback_predictions": stats["fallback_predictions"],
                        "responses_by_status": stats["status"],
                        "latency_ms_last_5000": {p: round(float(np.nanpercentile(lat, q)), 2)
                                                 for p, q in [("p50", 50), ("p95", 95), ("p99", 99)]}})

    @app.post("/predict")
    def predict():
        if not request.is_json:
            return error(415, "Content-Type must be application/json")
        body = request.get_json(silent=True)
        if body is None:
            return error(400, "request body is not valid JSON")
        try:
            if isinstance(body, dict) and "transactions" in body:
                records = BatchRequest.model_validate(body).transactions
            elif isinstance(body, dict):
                records = [Transaction.model_validate(body)]
            else:
                return error(422, "body must be a transaction object or {'transactions': [...]}")
        except ValidationError as exc:
            detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                      for e in exc.errors(include_url=False, include_input=False)]
            return error(422, "validation failed", detail)

        try:
            preds = predictor.predict_records([r.model_dump() for r in records])
        except Exception as exc:     # the predictor already falls back; this is a last resort
            log.exception("unexpected scoring error")
            return error(500, "scoring failed", type(exc).__name__)

        g.n_pred = len(preds)
        g.source = preds[0]["source"]
        stats["predictions"] += len(preds)
        if g.source == "fallback":
            stats["fallback_predictions"] += len(preds)
        return jsonify({"model_version": predictor.version, "decision_rule": predictor.rule,
                        "predictions": preds}), 200

    @app.errorhandler(413)
    def too_large(_):
        return error(413, f"request body over {MAX_BODY_BYTES} bytes; send at most {MAX_BATCH} transactions")

    @app.errorhandler(404)
    def not_found(_):
        return error(404, "unknown endpoint; use GET /health, GET /metrics or POST /predict")

    @app.errorhandler(405)
    def wrong_method(_):
        return error(405, "method not allowed for this endpoint")

    app.predictor = predictor
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--rule", default=None, choices=["cost_optimal", "best_f1", "top_5_percent"])
    a = ap.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)   # request lines go to logs/requests.jsonl
    create_app(rule=a.rule).run(host=a.host, port=a.port, threaded=True)
