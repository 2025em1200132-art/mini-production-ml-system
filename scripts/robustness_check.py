"""Sends edge-case and malformed payloads through the API (in-process Flask test client) and
records the status code and response for each. Also checks the fallback path by pointing the
service at an artifact folder whose model file is broken.

Run:  python scripts/robustness_check.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ARTIFACT_DIR, REPORT_DIR  # noqa: E402
from serving.app import create_app  # noqa: E402

BASE = {"transaction_id": "r-1", "amount": 180.0, "quantity": 2, "account_age_days": 200,
        "customer_age": 34, "payment_method": "credit card", "product_category": "electronics",
        "device": "mobile", "transaction_date": "2024-03-10T14:05:00",
        "shipping_address": "12 High St", "billing_address": "12 High St"}

CASES = [
    ("valid ordinary transaction", BASE),
    ("valid high-risk (amount 1500, account 5 days)", {**BASE, "amount": 1500.0, "account_age_days": 5}),
    ("missing optional fields (account age, age, categories, date)",
     {"transaction_id": "r-2", "amount": 180.0, "quantity": 2}),
    ("unseen category values", {**BASE, "payment_method": "crypto wallet", "device": "smart tv"}),
    ("extreme amount (900,000)", {**BASE, "amount": 900000.0}),
    ("impossible customer age (-4)", {**BASE, "customer_age": -4}),
    ("amount as numeric string '180.5'", {**BASE, "amount": "180.5"}),
    ("negative amount", {**BASE, "amount": -10}),
    ("zero quantity", {**BASE, "quantity": 0}),
    ("amount over the 1,000,000 cap", {**BASE, "amount": 2_000_000}),
    ("amount is text 'abc'", {**BASE, "amount": "abc"}),
    ("missing required field amount", {k: v for k, v in BASE.items() if k != "amount"}),
    ("unknown extra field", {**BASE, "promo_code": "X1"}),
    ("bad date string", {**BASE, "transaction_date": "31/31/2024"}),
    ("empty batch", {"transactions": []}),
    ("batch of 1001", {"transactions": [BASE] * 1001}),
    ("JSON list instead of object", [BASE]),
]


def short(body):
    if "predictions" in body:
        p = body["predictions"][0]
        return {"fraud_probability": p["fraud_probability"], "flag": p["flag_for_review"],
                "source": p["source"], "warnings": p["warnings"]}
    detail = body.get("detail")
    if isinstance(detail, list):
        detail = [f"{'.'.join(map(str, d['loc']))}: {d['msg']}" for d in detail][:3]
    return {"error": body.get("error"), "detail": detail}


def main():
    out = []
    client = create_app(request_log=False).test_client()
    for name, payload in CASES:
        r = client.post("/predict", json=payload)
        out.append({"case": name, "status": r.status_code, "response": short(r.get_json())})
    r = client.post("/predict", data="{not json", content_type="application/json")
    out.append({"case": "body is not valid JSON", "status": r.status_code, "response": short(r.get_json())})
    r = client.post("/predict", data="amount=5", content_type="text/plain")
    out.append({"case": "wrong content type", "status": r.status_code, "response": short(r.get_json())})

    # fallback: copy the artifacts and corrupt the model file
    with tempfile.TemporaryDirectory() as tmp:
        for f in ARTIFACT_DIR.glob("*.json"):
            shutil.copy(f, tmp)
        Path(tmp, "model.joblib").write_bytes(b"corrupted")
        broken = create_app(artifact_dir=tmp, request_log=False).test_client()
        health = broken.get("/health").get_json()
        for name, payload in CASES[:2]:
            r = broken.post("/predict", json=payload)
            out.append({"case": f"FALLBACK (model file corrupted): {name}", "status": r.status_code,
                        "response": short(r.get_json())})
        out.append({"case": "FALLBACK /health", "status": 200,
                    "response": {"status": health["status"], "model_loaded": health["model_loaded"]}})

    for row in out:
        print(f"{row['status']}  {row['case']:<62} {row['response']}")
    REPORT_DIR.mkdir(exist_ok=True)
    with open(REPORT_DIR / "robustness.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
