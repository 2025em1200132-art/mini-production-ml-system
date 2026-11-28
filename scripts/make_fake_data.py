"""Writes a small fake CSV with the same columns as the Kaggle file. Only used for the
unit tests and for a quick smoke run when the real data is not available.

Run:  python scripts/make_fake_data.py --rows 50000 --out data/fake.csv
"""
import argparse
import uuid
from pathlib import Path

import numpy as np
import pandas as pd


def make(rows=50000, seed=0):
    rng = np.random.RandomState(seed)
    amount = np.round(np.exp(rng.normal(4.9, 0.9, rows)) + 10, 2)
    account = rng.randint(1, 366, rows)
    logit = -3.4 + 2.2 * (account < 30) + 2.8 * (amount > 1000) + 0.6 * (amount > 500)
    fraud = (rng.rand(rows) < 1 / (1 + np.exp(-logit))).astype(int)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.randint(0, 93 * 86400, rows), unit="s")
    hour = dates.hour.to_numpy().copy()
    artefact = (fraud == 1) & (rng.rand(rows) < 0.38)
    hour[artefact] = rng.randint(0, 6, artefact.sum())
    address = [f"{rng.randint(1, 999)} Main St" for _ in range(rows)]
    shipping = np.where(rng.rand(rows) < 0.1, "1 Other Rd", address)
    age = np.clip(rng.normal(35, 10, rows).round(), -5, 80).astype(int)
    return pd.DataFrame({
        "Transaction ID": [str(uuid.UUID(int=rng.randint(0, 2**31) * 2**64 + i)) for i in range(rows)],
        "Customer ID": [f"c-{i}" for i in range(rows)],
        "Transaction Amount": amount,
        "Transaction Date": dates.strftime("%Y-%m-%d %H:%M:%S"),
        "Payment Method": rng.choice(["credit card", "debit card", "PayPal", "bank transfer"], rows),
        "Product Category": rng.choice(["electronics", "clothing", "home & garden", "toys & games",
                                        "health & beauty"], rows),
        "Quantity": rng.randint(1, 6, rows),
        "Customer Age": age,
        "Customer Location": rng.choice(["Springfield", "Riverside", "Fairview"], rows),
        "Device Used": rng.choice(["desktop", "mobile", "tablet"], rows),
        "IP Address": [f"10.0.{i % 255}.{i % 250}" for i in range(rows)],
        "Shipping Address": shipping,
        "Billing Address": address,
        "Is Fraudulent": fraud,
        "Account Age Days": account,
        "Transaction Hour": hour,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=50000)
    ap.add_argument("--out", default="data/fake.csv")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    make(a.rows).to_csv(a.out, index=False)
    print("wrote", a.out)
