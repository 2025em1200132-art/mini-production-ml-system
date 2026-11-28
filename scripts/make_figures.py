"""Builds the report figures from the JSON / npy outputs in reports/.

Run:  python scripts/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURE_DIR, REPORT_DIR  # noqa: E402

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
BLUE, GREY, ORANGE, RED, GREEN = "#2f6db5", "#6b7280", "#d97706", "#b91c1c", "#15803d"


def box(ax, x, y, w, h, title, lines=(), color=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8.6, weight="bold", color=color)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.55 - i * 0.27, line, ha="center", va="top", fontsize=6.9, color="#222")


def arrow(ax, a, b, text=None, color=GREY, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.2, ls=ls))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, ha="center", fontsize=6.5, color=color)


def architecture():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 15); ax.set_ylim(0, 8.2); ax.axis("off")
    ax.text(0.2, 8.0, "OFFLINE (training, run on demand)", fontsize=8, color=GREY, weight="bold")
    ax.text(0.2, 4.55, "ONLINE (serving) and MONITORING", fontsize=8, color=GREY, weight="bold")
    ax.plot([0.2, 14.8], [4.8, 4.8], color="#ddd", lw=1)
    box(ax, 0.2, 5.8, 2.6, 1.95, "Raw CSV", ["Kaggle, 1.47M rows", "16 columns", "5.01% fraud"], GREY)
    box(ax, 3.4, 5.8, 3.0, 1.95, "data_pipeline.py", ["rename + parse dates", "60/20/20 stratified split",
                                                     "leakage audit, drop IDs", "and hour artefact"])
    box(ax, 7.0, 5.8, 3.3, 1.95, "train.py", ["FeatureBuilder.fit on train", "baseline LR vs HGB",
                                             "threshold from validation", "cost model ($5 / review)"])
    box(ax, 10.9, 5.8, 3.9, 1.95, "artifacts/", ["model.joblib (whole pipeline)", "metadata.json: version,",
                                                "thresholds, levels, ranges", "reference_profile.json"], GREEN)
    arrow(ax, (2.8, 6.8), (3.4, 6.8)); arrow(ax, (6.4, 6.8), (7.0, 6.8)); arrow(ax, (10.3, 6.8), (10.9, 6.8))
    box(ax, 7.0, 5.0, 3.3, 0.55, "evaluate.py  (test split, used once)", [], GREY)
    box(ax, 0.2, 2.1, 2.1, 1.8, "Client", ["checkout system", "JSON over HTTP"], GREY)
    box(ax, 3.1, 0.9, 3.7, 3.0, "serving/app.py (Flask)", ["GET /health  GET /metrics", "POST /predict",
                                                         "1. Pydantic validation", "   -> 422 with field errors",
                                                         "2. Predictor scores rows", "3. response + latency log"])
    box(ax, 7.4, 2.3, 3.2, 1.6, "serving/predictor.py", ["loads artifacts once", "vectorised scoring",
                                                         "warnings for unseen / missing"])
    box(ax, 7.4, 0.9, 3.2, 1.0, "Fallback rule", ["amount > 1000 x account < 30 d"], ORANGE)
    box(ax, 11.2, 2.6, 2.7, 1.3, "predict_batch.py", ["CSV in -> CSV out", "chunked scoring"], BLUE)
    box(ax, 11.2, 0.1, 3.6, 1.8, "Monitoring", ["logs/requests.jsonl, /metrics", "drift.py: PSI + KS",
                                               "alert -> retrain review"], RED)
    arrow(ax, (2.3, 3.2), (3.1, 3.2), "request"); arrow(ax, (3.1, 2.6), (2.3, 2.6), "response")
    arrow(ax, (6.8, 3.1), (7.4, 3.1)); arrow(ax, (9.0, 2.3), (9.0, 1.9), None, ORANGE)
    ax.text(9.1, 2.05, "on error", fontsize=6.5, color=ORANGE)
    arrow(ax, (11.4, 5.8), (9.8, 3.9), None, GREEN, ls="--")
    ax.text(10.75, 4.35, "load at start", fontsize=6.5, color=GREEN)
    arrow(ax, (12.5, 5.8), (12.5, 3.9), None, GREEN, ls="--")
    arrow(ax, (14.4, 5.8), (14.4, 1.9), None, GREEN, ls="--")
    ax.text(14.3, 4.35, "drift\nreference", fontsize=6.5, color=GREEN, ha="right")
    arrow(ax, (6.8, 0.5), (11.2, 0.5), "request logs", RED)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "architecture.png", dpi=170)
    plt.close()


def latency():
    bench = json.load(open(REPORT_DIR / "benchmark.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for name, label, col in [("latency_b1_c1.npy", "1 txn / request, 1 client", BLUE),
                             ("latency_b1_c4.npy", "1 txn / request, 4 clients", ORANGE),
                             ("latency_b100_c1.npy", "100 txns / request, 1 client", GREEN)]:
        p = REPORT_DIR / name
        if p.exists():
            lat = np.load(p)
            axes[0].hist(lat, bins=60, range=(0, 100), alpha=0.55, label=label, color=col)
    axes[0].set_xlabel("client-side latency (ms)"); axes[0].set_ylabel("requests")
    axes[0].set_title("Latency distribution per request"); axes[0].legend(fontsize=7)
    off = bench["offline"]
    axes[1].plot([r["batch_rows"] for r in off], [r["records_per_s"] for r in off], marker="o", color=BLUE)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel("rows per scoring call"); axes[1].set_ylabel("records / second")
    axes[1].set_title("In-process scoring throughput")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "latency.png", dpi=160)
    plt.close()


def drift():
    demo = json.load(open(REPORT_DIR / "drift_demo.json"))
    feats = [r["feature"] for r in demo["test_split_as_is"]]
    a = [r["psi"] for r in demo["test_split_as_is"]]
    b = [r["psi"] for r in demo["test_split_with_injected_drift"]]
    x = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    ax.bar(x - 0.2, a, 0.4, label="held-out test split", color=BLUE)
    ax.bar(x + 0.2, b, 0.4, label="test split + injected drift", color=RED)
    ax.axhline(0.10, color=ORANGE, ls="--", lw=1); ax.text(len(feats) - 0.5, 0.115, "WARN 0.10", fontsize=7, color=ORANGE, ha="right")
    ax.axhline(0.25, color=RED, ls="--", lw=1); ax.text(len(feats) - 0.5, 0.265, "ALERT 0.25", fontsize=7, color=RED, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(feats, rotation=20, fontsize=7.5)
    ax.set_ylabel("PSI vs training"); ax.set_yscale("symlog", linthresh=0.05); ax.legend(fontsize=7)
    ax.text(1.5, 0.02, "held-out test split: every PSI <= 0.0001 (bars too small to see)", fontsize=7, color=BLUE)
    ax.set_title("Population Stability Index by feature")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "drift.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    architecture()
    latency()
    drift()
    print("figures written to", FIGURE_DIR)
