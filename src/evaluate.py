"""Metrics, the cost model, and the one-time evaluation on the held-out test split.

Run:  python -m src.evaluate            (after src.train)
"""
import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score)

from src import config as C

log = logging.getLogger("evaluate")


def ranking_metrics(y, score, budget=C.REVIEW_BUDGET):
    y = np.asarray(y)
    k = int(budget * len(y))
    top = np.argsort(-score)[:k]
    return {"average_precision": round(float(average_precision_score(y, score)), 4),
            "roc_auc": round(float(roc_auc_score(y, score)), 4),
            "precision_top5pct": round(float(y[top].mean()), 4),
            "recall_top5pct": round(float(y[top].sum() / y.sum()), 4)}


def point_metrics(y, score, threshold, amount, review_cost=C.REVIEW_COST):
    flag = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"threshold": round(float(threshold), 6), "flagged": int(tp + fp),
            "flagged_percent": round(100 * (tp + fp) / len(y), 2),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": round(float(prec), 4), "recall": round(float(rec), 4),
            "f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 4),
            "total_cost": round(float(review_cost * (tp + fp) + amount[(~flag) & (y == 1)].sum()))}


def cost_optimal_threshold(y, score, amount, review_cost):
    """Cost of reviewing the top k = review_cost * k + value of the frauds not reviewed."""
    order = np.argsort(-score)
    caught = np.cumsum(y[order] * amount[order])
    k = np.arange(1, len(score) + 1)
    total_fraud_value = float(amount[y == 1].sum())
    cost = review_cost * k + (total_fraud_value - caught)
    j = int(cost.argmin())
    info = {"review_cost": review_cost, "cost_review_nothing": round(total_fraud_value),
            "cost_review_everything": round(review_cost * len(y)),
            "cost_at_optimum": round(float(cost[j])), "flagged_at_optimum": j + 1,
            "saving_vs_no_review_percent": round(100 * (1 - cost[j] / total_fraud_value), 1)}
    return float(score[order][j]), info


def best_f1_threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(f1.argmax())])


def bootstrap_ci(y, score, n=200, seed=C.RANDOM_STATE):
    rng = np.random.RandomState(seed)
    rows = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        rows.append([average_precision_score(y[i], score[i]), roc_auc_score(y[i], score[i])])
    rows = np.array(rows)
    return {"average_precision_95ci": [round(float(np.percentile(rows[:, 0], 2.5)), 4),
                                       round(float(np.percentile(rows[:, 0], 97.5)), 4)],
            "roc_auc_95ci": [round(float(np.percentile(rows[:, 1], 2.5)), 4),
                             round(float(np.percentile(rows[:, 1], 97.5)), 4)]}


def chronological_check(train, val):
    """Refit the final model on the earlier 70% of train+validation and score the later 30%
    (test split not involved). Shows whether a random split overstates performance."""
    from src.train import make_final
    tv = pd.concat([train, val], ignore_index=True)
    cut = tv["transaction_date"].quantile(0.70)
    early, late = tv[tv["transaction_date"] < cut], tv[tv["transaction_date"] >= cut]
    model = make_final().fit(early, early[C.TARGET])
    out = ranking_metrics(late[C.TARGET].to_numpy(), model.predict_proba(late)[:, 1])
    out.update({"cutoff": str(cut), "early_rows": len(early), "late_rows": len(late)})
    return out


def plots(y, curves, cal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for label, s in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        axes[0].plot(r, p, label=f"{label} (AP {average_precision_score(y, s):.3f})")
    axes[0].axhline(y.mean(), color="grey", ls="--", label="no skill")
    axes[0].set_xlabel("recall"); axes[0].set_ylabel("precision")
    axes[0].set_title("Precision-recall, test split"); axes[0].legend(fontsize=7)
    axes[1].plot(cal["mean_predicted"], cal["actual"], marker="o")
    lim = max(cal["mean_predicted"].max(), cal["actual"].max()) * 1.05
    axes[1].plot([0, lim], [0, lim], color="grey", ls="--")
    axes[1].set_xlabel("mean predicted probability"); axes[1].set_ylabel("actual fraud rate")
    axes[1].set_title("Calibration by score decile, test split")
    plt.tight_layout()
    plt.savefig(C.FIGURE_DIR / "test_pr_calibration.png", dpi=150)
    plt.close()


def run(chrono=True):
    from src.data_pipeline import load_split
    from src.features import clean
    meta = json.load(open(C.ARTIFACT_DIR / "metadata.json"))
    model = joblib.load(C.ARTIFACT_DIR / "model.joblib")
    baseline = joblib.load(C.ARTIFACT_DIR / "baseline.joblib")
    test = load_split("test")
    y = test[C.TARGET].to_numpy()
    amount = clean(test)["amount"].to_numpy()

    s_final = model.predict_proba(test)[:, 1]
    s_base = baseline.predict_proba(test)[:, 1]
    results = {"test_rows": len(test), "test_fraud": int(y.sum()),
               "final": ranking_metrics(y, s_final), "baseline": ranking_metrics(y, s_base),
               "no_skill_ap": round(float(y.mean()), 4)}
    results["final"].update(bootstrap_ci(y, s_final))
    results["final"]["brier"] = round(float(brier_score_loss(y, s_final)), 4)
    results["final"]["brier_prior"] = round(float(brier_score_loss(y, np.full(len(y), y.mean()))), 4)

    thr = meta["thresholds"]
    results["operating_points"] = {
        "cost_optimal (threshold from validation)": point_metrics(y, s_final, thr["cost_optimal"], amount),
        "best_f1 (threshold from validation)": point_metrics(y, s_final, thr["best_f1"], amount),
        "top_5_percent (threshold from validation)": point_metrics(y, s_final, thr["top_5_percent"], amount),
        "baseline at 0.5": point_metrics(y, s_base, 0.5, amount),
    }
    results["cost_review_nothing"] = round(float(amount[y == 1].sum()))

    # sensitivity of the cost-optimal rule to the assumed review cost (test split, for reporting)
    results["review_cost_sensitivity"] = []
    for rc in [1, 2, 5, 10, 20, 50]:
        t_rc, info = cost_optimal_threshold(y, s_final, amount, rc)
        pm = point_metrics(y, s_final, t_rc, amount, rc)
        results["review_cost_sensitivity"].append(
            {"review_cost": rc, "flagged_percent": pm["flagged_percent"], "precision": pm["precision"],
             "recall": pm["recall"], "saving_vs_no_review_percent": info["saving_vs_no_review_percent"]})

    dec = pd.qcut(pd.Series(s_final).rank(method="first"), 10, labels=False)
    cal = pd.DataFrame({"mean_predicted": pd.Series(s_final).groupby(dec).mean(),
                        "actual": pd.Series(y).groupby(dec).mean()})
    results["calibration_deciles"] = cal.round(4).to_dict(orient="list")
    plots(y, {"final HGB": s_final, "baseline LR": s_base}, cal)

    if chrono:
        results["chronological_check"] = chronological_check(load_split("train"), load_split("val"))

    C.REPORT_DIR.mkdir(exist_ok=True)
    with open(C.REPORT_DIR / "test_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    log.info("test final %s", results["final"])
    log.info("test baseline %s", results["baseline"])
    return results


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-chrono", action="store_true", help="skip the chronological refit")
    run(chrono=not ap.parse_args().no_chrono)
