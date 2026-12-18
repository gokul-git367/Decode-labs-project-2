"""All report figures, built from the CSVs written by the other scripts (no model refits here)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

import config as C
from data import load_clean

COL = {"LogisticRegression": "#2b7a9b", "RandomForest": "#e8603c"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_imbalance():
    df, info = load_clean()
    n = df[C.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].bar(["Legitimate", "Fraud"], n.values, color=["#2b7a9b", "#e8603c"])
    ax[0].set_yscale("log"); ax[0].set_ylabel("transactions (log scale)")
    for i, v in enumerate(n.values):
        ax[0].text(i, v, f"{v:,}\n({100*v/n.sum():.2f}%)", ha="center", va="bottom")
    ax[0].set_ylim(top=n.max() * 8); ax[0].set_title("Class balance after de-duplication")
    acc = 100 * n[0] / n.sum()
    ax[1].bar(["Always predict\n'legitimate'"], [acc], color="#999", width=.4)
    ax[1].bar(["Fraud caught\n(recall)"], [0], color="#e8603c", width=.4)
    ax[1].set_ylim(0, 115); ax[1].text(0, acc + 2, f"accuracy {acc:.2f}%", ha="center")
    ax[1].text(1, 3, "recall 0 %", ha="center"); ax[1].set_title("Trap #1: the illusion of accuracy")
    save(fig, "01_class_imbalance.png")


def fig_curves(p):
    y = p["y_true"].values
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for m in COL:
        fpr, tpr, _ = roc_curve(y, p[m]); pr, rc, _ = precision_recall_curve(y, p[m])
        ax[0].plot(fpr, tpr, color=COL[m], label=f"{m} (AUC {roc_auc_score(y, p[m]):.3f})")
        ax[1].plot(rc, pr, color=COL[m], label=f"{m} (AP {average_precision_score(y, p[m]):.3f})")
    ax[0].plot([0, 1], [0, 1], "--", color="#aaa"); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    ax[1].axhline(y.mean(), ls="--", color="#aaa", label=f"no-skill ({y.mean():.4f})")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve (test set)")
    for a in ax: a.legend(loc="lower right" if a is ax[0] else "upper right", frameon=False)
    save(fig, "02_roc_pr_curves.png")


def fig_confusion(res):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, m in zip(ax, COL):
        r = res[res.model == f"{m} @tuned-thr"].iloc[0]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        ConfusionMatrixDisplay(cm, display_labels=["Legit", "Fraud"]).plot(ax=a, cmap="Blues", colorbar=False, values_format=",d")
        a.set_title(f"{m}\nthr={r.threshold:.2f}  P={r.precision:.2f}  R={r.recall:.2f}  F1={r.f1:.2f}", fontsize=10)
    save(fig, "03_confusion_matrices.png")


def fig_metrics(res):
    d = res[res.model.str.contains("@")].copy()
    d["lab"] = d.model.str.replace("@0.5", "\n@0.5").str.replace("@tuned-thr", "\n@tuned thr")
    mets = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    fig, ax = plt.subplots(figsize=(10, 4.2)); w = 0.16
    for i, m in enumerate(mets):
        b = ax.bar(np.arange(len(d)) + (i - 2) * w, d[m], w, label=m.replace("_", "-").upper() if "auc" in m else m.capitalize())
        ax.bar_label(b, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d.lab); ax.set_ylim(0, 1.12)
    ax.set_title("Test-set metrics (accuracy deliberately not shown)"); ax.legend(ncol=5, frameon=False, loc="upper center")
    save(fig, "04_metrics_comparison.png")


def fig_threshold(p):
    y = p["y_true"].values
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, m in zip(ax, COL):
        pr, rc, t = precision_recall_curve(y, p[m]); f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
        a.plot(t, pr[:-1], label="Precision"); a.plot(t, rc[:-1], label="Recall"); a.plot(t, f1, "--", color="k", label="F1")
        a.set(title=m, xlabel="decision threshold"); a.legend(frameon=False)
    ax[0].set_ylabel("score"); save(fig, "05_threshold_tradeoff.png")


def fig_ablation():
    f = C.DATA_DIR / "sampling_ablation.csv"
    if not f.exists(): return
    d = pd.read_csv(f)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharex=False)
    for a, m in zip(ax, COL):
        s = d[d.model == m].set_index("strategy")
        x = np.arange(len(s)); w = 0.27
        for i, (k, lab) in enumerate([("average_precision", "PR-AUC"), ("recall", "Recall"), ("precision", "Precision")]):
            a.bar(x + (i - 1) * w, s[k], w, label=lab)
        a.set_xticks(x); a.set_xticklabels([t.replace(" (duplicate)", "\n(duplicate)").replace("Sampler", "Samp.") for t in s.index], rotation=35, ha="right", fontsize=8)
        a.set_title(f"{m} - 5-fold CV on train"); a.set_ylim(0, 1.05); a.legend(frameon=False, fontsize=8)
    save(fig, "06_sampling_strategy_comparison.png")


def fig_leak():
    f = C.DATA_DIR / "leakage_demo.csv"
    if not f.exists(): return
    d = pd.read_csv(f)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, m in zip(ax, COL):
        s = d[d.model == m].set_index("setup")[["precision", "recall", "f1", "pr_auc"]]
        s.T.plot.bar(ax=a, color=["#b03a2e", "#2b7a9b"], rot=0); a.set_title(m); a.set_ylim(0, 1.18); a.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
        for c in a.containers: a.bar_label(c, fmt="%.2f", fontsize=7)
    ax[0].set_ylabel("score"); fig.suptitle("Trap #2: SMOTE before the split inflates the scores", y=1.02)
    save(fig, "07_leakage_demo.png")


def main():
    res = pd.read_csv(C.DATA_DIR / "test_results.csv"); p = pd.read_csv(C.DATA_DIR / "test_predictions.csv")
    fig_imbalance(); fig_curves(p); fig_confusion(res); fig_metrics(res); fig_threshold(p); fig_ablation(); fig_leak()


if __name__ == "__main__":
    main()
