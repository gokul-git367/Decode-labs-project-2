"""Stratified split -> GridSearchCV over (SMOTE + model) pipelines -> one-shot evaluation on the untouched test set."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

import config as C
from data import get_split
from pipelines import LR_GRID, RF_GRID, build_lr, build_rf


def metrics_at(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"threshold": round(float(thr), 4), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def best_f1_threshold(y_true, proba):
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def main():
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, X_te, y_tr, y_te, info = get_split()
    print("DATA", info, "| train", X_tr.shape, "fraud", int(y_tr.sum()), "| test", X_te.shape, "fraud", int(y_te.sum()), flush=True)

    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    models = {
        "LogisticRegression": (build_lr(), LR_GRID, 5),            # (pipeline, grid, grid n_jobs)
        "RandomForest": (build_rf(), RF_GRID, 1),                  # RF already parallel inside
    }
    rows, test_proba, best = [], {"y_true": y_te.values}, {"data": info}

    # Baseline that exposes the accuracy trap: always predict "legitimate".
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    d_pred = dummy.predict(X_te)
    rows.append({"model": "Dummy (always legit)", "threshold": "n/a", "accuracy": accuracy_score(y_te, d_pred),
                 "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.5,
                 "pr_auc": float(y_te.mean()), "TN": int((y_te == 0).sum()), "FP": 0, "FN": int(y_te.sum()), "TP": 0})

    for name, (pipe, grid, gs_jobs) in models.items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring=C.SCORING, refit=C.REFIT_METRIC, cv=cv,
                          n_jobs=gs_jobs, verbose=1, return_train_score=False)
        gs.fit(X_tr, y_tr)
        print(f"[{name}] tuned in {time.time()-t0:.0f}s best={gs.best_params_} cv_{C.REFIT_METRIC}={gs.best_score_:.4f}", flush=True)
        pd.DataFrame(gs.cv_results_).drop(columns=["params"]).to_csv(C.DATA_DIR / f"cv_results_{name}.csv", index=False)

        # Threshold is picked on out-of-fold TRAIN predictions (SMOTE again fitted per fold) - never on the test set.
        oof = cross_val_predict(gs.best_estimator_, X_tr, y_tr, cv=cv, method="predict_proba",
                                n_jobs=gs_jobs if name == "LogisticRegression" else 1)[:, 1]
        thr = best_f1_threshold(y_tr, oof)

        proba = gs.best_estimator_.predict_proba(X_te)[:, 1]
        test_proba[name] = proba
        common = {"model": name, "accuracy": accuracy_score(y_te, (proba >= .5).astype(int)),
                  "roc_auc": roc_auc_score(y_te, proba), "pr_auc": average_precision_score(y_te, proba)}
        rows.append({**common, **metrics_at(y_te, proba, 0.5), "model": f"{name} @0.5"})
        rows.append({**common, **metrics_at(y_te, proba, thr), "model": f"{name} @tuned-thr"})
        best[name] = {"best_params": {k: (None if v is None else v) for k, v in gs.best_params_.items()},
                      f"cv_{C.REFIT_METRIC}": gs.best_score_,
                      **{f"cv_{m}": float(gs.cv_results_[f"mean_test_{m}"][gs.best_index_]) for m in C.SCORING},
                      "oof_f1_threshold": thr, "tune_seconds": round(time.time() - t0)}

    res = pd.DataFrame(rows)
    res.to_csv(C.DATA_DIR / "test_results.csv", index=False)
    pd.DataFrame(test_proba).to_csv(C.DATA_DIR / "test_predictions.csv", index=False)
    json.dump(best, open(C.DATA_DIR / "best_params.json", "w"), indent=2, default=str)
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
