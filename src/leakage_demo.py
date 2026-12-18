"""Trap #2 made visible: SMOTE + scaling BEFORE the split (wrong) vs. inside the pipeline (right)."""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config as C
from data import get_split, load_clean
from pipelines import build_lr, build_rf


def score(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba)}


def main():
    best = json.load(open(C.DATA_DIR / "best_params.json"))
    lr_p, rf_p = best["LogisticRegression"]["best_params"], best["RandomForest"]["best_params"]
    k_lr, c = lr_p["smote__k_neighbors"], float(lr_p["classifier__C"])
    k_rf = rf_p["smote__k_neighbors"]
    depth = None if rf_p["classifier__max_depth"] in (None, "None") else int(rf_p["classifier__max_depth"])
    rows = []

    # ---- WRONG: scale + SMOTE on everything, split afterwards -> the test set is full of synthetic twins of train fraud
    df, _ = load_clean()
    X, y = df.drop(columns=C.TARGET), df[C.TARGET]
    Xs = StandardScaler().fit_transform(X)
    Xr, yr = SMOTE(k_neighbors=k_lr, random_state=C.RANDOM_STATE).fit_resample(Xs, y)
    Xa, Xb, ya, yb = train_test_split(Xr, yr, test_size=C.TEST_SIZE, stratify=yr, random_state=C.RANDOM_STATE)
    lr = LogisticRegression(C=c, max_iter=2000).fit(Xa, ya)
    rows.append({"model": "LogisticRegression", "setup": "LEAKY (SMOTE before split)", **score(yb, lr.predict_proba(Xb)[:, 1])})
    rf = RandomForestClassifier(C.N_TREES, max_depth=depth, n_jobs=-1, random_state=C.RANDOM_STATE).fit(Xa, ya)
    rows.append({"model": "RandomForest", "setup": "LEAKY (SMOTE before split)", **score(yb, rf.predict_proba(Xb)[:, 1])})
    print("leaky test set:", len(yb), "rows, fraud share", round(float(yb.mean()), 3), flush=True)

    # ---- RIGHT: the real pipelines, scored on the untouched, still-imbalanced test set
    X_tr, X_te, y_tr, y_te, _ = get_split()
    for name, pipe in (("LogisticRegression", build_lr(k_lr, c)), ("RandomForest", build_rf(k_rf, depth))):
        pipe.fit(X_tr, y_tr)
        rows.append({"model": name, "setup": "LEAK-FREE (imblearn Pipeline)", **score(y_te, pipe.predict_proba(X_te)[:, 1])})

    out = pd.DataFrame(rows)
    out.to_csv(C.DATA_DIR / "leakage_demo.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
