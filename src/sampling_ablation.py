"""Compare imbalance strategies with the same model + tuned params, scored by 5-fold CV on the TRAIN set only."""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

import config as C
from data import get_split

S = C.RANDOM_STATE


def make(model, strategy, p):
    scaler = [("scaler", StandardScaler())] if model == "LogisticRegression" else []
    cw = "balanced" if strategy == "class_weight" else None
    if model == "LogisticRegression":
        clf = LogisticRegression(C=float(p["classifier__C"]), max_iter=2000, class_weight=cw, random_state=S)
    else:
        d = None if p["classifier__max_depth"] in (None, "None") else int(p["classifier__max_depth"])
        clf = RandomForestClassifier(C.N_TREES, max_depth=d, class_weight=cw, n_jobs=-1, random_state=S)
    k = p["smote__k_neighbors"]
    sampler = {
        "none": None, "class_weight": None,
        "SMOTE 0.1": SMOTE(sampling_strategy=0.1, k_neighbors=k, random_state=S),
        "SMOTE 0.5": SMOTE(sampling_strategy=0.5, k_neighbors=k, random_state=S),
        "SMOTE 1.0": SMOTE(sampling_strategy=1.0, k_neighbors=k, random_state=S),
        "RandomOverSampler 1.0 (duplicate)": RandomOverSampler(random_state=S),
        "RandomUnderSampler 1.0": RandomUnderSampler(random_state=S),
    }[strategy]
    steps = scaler + ([("sampler", sampler)] if sampler is not None else []) + [("classifier", clf)]
    return Pipeline(steps)


def main():
    best = json.load(open(C.DATA_DIR / "best_params.json"))
    X_tr, _, y_tr, _, _ = get_split()
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=S)
    strategies = ["none", "class_weight", "RandomUnderSampler 1.0", "RandomOverSampler 1.0 (duplicate)",
                  "SMOTE 0.1", "SMOTE 0.5", "SMOTE 1.0"]
    rows = []
    for model in ("LogisticRegression", "RandomForest"):
        for st in strategies:
            r = cross_validate(make(model, st, best[model]["best_params"]), X_tr, y_tr, cv=cv, scoring=C.SCORING,
                               n_jobs=5 if model == "LogisticRegression" else 1)
            rows.append({"model": model, "strategy": st, **{m: r[f"test_{m}"].mean() for m in C.SCORING}})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(C.DATA_DIR / "sampling_ablation.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
