"""Leak-free imblearn pipelines. Every fitted step (scaler, SMOTE, model) only ever sees a training fold."""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE, N_TREES, SMOTE_K, LR_C, RF_MAX_DEPTH


def build_lr(k_neighbors=5, C=1.0, sampling_strategy="auto"):
    """Scaler -> SMOTE -> Logistic Regression. The scaler is mandatory for LR (regularisation is scale-sensitive)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(k_neighbors=k_neighbors, sampling_strategy=sampling_strategy, random_state=RANDOM_STATE)),
        ("classifier", LogisticRegression(C=C, max_iter=2000, random_state=RANDOM_STATE)),
    ])


def build_rf(k_neighbors=5, max_depth=None, sampling_strategy="auto", n_jobs=-1):
    """SMOTE -> Random Forest. No scaler: trees split on feature order, so scale is irrelevant."""
    return Pipeline([
        ("smote", SMOTE(k_neighbors=k_neighbors, sampling_strategy=sampling_strategy, random_state=RANDOM_STATE)),
        ("classifier", RandomForestClassifier(n_estimators=N_TREES, max_depth=max_depth,
                                              n_jobs=n_jobs, random_state=RANDOM_STATE)),
    ])


LR_GRID = {"smote__k_neighbors": SMOTE_K, "classifier__C": LR_C}
RF_GRID = {"smote__k_neighbors": SMOTE_K, "classifier__max_depth": RF_MAX_DEPTH}
