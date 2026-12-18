"""Data loading and the one-and-only train/test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RAW_CSV, TARGET, RANDOM_STATE, TEST_SIZE, DROP_DUPLICATES


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV)


def load_clean():
    """Return (df, info). Exact-duplicate removal needs no fitted statistics, so it cannot leak."""
    raw = load_raw()
    df = raw.drop_duplicates().reset_index(drop=True) if DROP_DUPLICATES else raw
    info = {
        "raw_rows": len(raw), "raw_fraud": int(raw[TARGET].sum()),
        "rows": len(df), "fraud": int(df[TARGET].sum()),
        "duplicates_removed": len(raw) - len(df),
        "fraud_rate_pct": round(100 * df[TARGET].mean(), 4),
    }
    return df, info


def get_split():
    """Stratified 80/20 split. SMOTE and scaling happen later, inside the pipeline, on train folds only."""
    df, info = load_clean()
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    return X_tr, X_te, y_tr, y_te, info
