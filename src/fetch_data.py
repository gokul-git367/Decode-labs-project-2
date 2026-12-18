"""Download the public Credit Card Fraud dataset (OpenML id 1597 = the Kaggle/ULB 284,807-transaction data).

Note: this copy has V1..V28, Amount and Class only - the original `Time` column is not included.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from sklearn.datasets import fetch_openml

from config import RAW_CSV, TARGET

if __name__ == "__main__":
    df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame
    df[TARGET] = df[TARGET].astype(int)
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index=False)
    print(df.shape, df[TARGET].value_counts().to_dict(), "->", RAW_CSV)
