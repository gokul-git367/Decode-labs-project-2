"""Central settings so every script uses the same paths, seeds and grids."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "creditcard.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
DATA_DIR = OUT_DIR / "data"

TARGET = "Class"            # 1 = fraud, 0 = legitimate
RANDOM_STATE = 42
TEST_SIZE = 0.20            # stratified hold-out, never touched until the final evaluation
CV_FOLDS = 5                # stratified K-fold inside GridSearchCV
DROP_DUPLICATES = True      # this copy has no `Time` column, so repeated bursts are exact duplicates
N_TREES = 100

# Tuning grids (parameter names are pipeline step__param, as on the slides)
SMOTE_K = [3, 5, 7]
LR_C = [0.01, 0.1, 1.0]
RF_MAX_DEPTH = [10, 20, None]

# GridSearchCV scores everything below on every fold; the model is refit on REFIT_METRIC.
# PR-AUC (average precision) is chosen because it stays informative at ~0.17 % prevalence
# where ROC-AUC saturates. Recall, F1 and ROC-AUC are still reported per fold.
SCORING = ["roc_auc", "average_precision", "recall", "precision", "f1"]
REFIT_METRIC = "average_precision"
