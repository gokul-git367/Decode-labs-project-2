# Project 2 – Supervised Learning: Fraud Detection Pipeline

DecodeLabs Data Science internship (Batch 2026).
**Goal:** build and tune a classifier that finds fraudulent card transactions in a highly imbalanced dataset (about 0.17 % fraud), using a leak-free SMOTE pipeline and judging it with Precision, Recall and ROC-AUC instead of Accuracy.

| Requirement (from the brief) | Done in this repo |
|---|---|
| Implement SMOTE to handle class imbalance | SMOTE is a step inside the `imblearn` pipelines in `src/pipelines.py` |
| Train multiple algorithms (Logistic Regression, Random Forest) with Scikit-Learn | `build_lr()` and `build_rf()` |
| Discard "Accuracy"; evaluate with Precision, Recall, ROC-AUC | `src/run_pipeline.py` (F1 and PR-AUC added; accuracy only shown for the dummy baseline) |
| Hyperparameter tuning | `GridSearchCV` over `smote__k_neighbors`, `classifier__C`, `classifier__max_depth` |
| Zero-leakage protocol (from the slides) | split first; scaler and SMOTE only inside the pipeline, on training folds; scaler only for Logistic Regression |
| Stretch (from the slides) | leakage demo (wrong vs right SMOTE placement), sampling-strategy comparison, out-of-fold threshold tuning |
| Not implemented | time-based validation (the dataset copy has no `Time` column, see *Limitations*) |

---

## 1. Project structure

```
Decode-labs-project-2/
├── data/
│   └── creditcard.csv            # raw input (not in the repo, see section 2)
├── src/
│   ├── config.py                 # paths, seeds, grids, metrics
│   ├── data.py                   # load, drop duplicates, stratified split
│   ├── pipelines.py              # imblearn pipelines (LR, RF) + tuning grids
│   ├── fetch_data.py             # downloads the dataset
│   ├── run_pipeline.py           # tune + evaluate on the untouched test set
│   ├── leakage_demo.py           # SMOTE before split (wrong) vs inside pipeline (right)
│   ├── sampling_ablation.py      # none / class weight / over / under / SMOTE ratios
│   └── plots.py                  # charts
├── outputs/
│   ├── data/                     # results, best parameters, CV tables
│   └── figures/                  # PNG charts
├── requirements.txt
└── README.md
```

## 2. How to run it

> **Data is not included in this repo.** It is the public **Credit Card Fraud Detection** dataset (284,807 card transactions, 492 frauds), originally collected by the ULB Machine Learning Group and published on Kaggle. This project downloads the OpenML copy ([openml.org/d/1597](https://www.openml.org/d/1597)) with `src/fetch_data.py`; you can also place the Kaggle `creditcard.csv` at `data/creditcard.csv` yourself. All CSV outputs are regenerated when you run the scripts; the PNG figures are included.

```bash
git clone <this-repo-url> && cd <repo>
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/fetch_data.py             # dataset      -> data/creditcard.csv
python src/run_pipeline.py           # tune + test  -> outputs/data/   (about 25 min on 12 cores, Random Forest dominates)
python src/leakage_demo.py           # leakage experiment
python src/sampling_ablation.py      # sampling-strategy experiment
python src/plots.py                  # figures      -> outputs/figures/
```

## 3. Implementation, step by step

### Step 0 – Understand the data
284,807 transactions; columns `V1`–`V28` (anonymised PCA components), `Amount` and the target `Class` (1 = fraud). Only 492 transactions (0.173 %) are fraud, so a model that always answers "legitimate" is 99.83 % accurate and catches nothing (Trap #1 from the slides, `01_class_imbalance.png`).
The OpenML copy has **no `Time` column**, which the Kaggle original has.

### Step 1 – Load, de-duplicate, split (`data.py`)
Without `Time`, repeated transactions become exact duplicates, so 9,144 duplicate rows (19 frauds) are dropped. That leaves 275,663 rows with 473 frauds (0.172 %). Dropping exact duplicates needs no learned statistics, so it cannot leak. (`DROP_DUPLICATES` in `config.py` switches it off.)
A **stratified 80/20 split** is made once: 220,530 training rows (378 frauds) and 55,133 test rows (95 frauds). The test set is not touched until the final evaluation and is never resampled.

### Step 2 – Leak-free pipelines (`pipelines.py`)
Both pipelines are `imblearn.pipeline.Pipeline` objects, so resampling happens only on the training part of each fold:

| Model | Steps | Why |
|---|---|---|
| Logistic Regression | `StandardScaler` → `SMOTE` → `LogisticRegression` | regularisation is scale-sensitive, so the scaler is mandatory |
| Random Forest | `SMOTE` → `RandomForestClassifier` (100 trees) | trees split on feature order, so scaling is irrelevant |

SMOTE builds new minority samples by interpolation, `x_new = x_i + λ·(x_nn − x_i)` with λ ∈ [0, 1], instead of duplicating rows.

### Step 3 – Tuning (`run_pipeline.py`)
`GridSearchCV` with 5-fold stratified CV; parameters are named `step__param`, so the SMOTE settings are tuned together with the model:

| Model | Grid | Best |
|---|---|---|
| Logistic Regression | `smote__k_neighbors` ∈ {3,5,7} × `classifier__C` ∈ {0.01,0.1,1} | k = 3, C = 1 (CV PR-AUC 0.736) |
| Random Forest | `smote__k_neighbors` ∈ {3,5,7} × `classifier__max_depth` ∈ {10,20,None} | k = 7, depth = 20 (CV PR-AUC 0.847) |

ROC-AUC, PR-AUC, Recall, Precision and F1 are scored on every fold. The refit metric is **PR-AUC** (average precision) because ROC-AUC saturates at this prevalence.

### Step 4 – Decision threshold
Besides the default 0.5, a second threshold maximises F1 on **out-of-fold training predictions** (SMOTE refitted inside every fold). It is never chosen on the test set.

### Step 5 – Final evaluation on the untouched test set
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Caught / missed / false alarms |
|---|---|---|---|---|---|---|
| Dummy "always legitimate" | 0.00 | 0.00 | 0.00 | 0.50 | 0.002 | 0 / 95 / 0 (**accuracy 99.83 %**) |
| Logistic Regression, threshold 0.5 | 0.059 | 0.895 | 0.110 | 0.980 | 0.690 | 85 / 10 / 1,369 |
| Logistic Regression, tuned threshold | 0.831 | 0.726 | 0.775 | 0.980 | 0.690 | 69 / 26 / 14 |
| Random Forest, threshold 0.5 | 0.806 | 0.789 | 0.798 | 0.980 | 0.810 | 75 / 20 / 18 |
| **Random Forest, tuned threshold (0.62)** | **0.831** | **0.779** | **0.804** | 0.980 | **0.810** | 74 / 21 / 15 |

- **Random Forest is the better model.** Both reach the same ROC-AUC (0.9797 vs 0.9797, a coincidence in the fifth decimal), but Random Forest has a much higher PR-AUC and usable precision at 0.5. ROC-AUC hides the gap; PR-AUC shows it.
- **SMOTE shifts the operating point.** After full 1:1 SMOTE, Logistic Regression flags 1,369 legitimate transactions to catch 85 frauds at 0.5, and its probabilities are so saturated that the best F1 threshold is 0.99999997.

### Step 6 – Leakage experiment (`leakage_demo.py`)
Scaler + SMOTE are applied to **all** the data and the split is done afterwards (Trap #2), then compared with the correct pipeline using the same tuned parameters:

| Model | Setup | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | leaky | 0.975 | 0.915 | 0.944 | 0.990 |
| Logistic Regression | leak-free | 0.059 | 0.895 | 0.110 | 0.690 |
| Random Forest | leaky | 1.000 | 1.000 | 1.000 | 1.000 |
| Random Forest | leak-free | 0.806 | 0.789 | 0.798 | 0.810 |

The leaky "test" set is half synthetic frauds interpolated from training frauds, so the model is graded on answers it has effectively seen.

### Step 7 – Sampling-strategy comparison (`sampling_ablation.py`)
Same models and tuned parameters, 5-fold CV on the **training set only**:

| Strategy | LR PR-AUC | LR Recall | LR Precision | RF PR-AUC | RF Recall | RF Precision |
|---|---|---|---|---|---|---|
| none | 0.745 | 0.609 | 0.870 | 0.842 | 0.780 | 0.940 |
| class weight = balanced | 0.735 | 0.899 | 0.059 | 0.835 | 0.791 | 0.921 |
| random under-sampling | 0.606 | 0.923 | 0.041 | 0.730 | 0.902 | 0.052 |
| random over-sampling (duplicates) | 0.735 | 0.899 | 0.059 | 0.841 | 0.772 | 0.934 |
| SMOTE ratio 0.1 | 0.741 | 0.846 | 0.391 | 0.854 | 0.836 | 0.874 |
| SMOTE ratio 0.5 | 0.739 | 0.891 | 0.106 | 0.846 | 0.836 | 0.864 |
| SMOTE ratio 1.0 | 0.736 | 0.899 | 0.054 | 0.847 | 0.831 | 0.854 |

SMOTE is a **recall lever, not a free win**: for Random Forest light SMOTE (0.1) is marginally best, but well within noise for about 378 training frauds, and no resampling is already strong. For Logistic Regression resampling raises recall (0.61 → 0.90) at a large cost in precision. Duplicating frauds behaves like class weights, and random under-sampling hurts precision most.

## 4. Outputs

| File | Content |
|---|---|
| `outputs/data/test_results.csv` | test-set metrics and confusion-matrix counts per model and threshold |
| `outputs/data/test_predictions.csv` | test labels and predicted fraud probabilities |
| `outputs/data/best_params.json` | best parameters, CV scores, out-of-fold thresholds, dataset counts |
| `outputs/data/cv_results_*.csv` | every GridSearchCV combination, all metrics |
| `outputs/data/leakage_demo.csv` | leaky vs leak-free results |
| `outputs/data/sampling_ablation.csv` | sampling-strategy CV results |
| `outputs/figures/01_class_imbalance.png` | class balance and the accuracy trap |
| `outputs/figures/02_roc_pr_curves.png` | ROC and Precision-Recall curves |
| `outputs/figures/03_confusion_matrices.png` | confusion matrices at the tuned thresholds |
| `outputs/figures/04_metrics_comparison.png` | Precision / Recall / F1 / ROC-AUC / PR-AUC per model |
| `outputs/figures/05_threshold_tradeoff.png` | precision, recall, F1 against threshold |
| `outputs/figures/06_sampling_strategy_comparison.png` | sampling-strategy experiment |
| `outputs/figures/07_leakage_demo.png` | leaky vs leak-free scores |

## 5. Limitations (honest notes)
- The test set has only 95 frauds, so one more or fewer caught moves recall by about 1 point. No confidence intervals are reported, and the split and seed are single (`RANDOM_STATE = 42`).
- There is no `Time` column, so a time-ordered split was not possible; a random split is optimistic compared with predicting future transactions.
- Features are PCA-anonymised, so no business interpretation of individual features is possible.
- The best Logistic Regression `C` (1.0) is at the edge of the grid; larger values were not tested.
- The brief suggests optimising Recall, F1 and ROC-AUC. All three are computed per fold, but the refit metric is PR-AUC.
- Removing duplicates (9,144 rows) changes the dataset size from the brief's 284,807; the fraud rate is essentially unchanged (0.172 %).

## Tech
Python · pandas · NumPy · scikit-learn · imbalanced-learn (SMOTE, `imblearn.pipeline.Pipeline`) · Matplotlib
