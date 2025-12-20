# It trains the selected model using the prepared data.# ------------------------------------------------------------
# train.py
# Purpose:
# - Load processed data from data_prep outputs
# - Train and compare Logistic Regression vs Decision Tree
# - Tune hyperparameters via GridSearchCV using StratifiedKFold
# - Select best model using PR-AUC (baseline selection)
# - Evaluate on test set (confusion matrix, classification report, ROC-AUC, PR-AUC)
# - Save:
#   - best model pipeline (.joblib)
#   - metrics (json/csv)
#   - (optional) bank-scenario decision threshold config
# ------------------------------------------------------------

# 1) Imports
# - pandas/numpy
# - pathlib.Path
# - sklearn: train_test_split, StratifiedKFold, GridSearchCV
# - sklearn pipeline tools: Pipeline, StandardScaler
# - models: LogisticRegression, DecisionTreeClassifier
# - metrics: confusion_matrix, classification_report, roc_auc_score, average_precision_score, etc.
# - joblib/json for saving artifacts

# 2) Resolve project paths
# - project_root = Path(__file__).resolve().parents[1]
# - processed_dir = project_root / "data" / "processed"
# - models_dir = project_root / "models"
# - models_dir.mkdir(exist_ok=True)

# 3) Load processed data
# - Load cleaned.csv (or call prepare_data to create it if missing)
# - Load feature_schema.json to ensure stable column order
# - Build X and y exactly as in notebooks

from pathlib import Path
import json
from src.data_prep import prepare_data

project_root = Path(__file__).resolve().parents[1]
processed_dir = project_root / "data" / "processed"
cleaned_path = processed_dir / "cleaned.csv"
schema_path = processed_dir / "feature_schema.json"

if not cleaned_path.exists() or not schema_path.exists():
    # Create processed artifacts
    prepare_data(save=True, processed_dir=processed_dir)

# Load cleaned data
import pandas as pd

_df = pd.read_csv(cleaned_path)
with schema_path.open() as fh:
    schema = json.load(fh)
feature_cols = schema.get("feature_cols")

X = _df[feature_cols]
y = _df[schema.get("target_col", "default")]


# 4) Train/test split (same logic as notebooks)
# - X_train, X_test, y_train, y_test = train_test_split(
#       X, y, test_size=0.2, stratify=y, random_state=42
#   )

# 5) Define evaluation helper (same spirit as evaluate_binary_classifier)
# - Given a fitted model pipeline:
#   - y_pred = model.predict(X_test)
#   - y_proba = model.predict_proba(X_test)[:,1] if available
#   - compute precision_1/recall_1/f1_1 + roc_auc + pr_auc
#   - compute confusion matrix + classification report
# - Return structured dict

# 6) Cross-validation strategy
# - cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 7) Define pipelines + parameter grids (match notebooks)
# Logistic Regression pipeline:
# - Pipeline([("scaler", StandardScaler()),
#            ("model", LogisticRegression(max_iter=3000, solver="lbfgs", class_weight="balanced"))])
# - param grid: {"model__C": [0.1, 1.0, 10.0]}
#
# Decision Tree pipeline:
# - Pipeline([("model", DecisionTreeClassifier(random_state=42))])
# - param grid:
#   max_depth, min_samples_split, min_samples_leaf, class_weight

# 8) GridSearchCV for both models (match notebooks)
# - scoring="average_precision" (PR-AUC)
# - fit on training set only

# 9) Extract best estimators
# - best_lr = grid_lr.best_estimator_
# - best_dt = grid_dt.best_estimator_

# 10) Evaluate both on test set
# - compute metrics table with precision/recall/F1 + ROC-AUC + PR-AUC
# - print confusion matrices and classification reports

# 11) Baseline model selection (not bank cost yet)
# - winner_by_pr_auc = argmax(test_pr_auc)
# - save that best pipeline to models/
#   e.g. models/best_model_<ModelName>.joblib

# 12) Save metrics artifacts
# - Save a JSON or CSV:
#   - CV best params
#   - test metrics
#   - confusion matrix values
# - This supports reproducibility and reporting

# 13) (Optional but recommended) integrate bank scenario selection
# - Using predicted probabilities on test:
#   - sweep thresholds [0.01..0.99]
#   - compute cost = FN*COST_FN + FP*COST_FP
#   - pick threshold minimizing cost
# - Save chosen threshold to a config file:
#   models/decision_config.json -> {"model": "...", "threshold": 0.08, "cost_fn": 10, "cost_fp": 1}
# NOTE:
# - This threshold belongs to the chosen banking scenario and may differ from default 0.5.

# 14) Provide CLI entry
# - if __name__ == "__main__":
#   - run training
#   - print final selected model + paths
