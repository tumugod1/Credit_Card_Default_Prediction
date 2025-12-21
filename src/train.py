"""train.py
Train and select the best model for the credit-card-default project.

Exports:
- train_and_select(...): performs data loading, model CV, selects best by PR-AUC on test set, saves best model and metrics
- CLI entry to run training
"""
from __future__ import annotations

from pathlib import Path
import json
import time
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.data_prep import prepare_data
from src.evaluate import evaluate_model, save_metrics


def _default_param_grids(short_run: bool = False) -> Dict[str, Dict[str, list]]:
    if short_run:
        return {
            "lr": {"model__C": [1.0]},
            "dt": {"model__max_depth": [3], "model__min_samples_split": [2], "model__min_samples_leaf": [1]},
        }
    return {
        "lr": {"model__C": [0.1, 1.0, 10.0]},
        "dt": {
            "model__max_depth": [3, 5, 8, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
    }


def train_and_select(
    processed_dir: Optional[Path | str] = None,
    models_dir: Optional[Path | str] = None,
    short_run: bool = False,
    random_state: int = 42,
    n_jobs: int = 1,
) -> Dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    if processed_dir is None:
        processed_dir = project_root / "data" / "processed"
    else:
        processed_dir = Path(processed_dir)

    if models_dir is None:
        models_dir = project_root / "models"
    else:
        models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Ensure processed data exists (prepare if not)
    cleaned_path = processed_dir / "cleaned.csv"
    schema_path = processed_dir / "feature_schema.json"
    if not cleaned_path.exists() or not schema_path.exists():
        prepare_data(save=True, processed_dir=processed_dir)

    df = pd.read_csv(cleaned_path)
    with schema_path.open() as fh:
        schema = json.load(fh)

    feature_cols = schema.get("feature_cols")
    target_col = schema.get("target_col", "default")

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_state)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # Pipelines
    pipe_lr = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))])
    pipe_dt = Pipeline([("model", DecisionTreeClassifier(random_state=random_state))])

    grids = _default_param_grids(short_run=short_run)

    gs_lr = GridSearchCV(pipe_lr, param_grid=grids["lr"], scoring="average_precision", cv=cv, n_jobs=n_jobs)
    gs_dt = GridSearchCV(pipe_dt, param_grid=grids["dt"], scoring="average_precision", cv=cv, n_jobs=n_jobs)

    gs_lr.fit(X_train, y_train)
    gs_dt.fit(X_train, y_train)

    best_lr = gs_lr.best_estimator_
    best_dt = gs_dt.best_estimator_

    # Evaluate both on test set
    metrics_lr = evaluate_model(best_lr, X_test, y_test)
    metrics_dt = evaluate_model(best_dt, X_test, y_test)

    # Choose best by pr_auc
    pr_lr = metrics_lr.get("pr_auc") or 0.0
    pr_dt = metrics_dt.get("pr_auc") or 0.0

    if pr_dt >= pr_lr:
        chosen = {"name": "DecisionTree", "model": best_dt, "metrics": metrics_dt, "cv_best_params": gs_dt.best_params_}
    else:
        chosen = {"name": "LogisticRegression", "model": best_lr, "metrics": metrics_lr, "cv_best_params": gs_lr.best_params_}

    # Save chosen model
    model_filename = f"best_model_{chosen['name']}.joblib"
    model_path = Path(models_dir) / model_filename
    joblib.dump(chosen["model"], model_path)

    # Save metrics artifact
    timestamp = int(time.time())
    metrics_artifact = {
        "selected_model": chosen["name"],
        "model_path": str(model_path),
        "cv_best_params": chosen.get("cv_best_params"),
        "metrics": chosen.get("metrics"),
        "all_metrics": {"lr": metrics_lr, "dt": metrics_dt},
    }
    out_path = project_root / "reports" / f"metrics_{timestamp}.json"
    save_metrics(metrics_artifact, out_path)

    # Also write a stable metrics.json
    save_metrics(metrics_artifact, project_root / "reports" / "metrics.json")

    # Save a simple decision_config.json (default threshold 0.5)
    decision_cfg = {"model": model_filename, "threshold": 0.5}
    with (models_dir / "decision_config.json").open("w") as fh:
        json.dump(decision_cfg, fh, indent=2)

    metrics_artifact["decision_config"] = decision_cfg
    return metrics_artifact


def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Train models and select the best one")
    parser.add_argument("--processed-dir", dest="processed_dir", default=None, help="Processed data directory")
    parser.add_argument("--models-dir", dest="models_dir", default=None, help="Models output directory")
    parser.add_argument("--short-run", dest="short_run", action="store_true", help="Use small param grids (faster)")
    parser.add_argument("--n-jobs", dest="n_jobs", type=int, default=1, help="Number of parallel jobs for GridSearchCV")

    args = parser.parse_args()

    res = train_and_select(processed_dir=args.processed_dir, models_dir=args.models_dir, short_run=args.short_run, n_jobs=args.n_jobs)
    print("Training finished. Selected model:", res.get("selected_model"))
    print("Metrics saved to reports/metrics.json")


if __name__ == "__main__":
    _cli()
