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
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score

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

    # Save comparison ROC/PR curves (same test set, using predict_proba or decision_function)
    try:
        def _get_score(model, X):
            if hasattr(model, "predict_proba"):
                try:
                    p = model.predict_proba(X)
                    if p.ndim == 2 and p.shape[1] > 1:
                        return p[:, 1]
                except Exception:
                    pass
            if hasattr(model, "decision_function"):
                try:
                    return model.decision_function(X)
                except Exception:
                    pass
            return None

        y_score_lr = _get_score(best_lr, X_test)
        y_score_dt = _get_score(best_dt, X_test)

        figs_dir = project_root / "reports" / "figures"
        if y_score_lr is not None and y_score_dt is not None:
            figs_dir.mkdir(parents=True, exist_ok=True)

            # ROC comparison
            fpr_lr, tpr_lr, _ = roc_curve(y_test, y_score_lr)
            fpr_dt, tpr_dt, _ = roc_curve(y_test, y_score_dt)
            auc_lr = auc(fpr_lr, tpr_lr)
            auc_dt = auc(fpr_dt, tpr_dt)

            plt.figure(figsize=(6, 6))
            plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC={auc_lr:.4f})")
            plt.plot(fpr_dt, tpr_dt, label=f"Decision Tree (AUC={auc_dt:.4f})")
            plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random (AUC=0.5)")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve Comparison")
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(str(figs_dir / "roc_curve.png"), dpi=150)
            plt.close()

            # PR comparison
            precision_lr, recall_lr, _ = precision_recall_curve(y_test, y_score_lr)
            precision_dt, recall_dt, _ = precision_recall_curve(y_test, y_score_dt)
            ap_lr = average_precision_score(y_test, y_score_lr)
            ap_dt = average_precision_score(y_test, y_score_dt)
            positive_rate = float((y_test == 1).mean())

            plt.figure(figsize=(6, 6))
            plt.plot(recall_lr, precision_lr, label=f"Logistic Regression (AP={ap_lr:.4f})")
            plt.plot(recall_dt, precision_dt, label=f"Decision Tree (AP={ap_dt:.4f})")
            plt.hlines(positive_rate, 0, 1, linestyles="--", colors="grey", label=f"Positive rate = {positive_rate:.3f}")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall Curve Comparison")
            plt.legend(loc="lower left")
            plt.tight_layout()
            plt.savefig(str(figs_dir / "pr_curve.png"), dpi=150)
            plt.close()

            # Add file paths to metrics artifact later when saved
            # We'll set them on metrics_artifact below after it's created
            comparison_plots = {"roc": str(figs_dir / "roc_curve.png"), "pr": str(figs_dir / "pr_curve.png")}
        else:
            comparison_plots = None
    except Exception:
        comparison_plots = None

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
        "comparison_plots": comparison_plots,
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
