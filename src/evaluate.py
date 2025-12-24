"""evaluate.py
Utilities to evaluate binary classification models for the credit-card-default project.

Provides:
- evaluate_binary_classifier: compute confusion matrix, classification report, ROC-AUC, PR-AUC, and basic metrics
- evaluate_model: evaluate a fitted sklearn pipeline/model on (X_test, y_test)
- evaluate_artifacts: load processed data and a saved model and evaluate on a stratified test split
- save_metrics: persist metrics as JSON

CLI usage: python -m src.evaluate --model-path models/best_model_DecisionTree.joblib --output reports/metrics.json
"""
from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split


def evaluate_binary_classifier(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray, y_score: Optional[pd.Series | np.ndarray] = None) -> Dict[str, Any]:
    """Compute standard binary classification metrics.

    Args:
        y_true: true labels (0/1)
        y_pred: predicted labels (0/1)
        y_score: predicted probability or score for the positive class (optional)

    Returns:
        A dict containing confusion matrix, classification report (as dict), accuracy, roc_auc (if available), pr_auc (if available)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(y_true, y_pred).tolist()
    cls_report = classification_report(y_true, y_pred, output_dict=True)

    out: Dict[str, Any] = {
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }

    # Add ROC AUC / PR AUC when scores available and valid
    if y_score is not None:
        y_score = np.asarray(y_score)
        try:
            # roc_auc_score requires both classes present in y_true
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except Exception:  # pragma: no cover - defensive
            out["roc_auc"] = None
        try:
            out["pr_auc"] = float(average_precision_score(y_true, y_score))
        except Exception:  # pragma: no cover - defensive
            out["pr_auc"] = None
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None

    return out


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """Evaluate a fitted sklearn model/pipeline on test data.

    Attempts to use `predict_proba`, falls back to `decision_function` if available.
    """
    y_pred = model.predict(X_test)

    y_score = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)
            # take positive class
            if proba.ndim == 2 and proba.shape[1] > 1:
                y_score = proba[:, 1]
        except Exception:  # pragma: no cover - defensive
            y_score = None
    elif hasattr(model, "decision_function"):
        try:
            y_score = model.decision_function(X_test)
        except Exception:  # pragma: no cover - defensive
            y_score = None

    metrics = evaluate_binary_classifier(y_test, y_pred, y_score)
    # Add some quick stats
    metrics["n_test"] = int(len(y_test))
    metrics["positive_rate"] = float(np.mean(y_test == 1)) if len(y_test) > 0 else None

    return metrics


def plot_roc_pr_curves(y_true: pd.Series | np.ndarray, y_score: pd.Series | np.ndarray, out_dir: Path | str, prefix: str = "roc_pr") -> Dict[str, str]:
    """Compute ROC and PR curves and save plots to `out_dir`. Returns dict of saved file paths.

    Saves:
    - {prefix}_combined.png (combined subplot)
    - {prefix}_roc.png
    - {prefix}_pr.png
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if y_score is None:
        raise ValueError("y_score must be provided to plot ROC/PR curves")

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    # Compute curves
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    roc_auc = None
    pr_auc = None
    try:
        roc_auc = float(roc_auc_score(y_true, y_score))
    except Exception:
        roc_auc = None
    try:
        pr_auc = float(average_precision_score(y_true, y_score))
    except Exception:
        pr_auc = None

    # Combined figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}" if roc_auc is not None else "ROC")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}" if pr_auc is not None else "PR")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="lower left")

    fig.tight_layout()
    combined = out_dir / f"{prefix}_combined.png"
    fig.savefig(combined, dpi=150)
    plt.close(fig)

    # Also save individual plots
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}" if roc_auc is not None else "ROC")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend(loc="lower right")
    roc_path = out_dir / f"{prefix}_roc.png"
    fig1.tight_layout()
    fig1.savefig(roc_path, dpi=150)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}" if pr_auc is not None else "PR")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend(loc="lower left")
    pr_path = out_dir / f"{prefix}_pr.png"
    fig2.tight_layout()
    fig2.savefig(pr_path, dpi=150)
    plt.close(fig2)

    return {"combined": str(combined), "roc": str(roc_path), "pr": str(pr_path)}


def save_metrics(metrics: Dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=_json_default)


def _json_default(obj):
    # Helper for json serialization of numpy types
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def evaluate_artifacts(model_path: Optional[Path | str] = None, processed_dir: Optional[Path | str] = None, plots_dir: Optional[Path | str] = None, test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    """Load processed data and a saved model and evaluate on a stratified test split.

    If `model_path` is None, attempts to pick a `best_model_*.joblib` from the `models/` directory.
    """
    project_root = Path(__file__).resolve().parents[1]
    if processed_dir is None:
        processed_dir = project_root / "data" / "processed"
    else:
        processed_dir = Path(processed_dir)

    cleaned_path = processed_dir / "cleaned.csv"
    schema_path = processed_dir / "feature_schema.json"

    if not cleaned_path.exists() or not schema_path.exists():
        raise FileNotFoundError("Processed data not found. Run `src.data_prep.prepare_data(save=True)` first.")

    df = pd.read_csv(cleaned_path)
    with schema_path.open() as fh:
        schema = json.load(fh)

    feature_cols = schema.get("feature_cols")
    target_col = schema.get("target_col", "default")

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)

    # Choose model file
    if model_path is None:
        models_dir = project_root / "models"
        candidates = sorted(models_dir.glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
        # prefer files with 'best_model' in name
        best = next((p for p in candidates if "best_model" in p.name), None)
        model_path = best or (candidates[0] if candidates else None)
    if model_path is None:
        raise FileNotFoundError("No model file found in models/; pass --model-path to specify one.")

    model = joblib.load(model_path)

    # Compute scores for plotting if available
    y_score = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)
            if proba.ndim == 2 and proba.shape[1] > 1:
                y_score = proba[:, 1]
        except Exception:
            y_score = None
    elif hasattr(model, "decision_function"):
        try:
            y_score = model.decision_function(X_test)
        except Exception:
            y_score = None

    metrics = evaluate_model(model, X_test, y_test)

    # Optionally save plots
    if plots_dir is not None and y_score is not None:
        try:
            plot_paths = plot_roc_pr_curves(y_test, y_score, plots_dir)
            metrics["plots"] = plot_paths
        except Exception:
            metrics["plots"] = None

    # Decorate with artifact info
    metrics["model_path"] = str(model_path)
    metrics["processed_data"] = {"cleaned": str(cleaned_path), "schema": str(schema_path)}

    return metrics


def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a saved model on the dataset")
    parser.add_argument("--model-path", dest="model_path", default=None, help="Path to saved model (.joblib)")
    parser.add_argument("--processed-dir", dest="processed_dir", default=None, help="Processed data directory")
    parser.add_argument("--plots-dir", dest="plots_dir", default=None, help="Directory to save ROC/PR plots (optional)")
    parser.add_argument("--output", dest="output", default="reports/metrics.json", help="Where to write metrics JSON")
    parser.add_argument("--test-size", dest="test_size", type=float, default=0.2, help="Test split size")

    args = parser.parse_args()

    metrics = evaluate_artifacts(model_path=args.model_path, processed_dir=args.processed_dir, plots_dir=args.plots_dir, test_size=args.test_size)
    save_metrics(metrics, Path(args.output))

    # Print a short summary
    print("Evaluation summary:")
    print(f" - model: {metrics.get('model_path')}")
    print(f" - n_test: {metrics.get('n_test')}")
    pr = metrics.get("pr_auc")
    rc = metrics.get("roc_auc")
    print(f" - PR-AUC: {pr}")
    print(f" - ROC-AUC: {rc}")

    if metrics.get("plots"):
        print("Saved plots:")
        for k, v in (metrics.get("plots") or {}).items():
            print(f" - {k}: {v}")


if __name__ == "__main__":
    _cli()