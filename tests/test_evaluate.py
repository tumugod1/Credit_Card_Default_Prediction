import json
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import evaluate_binary_classifier, evaluate_model, save_metrics


def test_evaluate_binary_classifier_basic():
    X, y = make_classification(n_samples=200, n_features=5, n_informative=3, n_redundant=0, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(solver="lbfgs", max_iter=500))])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_score = pipe.predict_proba(X_test)[:, 1]

    metrics = evaluate_binary_classifier(y_test, y_pred, y_score)

    # Basic keys
    assert "confusion_matrix" in metrics
    assert "classification_report" in metrics
    assert "accuracy" in metrics
    assert "roc_auc" in metrics
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0


def test_evaluate_model_and_save(tmp_path: Path):
    X, y = make_classification(n_samples=300, n_features=6, n_informative=4, n_redundant=0, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

    pipe = Pipeline([("clf", DecisionTreeClassifier(random_state=0))])
    pipe.fit(X_train, y_train)

    metrics = evaluate_model(pipe, X_test, y_test)
    assert metrics.get("n_test") == len(y_test)
    assert "classification_report" in metrics

    out_path = tmp_path / "metrics.json"
    save_metrics(metrics, out_path)
    assert out_path.exists()

    with out_path.open() as fh:
        loaded = json.load(fh)
    assert loaded.get("n_test") == metrics.get("n_test")
    assert "roc_auc" in loaded


def test_plot_roc_pr_curves(tmp_path: Path):
    from src.evaluate import plot_roc_pr_curves

    y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])
    y_score = np.array([0.1, 0.9, 0.3, 0.8, 0.7, 0.1, 0.6, 0.2, 0.4, 0.05])

    out = plot_roc_pr_curves(y_true, y_score, tmp_path)
    assert "combined" in out and "roc" in out and "pr" in out
    for v in out.values():
        p = Path(v)
        assert p.exists()
        assert p.stat().st_size > 0
