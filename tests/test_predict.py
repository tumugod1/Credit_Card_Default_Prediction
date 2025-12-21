import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

from src.predict import _load_schema, load_model, _find_model, predict, validate_and_order


def test_predict_end_to_end(tmp_path: Path):
    # Prepare fake processed dir and schema
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()

    X, y = make_classification(n_samples=120, n_features=3, n_informative=2, n_redundant=0, random_state=42)
    feature_cols = [f"f{i}" for i in range(3)]
    df = pd.DataFrame(X, columns=feature_cols)
    df["default"] = y
    df.to_csv(processed_dir / "cleaned.csv", index=False)

    schema = {"feature_cols": feature_cols, "target_col": "default"}
    with (processed_dir / "feature_schema.json").open("w") as fh:
        json.dump(schema, fh)

    # Train and save a simple model in models dir
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit(df[feature_cols], df["default"])
    model_path = models_dir / "best_model_test.joblib"
    joblib.dump(pipe, model_path)

    # Use _find_model with explicit model path
    found = _find_model(str(model_path))
    assert str(found) == str(model_path)

    # Load model
    m = load_model(str(model_path))

    # Prepare input (2 rows)
    X_new = df[feature_cols].iloc[:2].copy()

    X_new_ordered = validate_and_order(X_new, feature_cols)

    # Test predict with default threshold 0.5
    res = predict(m, X_new_ordered)
    assert "pd_default" in res.columns
    assert "pred_default" in res.columns
    assert len(res) == 2

    # Write decision config to models dir and ensure threshold used
    cfg = {"threshold": 0.01}
    with (models_dir / "decision_config.json").open("w") as fh:
        json.dump(cfg, fh)

    # Re-run predict with decision config loaded via load_decision_config indirectly in CLI path
    # But here we'll pass the config explicitly
    res2 = predict(m, X_new_ordered, threshold=None, decision_cfg=cfg)
    assert (res2["pred_default"] == 1).any()
