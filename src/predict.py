"""predict.py
Utilities to make predictions using a saved model for the credit-card-default project.

Features:
- Load feature schema and a saved model pipeline
- Accept inputs via CSV/JSON file or inline JSON
- Validate and reorder input columns to match training schema
- Predict PD (probability of default) and decision using a threshold (config or CLI)
- CLI entry for convenience
"""
from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd


def _load_schema(processed_dir: Optional[Path | str] = None) -> Dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    if processed_dir is None:
        processed_dir = project_root / "data" / "processed"
    else:
        processed_dir = Path(processed_dir)

    schema_path = processed_dir / "feature_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema not found: {schema_path}")
    with schema_path.open() as fh:
        return json.load(fh)


def _find_model(model_path: Optional[Path | str] = None) -> Path:
    project_root = Path(__file__).resolve().parents[1]
    if model_path is None:
        models_dir = project_root / "models"
        candidates = sorted(models_dir.glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
        best = next((p for p in candidates if "best_model" in p.name), None)
        model_path = best or (candidates[0] if candidates else None)
    if model_path is None:
        raise FileNotFoundError("No model file found in models/; pass --model-path to specify one.")
    return Path(model_path)


def load_model(model_path: Optional[Path | str] = None):
    model_file = _find_model(model_path)
    return joblib.load(model_file)


def load_decision_config(models_dir: Optional[Path | str] = None) -> Dict[str, Any] | None:
    project_root = Path(__file__).resolve().parents[1]
    if models_dir is None:
        models_dir = project_root / "models"
    else:
        models_dir = Path(models_dir)

    cfg_path = models_dir / "decision_config.json"
    if not cfg_path.exists():
        return None
    with cfg_path.open() as fh:
        return json.load(fh)


def _read_input(input_file: Optional[str] = None, input_json: Optional[str] = None) -> pd.DataFrame:
    if input_file:
        p = Path(input_file)
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        if p.suffix.lower() == ".csv":
            return pd.read_csv(p)
        elif p.suffix.lower() == ".ndjson":
            # newline-delimited JSON
            return pd.read_json(p, lines=True)
        elif p.suffix.lower() == ".json":
            return pd.read_json(p)
        else:
            # Try CSV as fallback
            return pd.read_csv(p)
    if input_json:
        data = json.loads(input_json)
        # data can be a dict or list of dicts
        if isinstance(data, dict):
            return pd.DataFrame([data])
        return pd.DataFrame(data)
    raise ValueError("Provide either --input-file or --input-json")


def validate_and_order(X_new: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    missing = [c for c in feature_cols if c not in X_new.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    # Reorder and return a copy
    return X_new[feature_cols].copy()


def predict(model: Any, X_new: pd.DataFrame, threshold: Optional[float] = None, decision_cfg: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    # Get scores
    y_score = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_new)
            if proba.ndim == 2 and proba.shape[1] > 1:
                y_score = proba[:, 1]
        except Exception:
            y_score = None
    elif hasattr(model, "decision_function"):
        try:
            y_score = model.decision_function(X_new)
        except Exception:
            y_score = None

    if y_score is None:
        # Fall back to predict labels
        preds = model.predict(X_new)
        pd_vals = np.where(preds == 1, 1.0, 0.0)
    else:
        pd_vals = np.asarray(y_score)
        # If decision_function was used, map to [0,1] via sigmoid for interpretability
        if not hasattr(model, "predict_proba"):
            pd_vals = 1.0 / (1.0 + np.exp(-pd_vals))

    # Resolve threshold precedence
    if threshold is None and decision_cfg is not None:
        threshold = decision_cfg.get("threshold")
    if threshold is None:
        threshold = 0.5

    preds_bin = (pd_vals >= float(threshold)).astype(int)

    out = X_new.copy()
    out["pd_default"] = pd_vals
    out["pred_default"] = preds_bin
    out["threshold_used"] = float(threshold)
    return out


def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Predict default PD for new input data")
    parser.add_argument("--model-path", dest="model_path", default=None, help="Path to saved model (.joblib)")
    parser.add_argument("--processed-dir", dest="processed_dir", default=None, help="Processed data directory")
    parser.add_argument("--input-file", dest="input_file", default=None, help="CSV/JSON input file path")
    parser.add_argument("--input-json", dest="input_json", default=None, help="inline JSON string for single or list of inputs")
    parser.add_argument("--threshold", dest="threshold", default=None, type=float, help="Decision threshold to use (overrides config)")
    parser.add_argument("--output", dest="output", default=None, help="Output file path to write predictions (csv or json)")

    args = parser.parse_args()

    schema = _load_schema(args.processed_dir)
    feature_cols = schema.get("feature_cols")

    model = load_model(args.model_path)

    decision_cfg = load_decision_config()

    X_new = _read_input(args.input_file, args.input_json)
    X_new = validate_and_order(X_new, feature_cols)

    res = predict(model, X_new, threshold=args.threshold, decision_cfg=decision_cfg)

    # Print brief summary
    print(f"Predictions ({len(res)} rows). Threshold used: {res['threshold_used'].iloc[0]}")
    print(res[["pd_default", "pred_default"]].head())

    if args.output:
        outp = Path(args.output)
        outp.parent.mkdir(parents=True, exist_ok=True)
        if outp.suffix.lower() == ".csv":
            res.to_csv(outp, index=False)
        else:
            res.to_json(outp, orient="records", lines=False)


if __name__ == "__main__":
    _cli()
