from pathlib import Path
import json

from src.train import train_and_select
from src.evaluate import evaluate_artifacts
from src.predict import _find_model, load_model, validate_and_order, predict
import pandas as pd


def test_end_to_end(tmp_path: Path):
    # Prepare processed data
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()

    # Create a small synthetic dataset saved as cleaned.csv and schema
    # Use enough samples to allow stratified splitting
    n = 40
    df = pd.DataFrame({
        "f0": list(range(n)),
        "f1": list(range(n, 2*n)),
        "default": [0 if i % 3 else 1 for i in range(n)],
    })
    df.to_csv(processed_dir / "cleaned.csv", index=False)
    schema = {"feature_cols": ["f0", "f1"], "target_col": "default"}
    with (processed_dir / "feature_schema.json").open("w") as fh:
        json.dump(schema, fh)

    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # Train with short-run
    res = train_and_select(processed_dir=processed_dir, models_dir=models_dir, short_run=True, n_jobs=1)

    # Evaluate using evaluate_artifacts with the produced model
    metrics = evaluate_artifacts(model_path=models_dir / res["decision_config"]["model"], processed_dir=processed_dir, test_size=0.4)
    assert "pr_auc" in metrics

    # Load model and predict on a small sample
    model_file = models_dir / res["decision_config"]["model"]
    model = load_model(model_file)
    sample = pd.DataFrame([{"f0": 1, "f1": 2}])
    sample = validate_and_order(sample, schema["feature_cols"])
    out = predict(model, sample, decision_cfg=res["decision_config"])
    assert "pd_default" in out.columns
