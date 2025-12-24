import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import make_classification

from src.train import train_and_select


def test_train_and_select_short_run(tmp_path: Path):
    # Prepare processed dir with small synthetic dataset
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()

    X, y = make_classification(n_samples=200, n_features=4, n_informative=3, n_redundant=0, random_state=0)
    feature_cols = [f"f{i}" for i in range(4)]
    df = pd.DataFrame(X, columns=feature_cols)
    df["default"] = y
    df.to_csv(processed_dir / "cleaned.csv", index=False)

    schema = {"feature_cols": feature_cols, "target_col": "default"}
    with (processed_dir / "feature_schema.json").open("w") as fh:
        json.dump(schema, fh)

    models_dir = tmp_path / "models"
    models_dir.mkdir()

    res = train_and_select(processed_dir=processed_dir, models_dir=models_dir, short_run=True, n_jobs=1)

    assert "selected_model" in res
    assert Path(res["model_path"]).exists()
    assert (Path("reports") / "metrics.json").exists() or (Path("reports") / f"metrics_{res['metrics']['n_test']}.json").exists()
    # decision_config saved
    assert (models_dir / "decision_config.json").exists()

    # Check comparison plots were saved (if scoring supported)
    figs_dir = Path("reports") / "figures"
    if res.get("comparison_plots"):
        roc = figs_dir / "roc_curve.png"
        pr = figs_dir / "pr_curve.png"
        assert roc.exists() and roc.stat().st_size > 0
        assert pr.exists() and pr.stat().st_size > 0
