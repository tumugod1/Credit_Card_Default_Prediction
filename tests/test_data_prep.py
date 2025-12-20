import json
from pathlib import Path

import pandas as pd

from src.data_prep import prepare_data, RAW_FILENAME


def test_prepare_data_basic(tmp_path):
    # Use repo's raw file but write processed artifacts to tmp_path
    res = prepare_data(save=True, processed_dir=tmp_path)

    assert "df" in res and "X" in res and "y" in res
    df = res["df"]
    X = res["X"]
    y = res["y"]
    feature_cols = res["feature_cols"]

    # Target column exists
    assert "default" in df.columns
    # ID not present
    assert "ID" not in df.columns
    # EDUCATION cleaned
    if "EDUCATION" in df.columns:
        assert not df["EDUCATION"].isin([0, 5, 6]).any()
    # MARRIAGE cleaned
    if "MARRIAGE" in df.columns:
        assert not df["MARRIAGE"].isin([0]).any()

    # Files were written
    cleaned_path = tmp_path / "cleaned.csv"
    schema_path = tmp_path / "feature_schema.json"
    assert cleaned_path.exists()
    assert schema_path.exists()

    # Schema JSON valid
    with schema_path.open() as fh:
        meta = json.load(fh)
    assert meta.get("feature_cols") == feature_cols
    # New: schema contains mappings and target_col
    assert "mappings" in meta
    assert meta["mappings"]["EDUCATION"]["invalid"] == [0, 5, 6]
    assert meta["mappings"]["EDUCATION"]["mapped_to"] == 4
    assert meta["mappings"]["MARRIAGE"]["invalid"] == [0]
    assert meta["mappings"]["MARRIAGE"]["mapped_to"] == 3
    assert meta.get("target_col") == "default"


def test_prepare_data_no_save():
    res = prepare_data(save=False)
    assert "paths" not in res
    # Ensure shapes are reasonable
    assert res["X"].shape[0] > 0
    assert res["y"].shape[0] == res["X"].shape[0]
    # mappings and schema should still be returned even when not saving to disk
    assert "mappings" in res
    assert res["mappings"]["EDUCATION"]["mapped_to"] == 4
    assert res["schema"]["target_col"] == "default"
