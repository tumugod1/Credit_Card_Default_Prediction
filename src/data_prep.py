"""data_prep.py
Utility to load, clean and persist the credit-card default dataset.

Behavior implemented:
- Loads the raw Excel file from data/ (header=1)
- Renames target column "default payment next month" -> "default"
- Drops "ID" column if present
- Maps EDUCATION: {0,5,6} -> 4 and MARRIAGE: 0 -> 3 (as in notebooks)
- Returns X (DataFrame), y (Series) and feature_cols (list)
- Optionally saves `cleaned.csv` and `feature_schema.json` to data/processed/

Functions:
- prepare_data(...)
- _apply_category_cleaning(df)  (internal)

CLI entry allows saving processed artifacts to disk.
"""
from __future__ import annotations

from pathlib import Path
import json
from typing import Optional, Dict, Any, Tuple

import pandas as pd


# Constants for dataset file and mappings
RAW_FILENAME = "default of credit card clients.xls"
TARGET_COL_RAW = "default payment next month"
TARGET_COL = "default"
EDUCATION_INVALID = {0, 5, 6}
EDUCATION_OTHER = 4
MARRIAGE_INVALID = {0}
MARRIAGE_OTHER = 3


def _apply_category_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Apply EDUCATION/MARRIAGE cleaning in-place and return df.

    - EDUCATION: replace [0,5,6] -> 4
    - MARRIAGE: replace 0 -> 3
    """
    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].replace(list(EDUCATION_INVALID), EDUCATION_OTHER)
    if "MARRIAGE" in df.columns:
        df["MARRIAGE"] = df["MARRIAGE"].replace(list(MARRIAGE_INVALID), MARRIAGE_OTHER)
    return df


def prepare_data(
    save: bool = True,
    processed_dir: Optional[Path | str] = None,
    raw_path: Optional[Path | str] = None,
    split: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Load raw data, clean it, and return outputs.

    Returns a dict with keys: "df" (cleaned DataFrame), "X" (features), "y" (target Series),
    "feature_cols" (list), and optionally paths under "paths" if saved.

    Args:
        save: whether to write `cleaned.csv` and `feature_schema.json` to disk
        processed_dir: where to save processed artifacts (defaults to data/processed)
        raw_path: optional override path to raw excel file (for testing)
        split/test_size/random_state: if split=True, also perform train/test split and include
            train/test in returned dict (not persisted by default)
    """
    project_root = Path(__file__).resolve().parents[1]
    if processed_dir is None:
        processed_dir = project_root / "data" / "processed"
    else:
        processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if raw_path is None:
        raw_path = project_root / "data" / RAW_FILENAME
    else:
        raw_path = Path(raw_path)

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {raw_path}")

    # Read with header=1 to match notebooks
    df = pd.read_excel(raw_path, header=1)

    # Rename target column
    if TARGET_COL_RAW in df.columns:
        df = df.rename(columns={TARGET_COL_RAW: TARGET_COL})
    elif TARGET_COL not in df.columns:
        raise KeyError(f"Target column not found (expected '{TARGET_COL_RAW}' or '{TARGET_COL}')")

    # Drop ID if present
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    # Apply category cleaning
    df = _apply_category_cleaning(df)

    # Split features/target
    y = df[TARGET_COL].copy()
    X = df.drop(columns=[TARGET_COL])

    feature_cols = X.columns.tolist()

    mappings = {
        "EDUCATION": {"invalid": sorted(list(EDUCATION_INVALID)), "mapped_to": EDUCATION_OTHER},
        "MARRIAGE": {"invalid": sorted(list(MARRIAGE_INVALID)), "mapped_to": MARRIAGE_OTHER},
    }
    metadata = {"feature_cols": feature_cols, "mappings": mappings, "target_col": TARGET_COL, "schema_version": 1}

    result: Dict[str, Any] = {"df": df, "X": X, "y": y, "feature_cols": feature_cols, "mappings": mappings, "schema": metadata}

    paths: Dict[str, str] = {}
    if save:
        cleaned_path = processed_dir / "cleaned.csv"
        schema_path = processed_dir / "feature_schema.json"
        df.to_csv(cleaned_path, index=False)
        with schema_path.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)
        paths["cleaned"] = str(cleaned_path)
        paths["schema"] = str(schema_path)
        result["paths"] = paths

    # Optional stratified split (returns train/test)
    if split:
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        result.update({"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test})

    return result


def _cli():
    import argparse

    parser = argparse.ArgumentParser(description="Prepare the credit card default dataset")
    parser.add_argument("--no-save", dest="save", action="store_false", help="Do not save outputs to disk")
    parser.add_argument("--processed-dir", dest="processed_dir", default=None, help="Directory to save processed outputs")
    parser.add_argument("--split", action="store_true", help="Also perform stratified train/test split")
    args = parser.parse_args()

    res = prepare_data(save=args.save, processed_dir=args.processed_dir, split=args.split)
    print("Prepared data:")
    print(f" - features: {len(res['feature_cols'])}")
    if "paths" in res:
        print("Saved:")
        for k, v in res["paths"].items():
            print(f"  - {k}: {v}")


if __name__ == "__main__":
    _cli()
