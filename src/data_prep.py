# It reads and cleans data and performs feature engineering if necessary


# ------------------------------------------------------------
# data_prep.py
# Purpose:
# - Load the raw Excel dataset from /data
# - Apply the SAME cleaning steps used in notebooks (EDA + training)
# - Produce a clean feature matrix X and target y (and optionally save them)
# - Optionally: save feature schema (column order) for predict-time consistency
# ------------------------------------------------------------

# 1) Imports
# - pandas, numpy
# - pathlib.Path for robust paths
# - (optional) sklearn.model_selection if you want to split here
# - (optional) joblib/json for saving metadata

# 2) Resolve project root and define paths
# - project_root = Path(__file__).resolve().parents[1]
# - raw_path = project_root / "data" / "<excel_filename>.xls"
# - processed_dir = project_root / "data" / "processed"
# - processed_dir.mkdir(parents=True, exist_ok=True)

# 3) Load raw dataset
# - df = pd.read_excel(raw_path, header=1)
# - Rename target column to a clean name:
#   df.rename(columns={"default payment next month": "default"}, inplace=True)

# 4) Basic sanity checks (optional but recommended)
# - print df shape, check required columns exist
# - assert target column exists ("default")

# 5) Apply notebook-aligned cleaning
# - Drop ID column if present (not predictive)
#   if "ID" in df.columns: df.drop(columns=["ID"], inplace=True)
# - Fix invalid category codes:
#   EDUCATION: map [0, 5, 6] -> 4
#   MARRIAGE: map 0 -> 3
#   (Same mapping used in notebooks)

# 6) Split features and target
# - X = df.drop(columns=["default"])
# - y = df["default"]

# 7) Save outputs for downstream scripts (recommended)
# Option A (simple):
# - Save X and y as CSV:
#   X.to_csv(processed_dir / "X.csv", index=False)
#   y.to_csv(processed_dir / "y.csv", index=False)
# Option B (single file):
# - Save cleaned df (with target):
#   df.to_csv(processed_dir / "cleaned.csv", index=False)

# 8) Save feature schema / metadata (critical for predict.py)
# - Save the exact feature column order:
#   feature_cols = X.columns.tolist()
# - Write to JSON:
#   (processed_dir / "feature_schema.json") -> {"feature_cols": feature_cols}
# - (Optional) store mappings for EDUCATION/MARRIAGE so predict can mirror logic if needed

# 9) Provide a callable function + CLI entry (nice-to-have)
# - def prepare_data(...)-> (X, y, feature_cols)
# - if __name__ == "__main__": run the pipeline and save processed artifacts
