# Using a trained model, it predicts whether a user, whose information has been entered, will pay their credit card bill next month.

# ------------------------------------------------------------
# predict.py
# Purpose:
# - Load the saved trained model pipeline (joblib)
# - Load the feature schema to build input in correct column order
# - Accept new user/client data (CLI args / JSON / CSV / interactive input)
# - Apply the SAME preprocessing assumptions (ideally already inside pipeline)
# - Produce:
#   - PD (probability of default)
#   - class decision using a chosen threshold (bank scenario)
# - Output results in a clean, user-friendly format
# ------------------------------------------------------------

# 1) Imports
# - pandas
# - joblib
# - json
# - pathlib.Path
# - argparse (optional) for CLI
# - (optional) numpy

# 2) Resolve paths
# - project_root = Path(__file__).resolve().parents[1]
# - models_dir = project_root / "models"
# - processed_dir = project_root / "data" / "processed"
# - model_path = models_dir / "best_model_<...>.joblib"
# - schema_path = processed_dir / "feature_schema.json"
# - config_path = models_dir / "decision_config.json" (if you saved threshold there)

# 3) Load model
# - model = joblib.load(model_path)

# 4) Load feature schema (critical)
# - feature_cols = json.load(schema_path)["feature_cols"]

# 5) Read new input data
# Option A: CLI arguments (recommended for assignment)
# - Parse inputs for each feature
# Option B: JSON file
# - Load JSON dict with keys matching feature names
# Option C: CSV with one row

# 6) Build X_new as a single-row DataFrame
# - X_new = pd.DataFrame([user_dict])
# - Ensure all required columns exist:
#   - missing cols -> error with clear message
# - Reorder columns strictly:
#   - X_new = X_new[feature_cols]

# 7) Apply any manual mappings IF they are NOT inside training pipeline
# - Ideally, EDUCATION/MARRIAGE cleaning is done at data_prep time
# - If you expect raw user input might include invalid codes:
#   - EDUCATION: map [0,5,6] -> 4
#   - MARRIAGE: map 0 -> 3
# NOTE: Be consistent with notebooks.

# 8) Predict probability (PD)
# - pd_default = model.predict_proba(X_new)[:, 1][0]
# - Also get default label using model default threshold (optional):
#   - y_pred_default = model.predict(X_new)[0]

# 9) Apply banking decision threshold (the real “decision rule”)
# - threshold = load from decision_config.json OR define constant
# - y_pred_bank = int(pd_default >= threshold)

# 10) Print / return results
# - Print PD with 4 decimals
# - Print decision label with interpretation:
#   - 1 = likely default (risk)
#   - 0 = likely non-default
# - (Optional) print which threshold used

# 11) Provide main entry
# - if __name__ == "__main__":
#   - parse user input
#   - run prediction
#   - print output
