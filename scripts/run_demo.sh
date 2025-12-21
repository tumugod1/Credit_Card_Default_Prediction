#!/usr/bin/env bash
set -euo pipefail

# Run the full project pipeline end-to-end.
# By default this runs the full (non-short) training which can be time-consuming.
# To run faster for demos use FAST=1 ./scripts/run_demo.sh

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)
cd "$ROOT_DIR"

DATA_FILE="data/default of credit card clients.xls"
if [ ! -f "$DATA_FILE" ]; then
  echo "ERROR: raw dataset not found at '$DATA_FILE'"
  echo "Please download the dataset and save it to: $DATA_FILE"
  exit 2
fi

# Create venv if missing
if [ ! -d ".venv" ]; then
  echo "Creating virtual environment .venv"
  python -m venv .venv
fi

# Activate
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing requirements (may take a moment)..."
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Prepare data
echo "Preparing processed data..."
python -m src.data_prep

# Train - full or short run for speed
if [ "${FAST:-0}" = "1" ]; then
  echo "Running short training run (demo mode)..."
  python -m src.train --short-run --n-jobs 1
else
  echo "Running full training run (this may take longer)..."
  python -m src.train --n-jobs 1
fi

# Evaluate
echo "Evaluating selected model..."
python -m src.evaluate --output reports/metrics.json

# Predict sample (use first processed row)
echo "Generating demo prediction from first processed sample..."
python -c "import pandas as pd, json, pathlib; s=pd.read_csv('data/processed/cleaned.csv').head(1).to_dict(orient='records')[0]; print(json.dumps(s))" > tmp/sample.json
python -m src.predict --input-json "$(cat tmp/sample.json)" --output tmp/predictions.json || true

# Print summary
echo "--- Demo outputs ---"
if [ -f reports/metrics.json ]; then
  echo "Metrics saved to reports/metrics.json"
  jq -r '.selected_model, .metrics.pr_auc, .metrics.roc_auc' reports/metrics.json || true
fi

if [ -f tmp/predictions.json ]; then
  echo "Predictions (tmp/predictions.json):"
  cat tmp/predictions.json
fi

echo "Demo run completed."
