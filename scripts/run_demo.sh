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

# Find Python 3 or fallback to python
if command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  echo "ERROR: Python 3 is not installed or not found in PATH. Install Python 3 (e.g. 'brew install python') and ensure 'python3' or 'python' is available."
  exit 3
fi

# Create venv if missing
if [ ! -d ".venv" ]; then
  echo "Creating virtual environment .venv"
  $PYTHON -m venv .venv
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
$PYTHON -m src.data_prep

# Train - full or short run for speed
if [ "${FAST:-0}" = "1" ]; then
  echo "Running short training run (demo mode)..."
  $PYTHON -m src.train --short-run --n-jobs 1
else
  echo "Running full training run (this may take longer)..."
  $PYTHON -m src.train --n-jobs 1
fi

# Evaluate
echo "Evaluating selected model..."
$PYTHON -m src.evaluate --output reports/metrics.json --plots-dir plots

# Show saved plots if any
if [ -d "plots" ]; then
  echo "Plots saved to plots/:"
  ls -l plots || true
fi

# Predict sample (use first processed row)
echo "Generating demo prediction from first processed sample..."
# Ensure tmp directory exists so redirect doesn't fail
mkdir -p tmp
$PYTHON -c "import pandas as pd, json, pathlib; s=pd.read_csv('data/processed/cleaned.csv').head(1).to_dict(orient='records')[0]; print(json.dumps(s))" > tmp/sample.json
$PYTHON -m src.predict --input-json "$(cat tmp/sample.json)" --output tmp/predictions.json || true

# Print summary
echo "--- Demo outputs ---"
if [ -f reports/metrics.json ]; then
  echo "Metrics saved to reports/metrics.json"
  jq -r '"Model: \(.model_path)\nPR-AUC: \(.pr_auc)\nROC-AUC: \(.roc_auc)"' reports/metrics.json || true
fi

if [ -f tmp/predictions.json ]; then
  echo "Predictions (tmp/predictions.json):"
  cat tmp/predictions.json
fi

echo "Demo run completed."
