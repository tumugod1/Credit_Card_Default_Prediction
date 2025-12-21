
Project aim: Using machine learning algorithms to predict whether a bank customer will be able to pay their credit card bill next month and to evaluate the results.

available methods:
- Decision Tree Classification
- Logistic Regression
- Random Forest

Dataset: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Quick demo (one command)

- Clone repo and create venv and install:
  - python -m venv .venv
  - source .venv/bin/activate
  - pip install -r requirements.txt
  - pip install -r requirements-dev.txt

- Run the full demo (may be slow):
  - make demo

- Run a fast demo (short training):
  - make fast-demo

Notes:
- The demo expects the raw dataset Excel file at `data/default of credit card clients.xls` (download if missing).
- The demo will create processed data in `data/processed/`, trained models in `models/` (ignored by git), metrics in `reports/`, and predictions in `tmp/`.


