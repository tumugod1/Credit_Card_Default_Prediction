# Stop on error, unset variables, and pipeline failures
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

# Resolve project root (one level above this script)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = (Resolve-Path (Join-Path $ScriptDir "..")).Path
Set-Location $RootDir

# Verify raw data exists
$DataFile = "data/default of credit card clients.xls"
if (-not (Test-Path $DataFile)) {
    Write-Error "ERROR: raw dataset not found at '$DataFile'"
    Write-Error "Please download the dataset and save it to: $DataFile"
    exit 2
}

# Resolve Python
$Python = $null
if (Get-Command python -ErrorAction SilentlyContinue) {
    $Python = "python"
} elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
    $Python = "python3"
} else {
    Write-Error "ERROR: Python 3 is not installed or not found in PATH."
    exit 3
}

# Create virtual environment if missing
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment .venv"
    & $Python -m venv .venv
}

# Activate virtual environment
$ActivateScript = ".\.venv\Scripts\Activate.ps1"
if (-not (Test-Path $ActivateScript)) {
    Write-Error "Virtual environment activation script not found."
    exit 4
}
. $ActivateScript

Write-Host "Installing requirements (may take a moment)..."
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Prepare data
Write-Host "Preparing processed data..."
& $Python -m src.data_prep

# Train (full or FAST mode)
if ($env:FAST -eq "1") {
    Write-Host "Running short training run (demo mode)..."
    & $Python -m src.train --short-run --n-jobs 1
} else {
    Write-Host "Running full training run (this may take longer)..."
    & $Python -m src.train --n-jobs 1
}

# Evaluate
Write-Host "Evaluating selected model..."
& $Python -m src.evaluate --output reports/metrics.json

# Predict sample
Write-Host "Generating demo prediction from first processed sample..."
$TmpDir = Join-Path $RootDir "tmp"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

# Generate a single-sample JSON without BOM to avoid json.loads errors
$json = & $Python -c "import pandas as pd, json; s=pd.read_csv('data/processed/cleaned.csv').head(1).to_dict(orient='records')[0]; print(json.dumps([s]))"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$SampleJson = Join-Path $TmpDir "sample.json"
[System.IO.File]::WriteAllText($SampleJson, $json, $utf8NoBom)

try {
    # Pass file directly to predictor to avoid encoding pitfalls
    $PredJson = Join-Path $TmpDir "predictions.json"
    & $Python -m src.predict --input-file $SampleJson --output $PredJson
} catch {
    # mirror `|| true` behavior
}

# Summary
Write-Host "--- Demo outputs ---"

if (Test-Path "reports/metrics.json") {
    Write-Host "Metrics saved to reports/metrics.json"
    $metrics = Get-Content reports/metrics.json -Raw | ConvertFrom-Json
    Write-Host "Model: $($metrics.model_path)"
    Write-Host "PR-AUC: $($metrics.pr_auc)"
    Write-Host "ROC-AUC: $($metrics.roc_auc)"
}

if (Test-Path "tmp/predictions.json") {
    Write-Host "Predictions (tmp/predictions.json):"
    Get-Content $PredJson
}

Write-Host "Demo run completed."
