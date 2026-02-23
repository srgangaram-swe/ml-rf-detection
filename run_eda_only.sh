#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/default.yaml}"

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# EDA-only: reads existing outputs/dataset + outputs/metrics_by_condition_*.csv
python -m src.run_eda_only --config "$CONFIG_PATH"

echo ""
echo "[done] Enhanced EDA written to outputs/eda_enhanced/"
