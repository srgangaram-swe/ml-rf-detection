#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "${ROOT_DIR}/requirements.txt"

CONFIG_PATH="${1:-${ROOT_DIR}/configs/default.yaml}"

# Analysis-only: reads existing outputs and regenerates writeup-oriented plots/tables.
python -m src.run_analysis_only --config "${CONFIG_PATH}"

echo ""
echo "[done] Analysis artifacts written to outputs/analysis/ and outputs/eda_enhanced/"
