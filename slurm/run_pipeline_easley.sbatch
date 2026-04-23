#!/usr/bin/env bash
# Usage:
#   1) Update SBATCH lines below for our CARC account/partition/resources.
#   2) Submit from repo root:
#        sbatch slurm/run_pipeline_easley.sbatch configs/default.yaml
#   3) Optional runtime overrides at submit time:
#        sbatch --export=ALL,SIM_JOBS=32,FEATURE_JOBS=32,RF_JOBS=32,SIM_CHUNKSIZE=100,FEATURE_CHUNKSIZE=50 \
#          slurm/run_pipeline_easley.sbatch configs/default.yaml
# Notes:
#   - If config path is omitted, defaults to configs/default.yaml.
#   - SIM_JOBS and FEATURE_JOBS default to SLURM_CPUS_PER_TASK.
#   - Set BUILD_REPORT=0 to skip final_project.pdf compilation.
#SBATCH --job-name=rf-detection
#SBATCH --output=logs/rf-detection-%j.out
#SBATCH --error=logs/rf-detection-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --partition=general
#SBATCH --mail-user=username@unm.edu
#SBATCH --mail-type=All

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${1:-${ROOT_DIR}/configs/default.yaml}"

mkdir -p "${ROOT_DIR}/logs"

if command -v module >/dev/null 2>&1; then
  module purge || true
  module load python/3.11 || module load python || true
fi

VENV_DIR="${VENV_DIR:-${ROOT_DIR}/.venv-hpc}"
python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip
python -m pip install -r "${ROOT_DIR}/requirements.txt"

CPUS="${SLURM_CPUS_PER_TASK:-1}"
SIM_JOBS="${SIM_JOBS:-${CPUS}}"
FEATURE_JOBS="${FEATURE_JOBS:-${CPUS}}"
RF_JOBS="${RF_JOBS:-${CPUS}}"
SIM_CHUNKSIZE="${SIM_CHUNKSIZE:-100}"
FEATURE_CHUNKSIZE="${FEATURE_CHUNKSIZE:-50}"
BUILD_REPORT="${BUILD_REPORT:-1}"

# Prevent oversubscription when multiprocessing is active.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

echo "[slurm] CONFIG_PATH=${CONFIG_PATH}"
echo "[slurm] CPUS=${CPUS} SIM_JOBS=${SIM_JOBS} FEATURE_JOBS=${FEATURE_JOBS} RF_JOBS=${RF_JOBS}"
echo "[slurm] BUILD_REPORT=${BUILD_REPORT}"

cd "${ROOT_DIR}"

echo "[slurm] Running full pipeline..."
python -m src.pipeline \
  --config "${CONFIG_PATH}" \
  --sim-n-jobs "${SIM_JOBS}" \
  --sim-mp-chunksize "${SIM_CHUNKSIZE}" \
  --n-jobs "${FEATURE_JOBS}" \
  --mp-chunksize "${FEATURE_CHUNKSIZE}" \
  --rf-n-jobs "${RF_JOBS}"

echo "[slurm] Running analysis-only post-processing..."
python -m src.run_analysis_only --config "${CONFIG_PATH}"

if [[ "${BUILD_REPORT}" == "1" ]]; then
  if command -v pdflatex >/dev/null 2>&1; then
    echo "[slurm] Building final_project.pdf..."
    ./build_final_report.sh
  else
    echo "[slurm] pdflatex not found; skipping report build. Set BUILD_REPORT=0 to silence this path."
  fi
else
  echo "[slurm] BUILD_REPORT=0; skipping final_project.pdf build."
fi

echo "[slurm] Done. Key outputs: outputs/, outputs/analysis/, final_project.pdf if report build was enabled."
